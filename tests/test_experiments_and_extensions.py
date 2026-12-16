"""Unit & integration tests for paper experiments, ablations, tardiness objective, and INSA."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from baselines.insa import solve_insa
from experiments.es_baseline import (
    BatchedPopulationMoEScorer,
    _pack_active_params,
    _prepare_tiled_shape_groups,
    _unpack_to_model,
    evaluate_population_gaps,
)
from experiments.common import (
    PUBLISHED_DMU,
    PUBLISHED_TA,
    build_main_cmd,
    plot_ablation_bar,
    plot_ablation_experts,
    plot_performance_profile,
    plot_scalability_curves,
)
from feedback import MinimalFeedback
from main import PipelineConfig, run_cegis_pipeline
from models.moe import NamedGatedMoE, make_budget, make_default_spec, validate_spec
from oracle import CPSAT, OracleTraceChecker
from scorer import Scorer
from simulator import GTSim
from utils.data import check_schedule, random_jssp_instance
from utils.eval_utils import apply_singer_pinedo_due_dates, build_baseline_scorer
from utils.llm_utils import format_feedback_section, render_system_prompt
from verifiers import build_verifier


def _tiny_instances(n: int = 2, J: int = 4, M: int = 4, seed: int = 7) -> list[dict]:
    raw = random_jssp_instance(n, J, M, seed=seed, p_min=5, p_max=30)
    insts = []
    for i in range(n):
        pt = raw["processing_times"][i]
        mc = raw["machines"][i]
        sol = CPSAT().solve_cp_sat({"processing_times": pt, "machines": mc}, time_limit=10, num_workers=2)
        insts.append(
            {
                "name": f"tiny_{i}",
                "processing_times": pt,
                "machines": mc,
                "start": sol["start"],
                "upper_bound": sol["makespan"],
                "lower_bound": sol["lower"],
                "makespan": sol["makespan"],
                "status": sol["status"],
            }
        )
    return insts


class TestCoreExtensions(unittest.TestCase):
    def test_max_experts_budget_k1_k4_k8(self) -> None:
        b1 = make_budget(1)
        self.assertEqual(b1["max_experts"], 1)
        self.assertEqual(b1["max_units"], 16)
        spec1 = make_default_spec(k=1, routing="hard", use_due_dates=False)
        self.assertEqual(validate_spec(spec1, budget=b1, check_budget=True, use_due_dates=False), [])

        # Confirm k=1 default spec passes Z3 verification!
        sc1 = Scorer(model_type="moe", k=1, budget=b1, use_due_dates=False, device="cpu")
        ver1 = build_verifier("z3", use_due_dates=False).check(sc1)
        self.assertTrue(ver1.passed, f"k=1 default spec failed Z3: {ver1.feedback}")

        # Confirm 2-expert spec fails budget check when max_experts=1!
        spec2 = make_default_spec(k=2, routing="hard", use_due_dates=False)
        errs = validate_spec(spec2, budget=b1, check_budget=True, use_due_dates=False)
        self.assertTrue(any("max_experts" in e for e in errs))

        # Confirm k=8 scales units and claims proportionally and validates an 8-expert spec.
        b8 = make_budget(8)
        self.assertEqual(b8["max_experts"], 8)
        self.assertEqual(b8["max_units"], 32)
        self.assertEqual(b8["max_claims"], 16)
        spec8 = make_default_spec(k=8, routing="hard", use_due_dates=False)
        self.assertEqual(validate_spec(spec8, budget=b8, check_budget=True, use_due_dates=False), [])

    def test_system_prompt_budget_rendering(self) -> None:
        tpl = Path("prompt/system_prompt.txt").read_text(encoding="utf-8")
        rendered = render_system_prompt(tpl, use_due_dates=False, budget=make_budget(8))
        self.assertIn("max 32 units", rendered)
        self.assertIn("max 8 experts", rendered)
        self.assertIn("1..16 formal claims", rendered)
        self.assertNotIn("{max_experts}", rendered)

    def test_raw_gap_only_feedback_mode(self) -> None:
        mf = MinimalFeedback(
            train_gap=0.10,
            train_mean_makespan=550.0,
            val_gap=0.12,
            val_mean_makespan=560.0,
            train_opt_makespan=500.0,
            train_mean_makespan_diff=50.0,
            val_opt_makespan=500.0,
            val_mean_makespan_diff=60.0,
            n_train=10,
            n_val=10,
            per_size_train_gaps={"6x6": 0.05},
            expert_usage={"e1": 1.0},
            standalone_expert_gaps={"e1": 0.10},
        )
        raw_txt = mf.render_text(raw_gap_only=True)
        self.assertIn("Validation", raw_txt)
        self.assertNotIn("Train gap by size", raw_txt)
        self.assertNotIn("standalone_gap", raw_txt)

        sec = format_feedback_section(
            counterexamples=None,
            feature_names=(),
            minimal_feedback=mf,
            feedback_mode="raw_gap_only",
        )
        self.assertIn("raw_gap_only", sec)

    def test_raw_gap_only_pipeline_zero_cpsat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = PipelineConfig(
                model_type="moe",
                llm_type="stub",
                feedback_mode="raw_gap_only",
                max_experts=1,
                max_itr_ce_loop=2,
                max_itr_ver_loop=3,
                max_stall=5,
                train_path="./data/mixed_train_0",
                val_path="./data/mixed_val_0",
                test_benchmark="none",
                save_dir=td,
                device="cpu",
                stream_llm=False,
                verify_dataset_hashes=False,
            )
            res = run_cegis_pipeline(cfg)
            self.assertEqual(res.cpsat_runs, 0)
            self.assertEqual(res.summarizer_calls, 0)
            summary = json.loads((Path(td) / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["max_experts"], 1)
            self.assertEqual(summary["feedback_mode"], "raw_gap_only")


class TestInsaAndTardiness(unittest.TestCase):
    def test_insa_exact_feasibility_and_makespan(self) -> None:
        insts = _tiny_instances(n=2, J=5, M=4, seed=11)
        for inst in insts:
            res = solve_insa(inst)
            checked_cmax = check_schedule(inst["processing_times"], inst["machines"], res["start"])
            self.assertEqual(checked_cmax, res["makespan"])
            self.assertGreaterEqual(res["makespan"], int(inst["upper_bound"]))

    def test_singer_pinedo_tardiness_pdrs_and_cpsat_oracle(self) -> None:
        insts = apply_singer_pinedo_due_dates(_tiny_instances(n=2, J=4, M=4, seed=21), tightness=1.3)
        for inst in insts:
            expected_due = torch.floor(1.3 * inst["processing_times"].float().sum(dim=-1)).to(torch.int64)
            self.assertTrue(torch.equal(inst["due_dates"], expected_due))

            # Solve exact tardiness via CP-SAT.
            sol = CPSAT().solve_cp_sat(inst, time_limit=10, num_workers=2, objective="tardiness")
            self.assertIsNotNone(sol["start"])
            self.assertIsNotNone(sol["tardiness"])
            check_schedule(inst["processing_times"], inst["machines"], sol["start"])
            inst["tardiness_start"] = sol["start"]
            inst["tardiness_opt"] = sol["tardiness"]
            inst["tardiness_lower"] = sol["lower"]
            inst["tardiness_status"] = sol["status"]

        # Verify all 4 tardiness PDRs execute cleanly inside GTSim and respect T >= T*.
        for rk in ("edd", "mdd", "cr", "atc"):
            bl = build_baseline_scorer(rk, device="cpu")
            sim_res = GTSim(scorer=bl, device="cpu").run_batch(insts, record=True, include_due_dates=True)
            self.assertEqual(len(sim_res.tardinesses), len(insts))
            for idx, inst in enumerate(insts):
                self.assertGreaterEqual(sim_res.tardinesses[idx], float(inst["tardiness_opt"]))

        # Verify OracleTraceChecker(objective="tardiness") runs cleanly without errors.
        sc = Scorer(model_type="moe", k=2, use_due_dates=True, device="cpu")
        sim_res = GTSim(scorer=sc, device="cpu").run_batch(insts, record=True, include_due_dates=True)
        oracle = OracleTraceChecker(objective="tardiness", target_gap=0.0, num_workers=2)
        cex = oracle.get_counter_example(sc, sim_res, insts)
        for c in cex:
            self.assertIn(c.status, ("ok", "end_reachable", "unknown"))


class TestCommonPlottersAndCmds(unittest.TestCase):
    def test_published_tables_and_cmd_builder(self) -> None:
        self.assertEqual(len(PUBLISHED_TA), 8)
        self.assertEqual(len(PUBLISHED_DMU), 8)
        cmd = build_main_cmd(
            save_dir="results/final/test_llama",
            seed=2,
            overrides={
                "llm_model": "meta-llama/llama-3.3-70b-instruct",
                "reasoning_effort": "omit",
                "summarizer_reasoning_effort": "omit",
                "max_experts": 8,
            },
        )
        self.assertIn("--max-experts", cmd)
        self.assertIn("8", cmd)
        self.assertIn("omit", cmd)

    def test_ieee_plotters_create_pdf_and_png(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p1, p2 = plot_performance_profile(
                {
                    "CEGIS-MoE (Ours)": {"a": 100.0, "b": 200.0, "c": 150.0},
                    "MWKR": {"a": 120.0, "b": 210.0, "c": 180.0},
                    "SPT": {"a": 140.0, "b": 260.0, "c": 190.0},
                },
                out_base=root / "prof",
            )
            self.assertTrue(p1.is_file() and p2.is_file())

            s1, s2 = plot_scalability_curves(
                ["ta:15x15", "tai:100x10"],
                {"CEGIS-MoE (Ours)": [12.0, 15.0], "SPT": [50.0, 48.0]},
                {"CEGIS-MoE (Ours)": [5.0, 20.0], "SPT": [2.0, 8.0]},
                out_base=root / "scal",
            )
            self.assertTrue(s1.is_file() and s2.is_file())

            e1, e2 = plot_ablation_experts([1, 2, 4, 8], {"TA": [20.0, 16.0, 14.5, 14.8]}, out_base=root / "exp")
            self.assertTrue(e1.is_file() and e2.is_file())

            b1, b2 = plot_ablation_bar(["With CEX", "Raw Gap"], {"TA": [14.6, 19.2]}, out_base=root / "bar")
            self.assertTrue(b1.is_file() and b2.is_file())

    def test_vectorized_es_matches_sequential_moe_exactly(self) -> None:
        insts = _tiny_instances(n=3, J=4, M=4, seed=31)
        for routing in ("hard", "soft"):
            spec = make_default_spec(k=4, routing=routing, use_due_dates=False)
            scorer = Scorer(model_type="moe", spec=spec, use_due_dates=False, device="cpu")
            model: NamedGatedMoE = scorer.model  # type: ignore[assignment]
            theta0, masks = _pack_active_params(model)

            P = 6
            g = torch.Generator().manual_seed(42)
            theta_pop = theta0[None, :] + 0.15 * torch.randn((P, theta0.numel()), generator=g)

            # Vectorized batched evaluation.
            pop_scorer = BatchedPopulationMoEScorer(model, masks, pop_size=P, device=torch.device("cpu"))
            pop_sim = GTSim(scorer=pop_scorer, device="cpu")
            tiled = _prepare_tiled_shape_groups(insts, pop_size=P, device=torch.device("cpu"))
            vec_gaps = evaluate_population_gaps(pop_sim, pop_scorer, theta_pop, tiled, len(insts))

            # Sequential single-model reference evaluation.
            seq_sim = GTSim(scorer=scorer, device="cpu")
            seq_gaps = []
            for p in range(P):
                _unpack_to_model(model, theta_pop[p], masks)
                seq_gaps.append(seq_sim.run_batch(insts, record=False, include_due_dates=False).mean_gap)

            for p in range(P):
                self.assertAlmostEqual(
                    float(vec_gaps[p].item()),
                    float(seq_gaps[p]),
                    places=5,
                    msg=f"Mismatch at routing={routing}, candidate={p}",
                )


if __name__ == "__main__":
    unittest.main()
