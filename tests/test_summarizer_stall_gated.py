"""Automated tests for MinimalFeedback, CounterexampleSummarizer, and Two-Tier Stall-Gated CEGIS."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Optional

from feedback import build_feedback_report, build_minimal_feedback
from llm import BaseLLMWriter, OpenRouterConfig, OpenRouterLLMWriter
from main import PipelineConfig, parse_args, run_cegis_pipeline
from models.moe import make_default_spec
from oracle import OracleTraceChecker
from scorer import Scorer
from simulator import GTSim
from summarizer import (
    LLMCounterexampleSummarizer,
    StubCounterexampleSummarizer,
    SummarizerResult,
    build_counterexample_summarizer,
    enforce_max_words,
)
from utils.data import get_instance, load_dataset
from utils.llm_utils import PolicyProposal


class TestEnforceMaxWords(unittest.TestCase):
    def test_single_paragraph_cleanup_within_limit(self) -> None:
        raw = "```text\n## Heading\n- First bullet point.\n- Second bullet point.\n\nThird line.\n```"
        out, truncated = enforce_max_words(raw, max_words=50)
        self.assertFalse(truncated)
        self.assertNotIn("\n", out)
        self.assertNotIn("```", out)
        self.assertNotIn("##", out)
        self.assertLessEqual(len(out.split()), 50)
        self.assertIn("First bullet point.", out)

    def test_sentence_boundary_truncation(self) -> None:
        sentences = [f"Sentence {i} explains a scheduling pattern clearly." for i in range(1, 45)]
        raw = " ".join(sentences)
        out, truncated = enforce_max_words(raw, max_words=40)
        self.assertTrue(truncated)
        self.assertLessEqual(len(out.split()), 40)
        self.assertTrue(out.endswith("."))

    def test_hard_word_cap_without_periods(self) -> None:
        raw = " ".join(f"word{i}" for i in range(300))
        out, truncated = enforce_max_words(raw, max_words=200)
        self.assertTrue(truncated)
        self.assertLessEqual(len(out.split()), 200)
        self.assertTrue(out.endswith("..."))


class TestMinimalFeedbackAndSummarizerFactory(unittest.TestCase):
    def test_minimal_feedback_fast_zero_cpsat(self) -> None:
        data, records, _ = load_dataset("./data/mixed_train_0", verify=False)
        insts = [get_instance(data, records, i) for i in range(min(8, len(records)))]
        scorer = Scorer(model_type="moe", device="cpu", use_due_dates=False)
        sim = GTSim(scorer=scorer, device="cpu")
        tr_sim = sim.run_batch(insts, record=True, include_due_dates=False)
        va_sim = sim.run_batch(insts[:4], record=False, include_due_dates=False)

        mf = build_minimal_feedback(
            scorer=scorer,
            train_sim=tr_sim,
            val_sim=va_sim,
            train_instances=insts,
            val_instances=insts[:4],
            use_due_dates=False,
        )
        txt = mf.render_text()
        self.assertLess(len(txt), 1500)
        self.assertIn("Validation", txt)
        self.assertIn("Training", txt)
        self.assertIn("mean diff=", txt)
        self.assertIn("Train gap by size", txt)
        self.assertIn("Expert routing & standalone train gaps", txt)
        self.assertTrue(len(mf.per_size_train_gaps) >= 1)
        self.assertTrue(len(mf.standalone_expert_gaps) >= 1)

    def test_summarizer_model_inheritance_and_override(self) -> None:
        # Inherits writer backend + model when summarizer_model is omitted.
        s_inherit = build_counterexample_summarizer(
            writer_llm_type="openrouter",
            writer_model="deepseek/deepseek-v4.1-flash",
            summarizer_llm_type=None,
            summarizer_model=None,
            max_words=180,
        )
        self.assertIsInstance(s_inherit, LLMCounterexampleSummarizer)
        self.assertEqual(s_inherit.backend_type, "openrouter")
        self.assertEqual(s_inherit.model, "deepseek/deepseek-v4.1-flash")
        self.assertEqual(s_inherit.max_words, 180)

        # Uses explicit separate LLM/model when specified.
        s_override = build_counterexample_summarizer(
            writer_llm_type="openrouter",
            writer_model="deepseek/deepseek-v4.1-flash",
            summarizer_llm_type="ollama",
            summarizer_model="qwen2.5-coder:7b",
            max_words=150,
        )
        self.assertIsInstance(s_override, LLMCounterexampleSummarizer)
        self.assertEqual(s_override.backend_type, "ollama")
        self.assertEqual(s_override.model, "qwen2.5-coder:7b")
        self.assertEqual(s_override.max_words, 150)

    def test_llm_summarizer_word_cap_and_fallback(self) -> None:
        data, records, _ = load_dataset("./data/mixed_train_0", verify=False)
        insts = [get_instance(data, records, i) for i in range(2)]
        scorer = Scorer(model_type="moe", device="cpu", use_due_dates=False)
        sim = GTSim(scorer=scorer, device="cpu")
        tr_sim = sim.run_batch(insts, record=True, include_due_dates=False)
        mf = build_minimal_feedback(scorer, tr_sim, tr_sim, insts, insts, use_due_dates=False)
        fb = build_feedback_report([], scorer=scorer, sim_result=tr_sim, train_instances=insts)

        # 1) Verbose LLM output gets capped to <= 50 words and logged as role="summarizer".
        s_llm = LLMCounterexampleSummarizer(
            backend_type="openrouter",
            model="test/model",
            max_words=50,
            stream=False,
        )
        logged_roles: list[str] = []
        s_llm.request_logger = lambda meta, _msgs: logged_roles.append(str(meta.get("role")))
        s_llm._transport._post_chat_completion = lambda _msgs: " ".join(
            [f"Diagnostic sentence {i} about work_left_rel." for i in range(40)]
        )
        res = s_llm.summarize(fb, minimal_feedback=mf, incumbent_policy=scorer.model.to_spec())
        self.assertLessEqual(res.word_count, 50)
        self.assertTrue(res.truncated)
        self.assertFalse(res.used_fallback)
        self.assertEqual(logged_roles, ["summarizer"])

        # 2) Persistent API error falls back cleanly instead of crashing the run.
        s_fail = LLMCounterexampleSummarizer(
            backend_type="openrouter",
            model="test/model",
            max_words=60,
            stream=False,
            max_retries=1,
        )

        def _boom(_msgs: list[dict[str, str]]) -> str:
            raise TimeoutError("simulated summarizer timeout")

        s_fail._transport._post_chat_completion = _boom
        fb_res = s_fail.summarize(fb, minimal_feedback=mf)
        self.assertTrue(fb_res.used_fallback)
        self.assertLessEqual(fb_res.word_count, 60)
        self.assertTrue(len(fb_res.summary) > 10)

    def test_base_feature_definitions_and_false_gate_error_filter(self) -> None:
        from feedback import attribute_counterexample
        from oracle import CounterExample
        from summarizer import _build_summarizer_user_message
        from utils.llm_utils import DEFAULT_SYSTEM_PROMPT_PATH, load_prompt_file, render_system_prompt
        import torch

        # 1) System prompt renders exact mathematical definitions for wait & idle (zero bias).
        sys_rendered = render_system_prompt(load_prompt_file(DEFAULT_SYSTEM_PROMPT_PATH), use_due_dates=False)
        self.assertIn("idle time m* must wait for job j", sys_rendered)
        self.assertIn("time job j has waited for m*", sys_rendered)
        self.assertNotIn("slack", sys_rendered)

        # 2) Unread base features are surfaced in FeedbackReport and Summarizer input message.
        data, records, _ = load_dataset("./data/mixed_train_0", verify=False)
        insts = [get_instance(data, records, i) for i in range(4)]
        scorer = Scorer(model_type="moe", device="cpu", use_due_dates=False)
        sim = GTSim(scorer=scorer, device="cpu")
        tr_sim = sim.run_batch(insts, record=True, include_due_dates=False)
        fb = build_feedback_report([], scorer=scorer, sim_result=tr_sim, train_instances=insts)
        # Default spec reads p, idle, work_left -> ops_left, wait, next_pt, next_load, job_progress are unread.
        self.assertIn("ops_left", fb.unread_base_features)
        self.assertIn("next_load", fb.unread_base_features)
        self.assertNotIn("idle", fb.unread_base_features)
        self.assertIn("Completely unread base features", fb.layer1_text)
        sum_msg = _build_summarizer_user_message(fb, None, scorer.model.to_spec())
        self.assertIn("Completely Unread Base Features", sum_msg)
        self.assertIn("ops_left:", sum_msg)

        # 3) False gate_error filter: if only weak `spt` prefers A*, viable_gate_experts={"protect_bottleneck"}
        #    reclassifies it as `missing_rule` instead of misleadingly blaming the gate.
        # Construct a conflict where job 0 has higher work_left (+2.0) & longer p (+2.0),
        # job 1 has lower work_left (0.0) & shorter p (0.0), so protect_bottleneck picks 0 while spt picks 1 (A*=[1]).
        F = torch.zeros((2, 10), dtype=torch.float32)
        F[0, 0] = 2.0  # p
        F[0, 1] = 2.0  # work_left
        F[1, 0] = 0.1  # p (shorter -> spt prefers job 1!)
        F[1, 1] = 0.0  # work_left
        C = torch.tensor([0.1, 0.5, 0.95, 1.0, 0.0], dtype=torch.float32)  # load_ratio=0.95 -> protect_bottleneck fires
        ce = CounterExample(
            instance_name="synth_0",
            step_idx=1,
            state=F,
            conflict_mask=torch.tensor([True, True]),
            chosen_job=0,
            optimal_job=1,
            gap=0.20,
            instance_id="synth_0",
            t_star=1,
            t_steps=36,
            context=C,
            reachable_jobs=[1],
            unreachable_jobs=[0],
            status="ok",
        )
        stds = {f: 1.0 for f in ("p", "work_left", "ops_left", "wait", "idle", "next_pt", "next_load", "job_progress")}
        # Without filter: spt is correct -> gate_error.
        attr_unfiltered = attribute_counterexample(ce, scorer, stds, use_due_dates=False, viable_gate_experts=None)
        self.assertEqual(attr_unfiltered.failure_type, "gate_error")
        # With filter excluding weak spt: becomes missing_rule!
        attr_filtered = attribute_counterexample(
            ce, scorer, stds, use_due_dates=False, viable_gate_experts={"protect_bottleneck"}
        )
        self.assertEqual(attr_filtered.failure_type, "missing_rule")


class _ScriptedWriter(BaseLLMWriter):
    """Deterministic scripted writer that records exact feedback received on each CE call."""

    def __init__(self, actions: list[str]) -> None:
        super().__init__()
        self.actions = list(actions)
        self.call_count = 0
        self.received: list[dict[str, Any]] = []
        self.request_logger = None
        self.request_context: dict[str, Any] = {}

    def _make_spec(self, mode: str) -> dict[str, Any]:
        spec = make_default_spec(k=2, routing="hard", use_due_dates=False)
        if mode == "good_1":
            return spec
        if mode == "bad":
            # Worse policy (prefers shorter remaining work? No — keep valid claims, weaken work_left).
            for exp in spec["experts"]:
                if exp["name"] == "protect_bottleneck":
                    exp["a"]["more_work"] = 0.05
                    exp["a"]["short_op"] = 3.0
                    exp["a"]["would_idle"] = -0.1
            return spec
        if mode == "better":
            # Slightly stronger bottleneck protection.
            for exp in spec["experts"]:
                if exp["name"] == "protect_bottleneck":
                    exp["a"]["more_work"] = 2.5
                    exp["a"]["short_op"] = 0.3
                    exp["a"]["would_idle"] = -4.0
            return spec
        return spec

    def propose_policy(
        self,
        scorer: Scorer,
        train_instances: Optional[list[dict[str, Any]]] = None,
        verification_feedback: Optional[str] = None,
        verification_warnings: Optional[list[str]] = None,
        counterexamples: Optional[list[Any]] = None,
        policy_history: Optional[list[Any]] = None,
        hypothesis_history: Optional[list[Any]] = None,
        feedback_report: Optional[Any] = None,
        stall_counter: int = 0,
        max_stall: Optional[int] = None,
        omit_current_policy: bool = False,
        minimal_feedback: Optional[Any] = None,
        summarized_counterexamples: Optional[str] = None,
        hint_stall: Optional[int] = None,
    ) -> PolicyProposal:
        idx = self.call_count
        self.call_count += 1
        action = self.actions[idx] if idx < len(self.actions) else "bad"
        self.received.append(
            {
                "call": idx + 1,
                "action": action,
                "stall_counter": stall_counter,
                "hint_stall": hint_stall,
                "has_minimal": minimal_feedback is not None,
                "has_summary": bool(summarized_counterexamples),
                "summary_words": len(summarized_counterexamples.split()) if summarized_counterexamples else 0,
                "has_raw_report": feedback_report is not None,
                "has_raw_cex": bool(counterexamples),
                "omit_current_policy": omit_current_policy,
            }
        )
        if self.request_logger is not None:
            self.request_logger(
                {**self.request_context, "role": "writer", "attempt": 1, "backend": "ScriptedWriter", "model": "script"},
                [{"role": "user", "content": f"call={idx + 1} summary={bool(summarized_counterexamples)}"}],
            )
        if action == "error":
            raise RuntimeError("Simulated LLM timeout error")
        return PolicyProposal(
            policy=self._make_spec(action),
            reasoning=f"Scripted action={action}",
            hypothesis=f"Hypothesis for {action}" if idx == 0 else None,
            target=[],
        )


class _SpyOracle(OracleTraceChecker):
    def __init__(self) -> None:
        super().__init__(seed=0, target_gap=0.0, max_counterexamples=2)
        self.calls: int = 0

    def get_counter_example(self, scorer, sim_result, train_instances):
        from oracle import CounterExample

        self.calls += 1
        # Fast synthetic counterexample record so eager modes don't falsely treat [] as converged.
        return [
            CounterExample(
                instance_name="inst_0",
                step_idx=0,
                state=None,
                conflict_mask=None,
                chosen_job=0,
                optimal_job=1,
                gap=0.20,
                instance_id="inst_0",
                t_star=0,
                t_steps=36,
                c_policy=120.0,
                c_star=100.0,
                gap_pct=0.20,
                regret=10.0,
                regret_pct=0.10,
                gap_share=0.50,
                status="timeout",
                summary="Synthetic unit-test counterexample record",
            )
        ]


class _SpySummarizer(StubCounterexampleSummarizer):
    def __init__(self, max_words: int = 80) -> None:
        super().__init__(max_words=max_words)
        self.calls: int = 0
        self.call_records: list[dict[str, Any]] = []

    def summarize(self, *args: Any, **kwargs: Any) -> SummarizerResult:
        self.calls += 1
        self.call_records.append(
            {
                "call": self.calls,
                "previous_summary": kwargs.get("previous_summary"),
                "n_rejected": len(kwargs.get("rejected_history") or []),
            }
        )
        res = super().summarize(*args, **kwargs)
        if self.request_logger is not None:
            self.request_logger(
                {**self.request_context, "role": "summarizer", "attempt": 1, "backend": "SpySummarizer", "model": "spy"},
                [{"role": "user", "content": f"summarizer call #{self.calls}"}],
            )
        return res


class _FixedValSim(GTSim):
    """Wraps GTSim to return deterministic validation gaps keyed by scripted action sequence."""

    def __init__(self, scorer: Scorer, val_gaps: list[float]) -> None:
        super().__init__(scorer=scorer, device="cpu")
        self._val_gaps = list(val_gaps)
        self._val_idx = 0

    def run_batch(self, instances, record=False, include_due_dates=None):
        res = super().run_batch(instances, record=record, include_due_dates=include_due_dates)
        if not record:  # validation call
            if self._val_idx < len(self._val_gaps):
                g = self._val_gaps[self._val_idx]
                self._val_idx += 1
                res.mean_gap = g
                res.mean_makespan = 100.0 * (1.0 + g)
        return res


class TestStallGatedPipeline(unittest.TestCase):
    def _make_mini_dataset(self, _tmp: Path) -> Path:
        return Path("./data/mixed_train_0")

    def test_stall_gated_lazy_trigger_cache_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ds = self._make_mini_dataset(tmp)
            save_dir = tmp / "run_stall_gated"

            scorer = Scorer(model_type="moe", device="cpu", use_due_dates=False)
            # Val gaps across 9 CE iterations:
            # CE1: 0.20 (ACC, stall=0) -> CE2 minimal
            # CE2: 0.25 (REJ, stall=1) -> CE3 minimal
            # CE3: 0.25 (REJ, stall=2 == hint_stall!) -> CE4 lazy CP-SAT+Sum (#1), receives summary
            # CE4: 0.25 (REJ, stall=3) -> CE5 cached summary (NO new CP-SAT/Sum!)
            # CE5: 0.15 (ACC, stall=0, clears summary!) -> CE6 minimal
            # CE6: 0.25 (REJ, stall=1) -> CE7 minimal
            # CE7: 0.25 (REJ, stall=2 == hint_stall!) -> CE8 lazy CP-SAT+Sum (#2), receives summary
            # CE8: 0.25 (REJ, stall=3) -> CE9 cached summary
            # CE9: 0.25 (REJ, stall=4 == max_stall -> STOP!)
            val_gaps = [0.20, 0.25, 0.25, 0.25, 0.15, 0.25, 0.25, 0.25, 0.25]
            writer = _ScriptedWriter(["good_1", "bad", "bad", "bad", "better", "bad", "bad", "bad", "bad"])
            oracle = _SpyOracle()
            summarizer = _SpySummarizer(max_words=80)
            sim = _FixedValSim(scorer=scorer, val_gaps=val_gaps)

            cfg = PipelineConfig(
                model_type="moe",
                llm_type="stub",
                train_path=str(ds),
                val_path=str(ds),
                max_itr_ce_loop=12,
                max_itr_ver_loop=3,
                hint_stall=2,
                hint_refresh_every=0,
                max_stall=4,
                feedback_mode="stall_gated",
                summary_max_words=80,
                target_gap=0.01,
                device="cpu",
                save_dir=str(save_dir),
                plot_baselines=["none"],
                test_benchmark="none",
                verify_dataset_hashes=False,
            )
            res = run_cegis_pipeline(
                cfg,
                scorer=scorer,
                llm_writer=writer,
                simulator=sim,
                oracle_checker=oracle,
                summarizer=summarizer,
            )

            self.assertTrue(res.stopped_due_to_stall)
            self.assertEqual(res.ce_iterations, 9)
            # Lazy CP-SAT & Summarizer triggered EXACTLY twice (before CE4 and before CE8)!
            self.assertEqual(oracle.calls, 2)
            self.assertEqual(summarizer.calls, 2)
            self.assertEqual(res.cpsat_runs, 2)
            self.assertEqual(res.summarizer_calls, 2)

            # Verify exact feedback delivered to Writer on each call:
            # CE1: init (no minimal, no summary)
            # CE2, CE3: minimal only (no summary, no raw report)
            # CE4, CE5: minimal + summary (<= 80w), no raw report
            # CE6, CE7: reset after CE5 accept -> minimal only!
            # CE8, CE9: minimal + summary (<= 80w), no raw report
            expected_summary = [False, False, False, True, True, False, False, True, True]
            expected_minimal = [False, True, True, True, True, True, True, True, True]
            self.assertEqual([r["has_summary"] for r in writer.received], expected_summary)
            self.assertEqual([r["has_minimal"] for r in writer.received], expected_minimal)
            for r in writer.received:
                self.assertFalse(r["has_raw_report"])
                self.assertFalse(r["has_raw_cex"])
                if r["has_summary"]:
                    self.assertLessEqual(r["summary_words"], 80)

            # Verify summary.json & llm_inputs.log contain expected metadata and roles.
            summary_json = json.loads((save_dir / "summary.json").read_text())
            self.assertEqual(summary_json["feedback_mode"], "stall_gated")
            self.assertEqual(summary_json["hint_stall"], 2)
            self.assertEqual(summary_json["cpsat_runs"], 2)
            self.assertEqual(summary_json["summarizer_calls"], 2)
            llm_in_txt = (save_dir / "llm_inputs.log").read_text()
            self.assertIn("[WRITER]", llm_in_txt)
            self.assertIn("[SUMMARIZER]", llm_in_txt)

    def test_hint_refresh_reuses_cpsat_and_pivots(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ds = self._make_mini_dataset(tmp)
            save_dir = tmp / "run_hint_refresh"

            scorer = Scorer(model_type="moe", device="cpu", use_due_dates=False)
            # CE1: 0.20 (ACC, stall=0) -> CE2 minimal
            # CE2: 0.25 (REJ, stall=1) -> CE3 minimal
            # CE3: 0.25 (REJ, stall=2 == hint_stall) -> CE4 lazy CP-SAT (#1) + Summarizer (#1, prev=None)
            # CE4: 0.25 (REJ, stall=3) -> CE5 cached summary #1
            # CE5: 0.25 (REJ, stall=4 == 2+2 refresh!) -> CE6 NO CP-SAT! Summarizer (#2, prev!=None, 4 rejected)
            # CE6: 0.25 (REJ, stall=5) -> CE7 cached summary #2
            # CE7: 0.25 (REJ, stall=6 == max_stall -> STOP!)
            val_gaps = [0.20, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25]
            writer = _ScriptedWriter(["good_1", "bad", "bad", "bad", "bad", "bad", "bad"])
            oracle = _SpyOracle()
            summarizer = _SpySummarizer(max_words=90)
            sim = _FixedValSim(scorer=scorer, val_gaps=val_gaps)

            cfg = PipelineConfig(
                model_type="moe",
                llm_type="stub",
                train_path=str(ds),
                val_path=str(ds),
                max_itr_ce_loop=10,
                max_itr_ver_loop=2,
                hint_stall=2,
                hint_refresh_every=2,
                max_stall=6,
                feedback_mode="stall_gated",
                summary_max_words=90,
                target_gap=0.01,
                device="cpu",
                save_dir=str(save_dir),
                plot_baselines=["none"],
                test_benchmark="none",
                verify_dataset_hashes=False,
            )
            res = run_cegis_pipeline(
                cfg,
                scorer=scorer,
                llm_writer=writer,
                simulator=sim,
                oracle_checker=oracle,
                summarizer=summarizer,
            )
            self.assertTrue(res.stopped_due_to_stall)
            # CP-SAT ran ONLY ONCE even though Summarizer refreshed!
            self.assertEqual(oracle.calls, 1)
            self.assertEqual(res.cpsat_runs, 1)
            # Summarizer ran TWICE: initial at stall=2, refresh at stall=4!
            self.assertEqual(summarizer.calls, 2)
            self.assertEqual(res.summarizer_calls, 2)
            self.assertIsNone(summarizer.call_records[0]["previous_summary"])
            self.assertIsNotNone(summarizer.call_records[1]["previous_summary"])
            self.assertEqual(summarizer.call_records[1]["n_rejected"], 4)
            # Verify history marks refresh on CE 6 only.
            refreshed_ces = [h["ce_iter"] for h in res.history if h.get("hint_refreshed")]
            self.assertEqual(refreshed_ces, [6])
            summary_json = json.loads((save_dir / "summary.json").read_text())
            self.assertEqual(summary_json["hint_refresh_every"], 2)

    def test_recoverable_llm_error_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ds = self._make_mini_dataset(tmp)
            scorer = Scorer(model_type="moe", device="cpu", use_due_dates=False)
            # CE1 accepted, CE2 raises error (1/2 -> recovers!), CE3 accepted (resets error counter!),
            # CE4 error (1/2 -> recovers!), CE5 error (2/2 -> stops cleanly!).
            writer = _ScriptedWriter(["good_1", "error", "better", "error", "error"])
            sim = _FixedValSim(scorer=scorer, val_gaps=[0.20, 0.15])
            oracle = _SpyOracle()
            summarizer = _SpySummarizer(max_words=80)

            cfg = PipelineConfig(
                model_type="moe",
                llm_type="stub",
                train_path=str(ds),
                val_path=str(ds),
                max_itr_ce_loop=6,
                max_itr_ver_loop=2,
                hint_stall=3,
                max_stall=5,
                max_llm_errors=2,
                feedback_mode="stall_gated",
                target_gap=0.01,
                device="cpu",
                save_dir=str(tmp / "run_err_guard"),
                plot_baselines=["none"],
                test_benchmark="none",
                verify_dataset_hashes=False,
            )
            res = run_cegis_pipeline(
                cfg,
                scorer=scorer,
                llm_writer=writer,
                simulator=sim,
                oracle_checker=oracle,
                summarizer=summarizer,
            )
            statuses = [h["status"] for h in res.history]
            self.assertEqual(statuses, ["accepted", "llm_error", "accepted", "llm_error", "llm_error"])
            self.assertAlmostEqual(res.best_val_gap, 0.15, places=6)

    def test_ablation_modes_and_cli_parsing(self) -> None:
        args = parse_args(
            [
                "--llm",
                "openrouter",
                "--llm-model",
                "deepseek/deepseek-v4.1-flash",
                "--feedback-mode",
                "stall_gated",
                "--hint-stall",
                "3",
                "--hint-refresh-every",
                "4",
                "--max-stall",
                "15",
                "--summary-max-words",
                "200",
                "--summarizer-model",
                "openai/gpt-4o-mini",
                "--summarizer-reasoning-effort",
                "none",
                "--max-llm-errors",
                "2",
            ]
        )
        self.assertEqual(args.feedback_mode, "stall_gated")
        self.assertEqual(args.hint_stall, 3)
        self.assertEqual(args.hint_refresh_every, 4)
        self.assertEqual(args.max_stall, 15)
        self.assertEqual(args.summary_max_words, 200)
        self.assertEqual(args.summarizer_model, "openai/gpt-4o-mini")
        self.assertEqual(args.summarizer_reasoning_effort, "none")
        self.assertEqual(args.max_llm_errors, 2)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ds = self._make_mini_dataset(tmp)
            # Test `always_summarized` and `always_raw` modes.
            for mode in ("always_summarized", "always_raw"):
                scorer = Scorer(model_type="moe", device="cpu", use_due_dates=False)
                writer = _ScriptedWriter(["good_1", "bad"])
                sim = _FixedValSim(scorer=scorer, val_gaps=[0.20, 0.25])
                oracle = _SpyOracle()
                summarizer = _SpySummarizer(max_words=80)
                cfg = PipelineConfig(
                    model_type="moe",
                    llm_type="stub",
                    train_path=str(ds),
                    val_path=str(ds),
                    max_itr_ce_loop=2,
                    max_itr_ver_loop=2,
                    max_stall=3,
                    feedback_mode=mode,
                    target_gap=0.01,
                    device="cpu",
                    save_dir=str(tmp / f"run_{mode}"),
                    plot_baselines=["none"],
                    test_benchmark="none",
                    verify_dataset_hashes=False,
                )
                res = run_cegis_pipeline(
                    cfg,
                    scorer=scorer,
                    llm_writer=writer,
                    simulator=sim,
                    oracle_checker=oracle,
                    summarizer=summarizer,
                )
                self.assertEqual(res.cpsat_runs, 1)
                if mode == "always_summarized":
                    self.assertEqual(res.summarizer_calls, 1)
                    self.assertTrue(writer.received[1]["has_summary"])
                    self.assertFalse(writer.received[1]["has_raw_report"])
                else:
                    self.assertEqual(res.summarizer_calls, 0)
                    self.assertFalse(writer.received[1]["has_summary"])
                    self.assertTrue(writer.received[1]["has_raw_report"])


if __name__ == "__main__":
    unittest.main()
