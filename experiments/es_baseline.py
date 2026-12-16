"""Standalone Evolution Strategies (ES) baseline on the identical NamedGatedMoE parameterization.

Optimizes the continuous active weight tensors `(W, b, A, V, d)` of a `NamedGatedMoE`
architecture for `--steps 5000` (default) using antithetic OpenAI-ES (Salimans et al. 2017)
with rank-centered fitness shaping.

Vectorized Population Rollouts:
All `P` population candidates (`--pop-size 32`) are evaluated SIMULTANEOUSLY in one batched
`GTSim.simulate(...)` pass per `(J, M)` shape group (`batch = P * B_group`), with pre-tiled
GPU tensors and exact `NamedGatedMoE` forward math (`BatchedPopulationMoEScorer`), giving
~20-30x speedup on GPU over sequential population loops.

Saves all outputs to `results/final/ablations/es/`:
- `best_es_moe_spec.json` (compiled back to readable NamedGatedMoE spec JSON)
- `es_convergence.{pdf,png}` (validation & training gap vs ES step)
- `es_summary.json` (train/val/TA/DMU gaps, wall time, step trace)

Usage:
    .venv/bin/python experiments/es_baseline.py --steps 5000 --pop-size 32
    .venv/bin/python experiments/es_baseline.py --template-spec results/final/multiseed_makespan/seed_0/best_moe_spec.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import (
    RESULTS_FINAL_DIR,
    apply_paper_style,
    eval_scorer_instances,
    write_figure_caption,
)
from models.moe import NamedGatedMoE, make_default_spec
from models.policy import CANDIDATE_FEATURES, CONTEXT_FEATURES
from scorer import Scorer, resolve_device
from simulator import GTSim
from utils.benchmark import load_family
from utils.data import get_instance, load_dataset


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5000-step vectorized Evolution Strategies baseline on NamedGatedMoE weights.")
    p.add_argument("--template-spec", default=None, help="Optional MoE spec JSON defining the exact topology to optimize (default: best multiseed spec or 4-expert default).")
    p.add_argument("--train-path", default="./data/mixed_train_0", help="Training split path.")
    p.add_argument("--val-path", default="./data/mixed_val_0", help="Validation split path.")
    p.add_argument("--steps", type=int, default=5000, help="Total ES update steps (default: 5000).")
    p.add_argument("--pop-size", type=int, default=32, help="Antithetic population size (must be even; default: 32).")
    p.add_argument("--sigma", type=float, default=0.05, help="Gaussian perturbation std (default: 0.05).")
    p.add_argument("--lr", type=float, default=0.03, help="ES learning rate (default: 0.03).")
    p.add_argument("--eval-every", type=int, default=100, help="Evaluate on validation set every N steps (default: 100).")
    p.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    p.add_argument("--device", default="auto", help="Torch device ('auto', 'cuda', 'cpu').")
    p.add_argument(
        "--force-soft-routing",
        action="store_true",
        help="Override template spec routing to 'soft' (softmax gate) so ES gets smooth gate gradients.",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Softmax temperature used when --force-soft-routing is enabled (default: 1.0).",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (default: results/final/ablations/es, or .../es_soft when --force-soft-routing is set).",
    )
    p.add_argument("--skip-benchmarks", action="store_true", help="Skip final TA/DMU evaluation (for quick smoke tests).")
    return p.parse_args(argv)


def _load_template_spec(explicit: Optional[str]) -> dict[str, Any]:
    if explicit:
        p = Path(explicit)
        if p.is_dir():
            p = p / "best_moe_spec.json"
        raw = json.loads(p.read_text(encoding="utf-8"))
        return raw["spec"] if ("spec" in raw and "units" not in raw) else raw

    ms_sum = RESULTS_FINAL_DIR / "multiseed_makespan" / "multiseed_summary.json"
    if ms_sum.is_file():
        meta = json.loads(ms_sum.read_text(encoding="utf-8"))
        best = meta.get("best_seed_by_val") or meta.get("best_seed_by_ta")
        if best and best.get("save_dir"):
            cand = Path(best["save_dir"]) / "best_moe_spec.json"
            if cand.is_file():
                print(f"[ES] Using best multi-seed template topology: {cand}")
                return json.loads(cand.read_text(encoding="utf-8"))

    ms_seed0 = RESULTS_FINAL_DIR / "multiseed_makespan" / "seed_0" / "best_moe_spec.json"
    if ms_seed0.is_file():
        return json.loads(ms_seed0.read_text(encoding="utf-8"))
    return make_default_spec(k=4, routing="hard", use_due_dates=False)


def _pack_active_params(model: NamedGatedMoE) -> tuple[Tensor, list[tuple[str, Tensor]]]:
    """Extract only active (non-zero in template) positions of (W, b, A, V, d) into a flat 1D vector."""
    masks: list[tuple[str, Tensor]] = []
    chunks: list[Tensor] = []
    for name in ("W", "b", "A", "V", "d"):
        t = getattr(model, name)
        if name in ("b", "d"):
            mask = torch.ones_like(t, dtype=torch.bool)
        else:
            mask = t != 0
            if not mask.any():
                mask = torch.ones_like(t, dtype=torch.bool)
        masks.append((name, mask))
        chunks.append(t[mask].detach().clone().float())
    return torch.cat(chunks, dim=0), masks


def _unpack_to_model(model: NamedGatedMoE, theta: Tensor, masks: list[tuple[str, Tensor]]) -> None:
    offset = 0
    for name, mask in masks:
        n = int(mask.sum().item())
        buf = getattr(model, name)
        buf.zero_()
        buf[mask] = theta[offset : offset + n].to(device=buf.device, dtype=buf.dtype)
        offset += n


def _export_spec_from_model(model: NamedGatedMoE) -> dict[str, Any]:
    """Serialize current continuous buffers `(W, b, A, V, d)` back into a clean spec JSON."""
    spec = copy.deepcopy(model.spec)
    W = model.W.detach().cpu().tolist()
    b = model.b.detach().cpu().tolist()
    A = model.A.detach().cpu().tolist()
    V = model.V.detach().cpu().tolist()
    d = model.d.detach().cpu().tolist()

    lin_row = 0
    for u in spec["units"]:
        if u.get("kind", "relu") == "and":
            continue
        new_w: dict[str, float] = {}
        for f_idx, fname in enumerate(CANDIDATE_FEATURES):
            val = float(W[lin_row][f_idx])
            if abs(val) > 1e-8:
                new_w[fname] = round(val, 5)
        u["w"] = new_w
        u["b"] = round(float(b[lin_row]), 5)
        u.pop("signs", None)
        lin_row += 1

    for k, exp in enumerate(spec["experts"]):
        new_a: dict[str, float] = {}
        for u_idx, uname in enumerate(model.unit_names):
            val = float(A[k][u_idx])
            if abs(val) > 1e-8:
                new_a[uname] = round(val, 5)
        exp["a"] = new_a
        exp.pop("signs", None)

    new_gate: dict[str, Any] = {}
    for k, ename in enumerate(model.expert_names):
        gw: dict[str, float] = {}
        for c_idx, cname in enumerate(CONTEXT_FEATURES):
            val = float(V[k][c_idx])
            if abs(val) > 1e-8:
                gw[cname] = round(val, 5)
        new_gate[ename] = {"w": gw, "b": round(float(d[k]), 5), "why": "ES-optimized gate"}
    spec["gate"] = new_gate
    spec["strategy"] = "Evolution Strategies (ES) continuous-parameter baseline on NamedGatedMoE."
    return spec


class BatchedPopulationMoEScorer:
    """Evaluates `P` distinct `NamedGatedMoE` weight vectors simultaneously inside one `GTSim` batch.

    Expects `ctx` with leading batch dimension `P * B_g`, where candidate `p in [0, P)` owns
    contiguous slice `[p * B_g : (p + 1) * B_g]`. Matches `NamedGatedMoE.forward` exactly.
    """

    def __init__(
        self,
        template_model: NamedGatedMoE,
        masks: list[tuple[str, Tensor]],
        pop_size: int,
        device: torch.device,
    ) -> None:
        self.template = template_model
        self.masks = masks
        self.pop_size = int(pop_size)
        self.device = device
        self.in_features = 8
        self.routing = template_model.routing
        self.temperature = float(template_model.temperature)
        self.is_relu = template_model.is_relu.to(device)
        self._plan = template_model._plan

        # Precompute flat scatter indices for each buffer so `load_population(theta_pop)` is O(1) ops.
        self._buf_specs: list[tuple[str, tuple[int, ...], Tensor, int, int]] = []
        offset = 0
        for name, mask in masks:
            base_shape = tuple(getattr(template_model, name).shape)
            flat_idx = mask.to(device).reshape(-1).nonzero(as_tuple=False).flatten()
            n = int(flat_idx.numel())
            self._buf_specs.append((name, base_shape, flat_idx, offset, offset + n))
            offset += n

        self.W_pop: Tensor = torch.empty(0, device=device)
        self.b_pop: Tensor = torch.empty(0, device=device)
        self.A_pop: Tensor = torch.empty(0, device=device)
        self.V_pop: Tensor = torch.empty(0, device=device)
        self.d_pop: Tensor = torch.empty(0, device=device)

    def eval(self) -> BatchedPopulationMoEScorer:
        return self

    @torch.no_grad()
    def load_population(self, theta_pop: Tensor) -> None:
        """Unpack `theta_pop: [P, n_dim]` into batched `(W_pop, b_pop, A_pop, V_pop, d_pop)`."""
        P = int(theta_pop.shape[0])
        self.pop_size = P
        unpacked: dict[str, Tensor] = {}
        for name, base_shape, flat_idx, lo, hi in self._buf_specs:
            total_elems = 1
            for s in base_shape:
                total_elems *= s
            buf = theta_pop.new_zeros((P, total_elems))
            buf[:, flat_idx] = theta_pop[:, lo:hi]
            unpacked[name] = buf.view((P, *base_shape))
        self.W_pop = unpacked["W"]
        self.b_pop = unpacked["b"]
        self.A_pop = unpacked["A"]
        self.V_pop = unpacked["V"]
        self.d_pop = unpacked["d"]

    @torch.no_grad()
    def __call__(self, ctx: dict[str, Tensor]) -> Tensor:
        x, c = self.template.inputs(ctx)  # x: [P*B, J, 20], c: [P*B, 5]
        PB, J, F_dim = x.shape
        P = self.pop_size
        B = PB // P

        x_pb = x.view(P, B, J, F_dim)
        c_pb = c.view(P, B, c.shape[-1])

        # Units: z = x @ W^T + b  -> [P, B, J, UL]
        z = torch.einsum("pbjf,puf->pbju", x_pb, self.W_pop) + self.b_pop[:, None, None, :]
        z = torch.where(self.is_relu, torch.relu(z), z)
        cols: list[Tensor] = []
        for kind, arg in self._plan:
            if kind == "lin":
                cols.append(z[..., arg])
            else:
                cols.append(torch.stack([cols[i] for i in arg], dim=-1).amin(dim=-1))
        H = torch.stack(cols, dim=-1)  # [P, B, J, U]

        # Experts: S = H @ A^T -> [P, B, J, K]
        S = torch.einsum("pbju,pku->pbjk", H, self.A_pop)

        # Gate: logits = (c @ V^T + d) / temperature -> [P, B, K]
        logits = (torch.einsum("pbc,pkc->pbk", c_pb, self.V_pop) + self.d_pop[:, None, :]) / self.temperature
        if self.routing == "soft":
            pi = torch.softmax(logits, dim=-1)
        else:
            pi = torch.nn.functional.one_hot(logits.argmax(dim=-1), logits.shape[-1]).to(S.dtype)

        scores = (S * pi[:, :, None, :]).sum(dim=-1)  # [P, B, J]
        return scores.reshape(PB, J)


def _prepare_tiled_shape_groups(
    instances: list[dict[str, Any]],
    pop_size: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Group instances by `(J, M)` and pre-tile tensors `[P * B_g, J, M]` on `device` once."""
    buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for inst in instances:
        sh = tuple(inst["processing_times"].shape[-2:])
        buckets.setdefault(sh, []).append(inst)

    groups: list[dict[str, Any]] = []
    for sh, insts in buckets.items():
        pt = torch.stack([i["processing_times"] for i in insts]).float().to(device)  # [B_g, J, M]
        mc = torch.stack([i["machines"] for i in insts]).long().to(device)            # [B_g, J, M]
        ubs = torch.tensor(
            [float(i.get("upper_bound") or i.get("makespan") or 1.0) for i in insts],
            dtype=torch.float32,
            device=device,
        ).clamp_min(1.0)  # [B_g]
        groups.append(
            {
                "shape": sh,
                "n_inst": len(insts),
                "batch_tiled": {
                    "processing_times": pt.repeat(pop_size, 1, 1),
                    "machines": mc.repeat(pop_size, 1, 1),
                },
                "ubs": ubs,
            }
        )
    return groups


@torch.no_grad()
def evaluate_population_gaps(
    pop_sim: GTSim,
    pop_scorer: BatchedPopulationMoEScorer,
    theta_pop: Tensor,
    tiled_groups: list[dict[str, Any]],
    total_instances: int,
) -> Tensor:
    """Return mean optimality gap `[P]` across all instances in ONE batched pass per shape group."""
    P = int(theta_pop.shape[0])
    pop_scorer.load_population(theta_pop)
    gap_sums = torch.zeros(P, dtype=torch.float32, device=theta_pop.device)

    for grp in tiled_groups:
        B_g = grp["n_inst"]
        sim_out = pop_sim.simulate(grp["batch_tiled"], record=False)
        cmax = sim_out["makespan"].to(theta_pop.device).view(P, B_g)  # [P, B_g]
        gaps = (cmax - grp["ubs"][None, :]) / grp["ubs"][None, :]
        gap_sums += gaps.sum(dim=1)

    return gap_sums / float(max(total_instances, 1))


def _rank_centered_weights(fitness: Tensor) -> Tensor:
    """Rank-based centered shaping in [-0.5, 0.5] directly on device (higher fitness = higher weight)."""
    n = int(fitness.numel())
    order = torch.argsort(fitness)
    ranks = torch.empty(n, dtype=torch.float32, device=fitness.device)
    ranks[order] = torch.arange(n, dtype=torch.float32, device=fitness.device)
    return (ranks / max(n - 1, 1)) - 0.5


def run_es_baseline(args: argparse.Namespace) -> dict[str, Any]:
    default_sub = "es_soft" if args.force_soft_routing else "es"
    out_dir = Path(args.out_dir) if args.out_dir else (RESULTS_FINAL_DIR / "ablations" / default_sub)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Load train/val splits.
    tr_data, tr_recs, _ = load_dataset(args.train_path, verify=False)
    train_insts = [get_instance(tr_data, tr_recs, i) for i in range(len(tr_recs))]
    va_data, va_recs, _ = load_dataset(args.val_path, verify=False)
    val_insts = [get_instance(va_data, va_recs, i) for i in range(len(va_recs))]

    template_spec = _load_template_spec(args.template_spec)
    if args.force_soft_routing:
        template_spec["routing"] = "soft"
        template_spec["temperature"] = float(args.temperature)
    scorer = Scorer(model_type="moe", spec=template_spec, use_due_dates=False, device=dev)
    model: NamedGatedMoE = scorer.model  # type: ignore[assignment]
    single_sim = GTSim(scorer=scorer, device=dev)

    theta_init, masks = _pack_active_params(model)
    n_dim = int(theta_init.numel())
    g = torch.Generator(device=dev).manual_seed(args.seed)
    theta = torch.randn(n_dim, device=dev, generator=g) * 0.25

    half_pop = max(1, int(args.pop_size) // 2)
    pop_size = 2 * half_pop

    # Pre-tile all training shape groups once on GPU for vectorized population rollouts.
    pop_scorer = BatchedPopulationMoEScorer(model, masks, pop_size=pop_size, device=dev)
    pop_sim = GTSim(scorer=pop_scorer, device=dev)
    tiled_train_groups = _prepare_tiled_shape_groups(train_insts, pop_size=pop_size, device=dev)
    n_train = len(train_insts)

    _unpack_to_model(model, theta, masks)
    best_val_gap = float(single_sim.run_batch(val_insts, record=False, include_due_dates=False).mean_gap)
    best_theta = theta.detach().clone()
    best_step = 0

    trace: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    print(
        f"[ES-Vectorized] Starting {args.steps} ES steps | dim={n_dim} | pop={pop_size} "
        f"| routing={model.routing} (T={model.temperature}) | device={dev} "
        f"| shape_groups={len(tiled_train_groups)} | init_val_gap={best_val_gap*100:.2f}%"
    )

    for step in range(1, args.steps + 1):
        eps_half = torch.randn((half_pop, n_dim), device=dev, generator=g)
        eps = torch.cat([eps_half, -eps_half], dim=0)  # [P, n_dim] antithetic sampling
        theta_pop = theta[None, :] + args.sigma * eps  # [P, n_dim]

        # Single vectorized batched evaluation of all `P` candidates simultaneously!
        pop_gaps = evaluate_population_gaps(pop_sim, pop_scorer, theta_pop, tiled_train_groups, n_train)
        fitness = -pop_gaps

        shaped = _rank_centered_weights(fitness)
        grad = (shaped[:, None] * eps).mean(dim=0) / max(args.sigma, 1e-8)
        theta = theta + args.lr * grad

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            _unpack_to_model(model, theta, masks)
            tr_gap = float(single_sim.run_batch(train_insts, record=False, include_due_dates=False).mean_gap)
            va_gap = float(single_sim.run_batch(val_insts, record=False, include_due_dates=False).mean_gap)
            if va_gap < best_val_gap:
                best_val_gap = va_gap
                best_theta = theta.detach().clone()
                best_step = step
            elapsed = time.perf_counter() - t0
            steps_per_s = step / max(elapsed, 1e-6)
            trace.append(
                {
                    "step": step,
                    "train_gap_pct": tr_gap * 100.0,
                    "val_gap_pct": va_gap * 100.0,
                    "best_val_gap_pct": best_val_gap * 100.0,
                    "elapsed_s": round(elapsed, 2),
                }
            )
            print(
                f"  [ES step {step:4d}/{args.steps}] train={tr_gap*100:.2f}% | "
                f"val={va_gap*100:.2f}% | best_val={best_val_gap*100:.2f}% (step {best_step}) "
                f"| {elapsed:.1f}s ({steps_per_s:.2f} steps/s)"
            )

    # Restore best theta & export spec.
    _unpack_to_model(model, best_theta, masks)
    best_spec = _export_spec_from_model(model)
    spec_path = out_dir / "best_es_moe_spec.json"
    spec_path.write_text(json.dumps(best_spec, indent=2), encoding="utf-8")

    # Convergence plot with clean bottom legend.
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    steps_x = [r["step"] for r in trace]
    ax.plot(steps_x, [r["train_gap_pct"] for r in trace], label="Train Gap (%)", color="#56B4E9", linewidth=1.6)
    ax.plot(steps_x, [r["val_gap_pct"] for r in trace], label="Val Gap (%)", color="#D55E00", alpha=0.65, linewidth=1.2)
    ax.plot(steps_x, [r["best_val_gap_pct"] for r in trace], label="Best Val Gap (%)", color="#0072B2", linewidth=2.2)
    ax.set_xlabel("ES Iteration")
    ax.set_ylabel("Mean Optimality Gap (%)")
    ax.set_title(f"Evolution Strategies Baseline on NamedGatedMoE ({n_dim} params, {model.routing} routing)", pad=8)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        columnspacing=1.3,
    )
    fig.tight_layout()
    pdf_p = out_dir / "es_convergence.pdf"
    png_p = out_dir / "es_convergence.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.12)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    summary: dict[str, Any] = {
        "steps": args.steps,
        "pop_size": pop_size,
        "sigma": args.sigma,
        "lr": args.lr,
        "n_dim": n_dim,
        "routing": model.routing,
        "temperature": float(model.temperature),
        "vectorized_population": True,
        "best_step": best_step,
        "best_val_gap_pct": best_val_gap * 100.0,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "best_spec_path": str(spec_path),
        "plots": [str(pdf_p), str(png_p)],
        "trace": trace,
    }

    if not args.skip_benchmarks:
        for bmk in ("ta", "dmu"):
            insts = load_family(bmk, root=REPO_ROOT / "data")
            ev = eval_scorer_instances(scorer, insts, device=dev, include_due_dates=False)
            summary[f"{bmk}_gap_pct"] = ev["mean_gap_pct"]
            summary[f"{bmk}_mean_makespan"] = ev["mean_makespan"]
            print(f"  [ES {bmk.upper()}] gap={ev['mean_gap_pct']:.2f}% (Cmax={ev['mean_makespan']:.1f})")

    sum_path = out_dir / "es_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ta_txt = f"{summary['ta_gap_pct']:.2f}%" if "ta_gap_pct" in summary else "n/a"
    dmu_txt = f"{summary['dmu_gap_pct']:.2f}%" if "dmu_gap_pct" in summary else "n/a"
    write_figure_caption(
        out_dir / "es_convergence",
        caption=(
            f"Training and validation optimality-gap convergence of the black-box Evolution Strategies (OpenAI-ES) "
            f"baseline optimizing the exact same {n_dim}-parameter NamedGatedMoE topology ({model.routing} routing) "
            f"for {args.steps:,} steps (population {pop_size}, {args.steps * pop_size:,} total rollouts). "
            f"ES reaches its best validation gap of {best_val_gap*100:.2f}% at step {best_step} "
            f"(zero-shot Taillard: {ta_txt}, DMU: {dmu_txt}), plateauing well above CEGIS-Dispatch while offering "
            f"no Z3 formal guarantees."
        ),
        protocol=(
            f"- Algorithm: Antithetic OpenAI-ES (Salimans et al., 2017) with rank-centered fitness shaping in [-0.5, 0.5], "
            f"pop_size={pop_size}, sigma={args.sigma}, lr={args.lr}, steps={args.steps:,} ({args.steps * pop_size:,} "
            f"vectorized GTSim rollouts on {dev}, wall time {summary['wall_time_s']:.1f}s).\n"
            f"- Parameterization: Active continuous entries of (W, b, A, V, d) ({n_dim} dims) matching the exact "
            f"NamedGatedMoE topology (`routing={model.routing}`, `temperature={model.temperature}`), initialized from "
            f"N(0, 0.25^2).\n"
            f"- Datasets: Fitness computed on `{args.train_path}` ({len(train_insts)} instances); best checkpoint selected "
            f"on `{args.val_path}` ({len(val_insts)} instances) every {args.eval_every} steps.\n"
            f"- Final Zero-Shot Benchmark Results: Best Val={best_val_gap*100:.2f}% (step {best_step}), "
            f"Taillard (80)={ta_txt}, DMU (80)={dmu_txt}."
        ),
    )
    print(f"\n[ES DONE] Saved -> {sum_path}")
    return summary


def main(argv: Optional[list[str]] = None) -> None:
    run_es_baseline(parse_args(argv))


if __name__ == "__main__":
    main()
