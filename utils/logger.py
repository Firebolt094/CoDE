"""Structured experiment logger writing `.log` files under `results/`.

Produces three self-contained, immediately flushed files per run:
1. `<run>.log` (mirrored to stdout): full experiment config, loop progress, verification,
   counterexamples, 3-layer feedback summary, accept/reject, baselines, and credit report.
2. `policy_evolution.log` (file-only): strictly how the policy evolves on every CE/Ver step —
   structural diff vs. incumbent, RC1/RC2 pass/fail, accept/reject metrics, and exact `spec_json`.
3. `llm_inputs.log` (file-only): exact verbatim `messages` fed to the LLM on every single call
   (init, patch, RC1/RC2 repair, and JSON parse retries).
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import torch

DEFAULT_RESULTS_DIR: Path = Path(__file__).resolve().parent.parent / "results"


def _get_git_info(repo_dir: Path) -> dict[str, str]:
    info: dict[str, str] = {}
    for key, cmd in (
        ("branch", ["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        ("commit", ["git", "rev-parse", "--short", "HEAD"]),
    ):
        try:
            out = subprocess.check_output(cmd, cwd=str(repo_dir), stderr=subprocess.DEVNULL, text=True).strip()
            if out:
                info[key] = out
        except Exception:
            pass
    return info


def _diff_moe_specs(
    prev_spec: Optional[dict[str, Any]],
    new_spec: Optional[dict[str, Any]],
) -> list[str]:
    """Compute a concise, human-readable structural diff between two `NamedGatedMoE` specs."""
    if not isinstance(new_spec, dict):
        return ["(non-dict policy)"]
    if not isinstance(prev_spec, dict):
        return [
            f"Initial spec: routing={new_spec.get('routing')}, "
            f"units={len(new_spec.get('units', []))}, "
            f"experts={len(new_spec.get('experts', []))}, "
            f"claims={len(new_spec.get('claims', []))}"
        ]

    diffs: list[str] = []
    if prev_spec.get("routing") != new_spec.get("routing"):
        diffs.append(f"routing: {prev_spec.get('routing')!r} -> {new_spec.get('routing')!r}")
    if prev_spec.get("temperature") != new_spec.get("temperature"):
        diffs.append(f"temperature: {prev_spec.get('temperature')} -> {new_spec.get('temperature')}")

    def _named_map(items: Any) -> dict[str, Any]:
        if not isinstance(items, list):
            return {}
        return {
            str(it.get("name", f"#{i}")): it
            for i, it in enumerate(items)
            if isinstance(it, dict)
        }

    # Units diff
    p_units = _named_map(prev_spec.get("units"))
    n_units = _named_map(new_spec.get("units"))
    added_u = [k for k in n_units if k not in p_units]
    removed_u = [k for k in p_units if k not in n_units]
    mod_u = [
        k for k in n_units
        if k in p_units and (
            p_units[k].get("kind") != n_units[k].get("kind")
            or p_units[k].get("w") != n_units[k].get("w")
            or p_units[k].get("b") != n_units[k].get("b")
            or p_units[k].get("inputs") != n_units[k].get("inputs")
        )
    ]
    if added_u:
        diffs.append(f"units added: {added_u}")
    if removed_u:
        diffs.append(f"units removed: {removed_u}")
    if mod_u:
        diffs.append(f"units modified: {mod_u}")

    # Experts diff
    p_exps = _named_map(prev_spec.get("experts"))
    n_exps = _named_map(new_spec.get("experts"))
    added_e = [k for k in n_exps if k not in p_exps]
    removed_e = [k for k in p_exps if k not in n_exps]
    mod_e = [k for k in n_exps if k in p_exps and p_exps[k].get("a") != n_exps[k].get("a")]
    if added_e:
        diffs.append(f"experts added: {added_e}")
    if removed_e:
        diffs.append(f"experts removed: {removed_e}")
    if mod_e:
        diffs.append(f"experts modified: {mod_e}")

    # Gate diff
    p_gate = prev_spec.get("gate") if isinstance(prev_spec.get("gate"), dict) else {}
    n_gate = new_spec.get("gate") if isinstance(new_spec.get("gate"), dict) else {}
    gate_changed = [
        k for k in sorted(set(p_gate) | set(n_gate))
        if (
            not isinstance(p_gate.get(k), dict)
            or not isinstance(n_gate.get(k), dict)
            or p_gate.get(k, {}).get("w") != n_gate.get(k, {}).get("w")
            or p_gate.get(k, {}).get("b") != n_gate.get(k, {}).get("b")
        )
    ]
    if gate_changed:
        diffs.append(f"gate changed: {gate_changed}")

    # Claims diff
    p_cl = {
        str(c.get("id", f"#{i}")): c
        for i, c in enumerate(prev_spec.get("claims") or [])
        if isinstance(c, dict)
    }
    n_cl = {
        str(c.get("id", f"#{i}")): c
        for i, c in enumerate(new_spec.get("claims") or [])
        if isinstance(c, dict)
    }
    added_c = [k for k in n_cl if k not in p_cl]
    removed_c = [k for k in p_cl if k not in n_cl]
    mod_c = [k for k in n_cl if k in p_cl and p_cl[k] != n_cl[k]]
    if added_c:
        diffs.append(f"claims added: {added_c}")
    if removed_c:
        diffs.append(f"claims removed: {removed_c}")
    if mod_c:
        diffs.append(f"claims modified: {mod_c}")

    return diffs or ["(no structural changes vs. incumbent)"]


def resolve_log_path(
    model_type: str,
    llm_type: str,
    verifier_type: str,
    train_path: str | Path,
    save_dir: Optional[str | Path] = None,
    log_file: Optional[str | Path] = None,
    results_root: Path = DEFAULT_RESULTS_DIR,
) -> Path:
    """Resolve the `.log` destination path, defaulting to `results/<data_family>/<run>.log`."""
    if log_file is not None:
        p = Path(log_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_stem = f"{model_type}_{llm_type}_{verifier_type}_{stamp}"

    if save_dir is not None:
        out_dir = Path(save_dir)
    else:
        data_family = Path(train_path).name or "default"
        out_dir = results_root / data_family

    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{run_stem}.log"


class ExperimentLogger:
    """Self-contained file + console logger plus dedicated `policy_evolution.log` & `llm_inputs.log`."""

    def __init__(
        self,
        log_path: Path,
        echo_to_console: bool = True,
        level: int = logging.INFO,
        use_clean_companion_names: bool = False,
    ) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.start_time = time.time()

        if use_clean_companion_names:
            self.policy_log_path = self.log_path.parent / "policy_evolution.log"
            self.llm_input_log_path = self.log_path.parent / "llm_inputs.log"
        else:
            self.policy_log_path = self.log_path.parent / f"{self.log_path.stem}_policy_evolution.log"
            self.llm_input_log_path = self.log_path.parent / f"{self.log_path.stem}_llm_inputs.log"

        file_fmt = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # 1. Main experiment logger (file + optional stdout).
        self._logger = logging.getLogger(f"cegis_dispatch.main.{id(self)}")
        self._logger.setLevel(level)
        self._logger.propagate = False
        self._logger.handlers.clear()

        self._file_handler = logging.FileHandler(self.log_path, mode="w", encoding="utf-8")
        self._file_handler.setLevel(level)
        self._file_handler.setFormatter(file_fmt)
        self._logger.addHandler(self._file_handler)

        self._stream_handler: Optional[logging.StreamHandler] = None
        if echo_to_console:
            console_fmt = logging.Formatter("%(message)s")
            self._stream_handler = logging.StreamHandler(sys.stdout)
            self._stream_handler.setLevel(level)
            self._stream_handler.setFormatter(console_fmt)
            self._logger.addHandler(self._stream_handler)

        # 2. Dedicated policy evolution logger (file-only).
        self._policy_logger = logging.getLogger(f"cegis_dispatch.policy.{id(self)}")
        self._policy_logger.setLevel(logging.INFO)
        self._policy_logger.propagate = False
        self._policy_logger.handlers.clear()
        self._policy_handler = logging.FileHandler(self.policy_log_path, mode="w", encoding="utf-8")
        self._policy_handler.setLevel(logging.INFO)
        self._policy_handler.setFormatter(file_fmt)
        self._policy_logger.addHandler(self._policy_handler)

        # 3. Dedicated verbatim LLM input logger (file-only).
        self._llm_in_logger = logging.getLogger(f"cegis_dispatch.llm_in.{id(self)}")
        self._llm_in_logger.setLevel(logging.INFO)
        self._llm_in_logger.propagate = False
        self._llm_in_logger.handlers.clear()
        self._llm_in_handler = logging.FileHandler(self.llm_input_log_path, mode="w", encoding="utf-8")
        self._llm_in_handler.setLevel(logging.INFO)
        self._llm_in_handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
        self._llm_in_logger.addHandler(self._llm_in_handler)
        self._llm_call_seq: int = 0

    def info(self, msg: str) -> None:
        self._logger.info(msg)

    def info_file_only(self, msg: str) -> None:
        """Write a detailed record to the main `.log` file without flooding stdout."""
        record = self._logger.makeRecord(
            self._logger.name, logging.INFO, fn="", lno=0, msg=msg, args=(), exc_info=None
        )
        self._file_handler.handle(record)

    def warning(self, msg: str) -> None:
        self._logger.warning(msg)

    def error(self, msg: str) -> None:
        self._logger.error(msg)

    def section(self, title: str) -> None:
        bar = "=" * 72
        self._logger.info(f"\n{bar}\n{title}\n{bar}")

    def log_config(
        self,
        config: Any,
        scorer: Any,
        llm_writer: Any,
        verifier: Any,
        n_train: int,
        n_val: int,
    ) -> None:
        self.section("EXPERIMENT CONFIGURATION")
        repo_root = Path(__file__).resolve().parent.parent
        git_info = _get_git_info(repo_root)
        cfg_dict = asdict(config) if is_dataclass(config) else dict(config)

        meta = {
            "log_file": str(self.log_path),
            "policy_evolution_log": str(self.policy_log_path),
            "llm_inputs_log": str(self.llm_input_log_path),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": str(scorer.device),
            "git": git_info,
            "scorer": repr(scorer),
            "llm_writer": type(llm_writer).__name__,
            "llm_model": getattr(getattr(llm_writer, "config", None), "model", None),
            "verifier": getattr(verifier, "name", type(verifier).__name__),
            "train_instances": n_train,
            "val_instances": n_val,
            "config": cfg_dict,
        }
        self._logger.info(json.dumps(meta, indent=2, default=str))
        self._policy_logger.info(
            f"=== POLICY EVOLUTION LOG | model={scorer.model_type} | "
            f"llm={type(llm_writer).__name__}({meta['llm_model']}) | verifier={meta['verifier']} ==="
        )
        self._llm_in_logger.info(
            f"=== VERBATIM LLM INPUTS LOG | llm={type(llm_writer).__name__}({meta['llm_model']}) ==="
        )

    def log_llm_input(
        self,
        meta: dict[str, Any],
        messages: list[dict[str, str]],
    ) -> None:
        """Write the exact messages array sent to the LLM verbatim into `llm_inputs.log`."""
        self._llm_call_seq += 1
        role_tag = str(meta.get("role", "writer")).upper()
        ce = meta.get("ce_iter", "?")
        ver = meta.get("ver_iter", "-")
        attempt = meta.get("attempt", 1)
        backend = meta.get("backend", "llm")
        model = meta.get("model", "n/a")
        bar = "=" * 78
        lines = [
            f"\n{bar}",
            f"CALL #{self._llm_call_seq} [{role_tag}] | CE={ce} | Ver={ver} | attempt={attempt} | backend={backend} | model={model}",
            bar,
        ]
        for idx, msg in enumerate(messages, start=1):
            role = str(msg.get("role", "unknown")).upper()
            content = str(msg.get("content", ""))
            lines.append(f"--- MESSAGE {idx} [{role}] ({len(content)} chars) ---")
            lines.append(content)
        lines.append(f"=== END CALL #{self._llm_call_seq} ===\n")
        self._llm_in_logger.info("\n".join(lines))

    def log_policy_verification_event(
        self,
        ce_iter: int,
        ver_iter: int,
        max_ver_itr: int,
        proposal: Any,
        ver_result: Any,
        prev_incumbent_spec: Optional[dict[str, Any]],
        is_spec_driven: bool,
    ) -> None:
        """Append a focused verification-stage policy record to `policy_evolution.log`."""
        outcome = "VER_PASSED" if ver_result.passed else f"VER_FAILED ({getattr(ver_result, 'repair_stage', 'RC')})"
        lines = [
            f"\n{'-' * 72}",
            f"[CE {ce_iter} | Ver {ver_iter}/{max_ver_itr}] {outcome}",
        ]
        if getattr(proposal, "target", None):
            lines.append(f"  target_clusters: {proposal.target}")
        if proposal.hypothesis:
            lines.append(f"  hypothesis:      {proposal.hypothesis}")
        if proposal.reasoning:
            lines.append(f"  reasoning:       {proposal.reasoning}")

        if is_spec_driven and isinstance(proposal.policy, dict):
            diffs = _diff_moe_specs(prev_incumbent_spec, proposal.policy)
            lines.append("  diff_vs_incumbent:")
            for d in diffs:
                lines.append(f"    * {d}")
            lines.append(f"  spec_json: {json.dumps(proposal.policy)}")

        if ver_result.passed:
            tiers = ", ".join(
                f"{r.get('id')}:{r.get('status')}[{r.get('tier')}]"
                for r in getattr(ver_result, "claim_results", [])
            )
            if tiers:
                lines.append(f"  claims_verified: {tiers}")
            for w in getattr(ver_result, "warnings", []):
                lines.append(f"  sanity_warning:  {w}")
        else:
            lines.append(f"  verification_failure: {ver_result.feedback}")

        self._policy_logger.info("\n".join(lines))

    def log_policy_eval_event(
        self,
        ce_iter: int,
        accepted: bool,
        train_gap: float,
        train_cmax: float,
        val_gap: float,
        val_cmax: float,
        best_val_gap: float,
        delta_vs_incumbent: float,
        prev_rejected_count: int,
        proposal: Any,
        policy_snapshot: Optional[dict[str, Any]],
        is_spec_driven: bool,
    ) -> None:
        """Append the train/val simulation accept/reject outcome to `policy_evolution.log`."""
        status = "ACCEPTED" if accepted else "REJECTED"
        delta_str = f"{delta_vs_incumbent:+.4f}" if delta_vs_incumbent != float("-inf") else "initial"
        action = (
            f"new_incumbent (purged_rejected={prev_rejected_count})"
            if accepted and prev_rejected_count > 0
            else ("new_incumbent" if accepted else "rolled_back_to_incumbent")
        )
        lines = [
            f"[CE {ce_iter} | EVAL] {status} — {action}",
            f"  train: gap={train_gap:.4f} ({train_gap * 100:.2f}%), cmax={train_cmax:.2f}",
            f"  val:   gap={val_gap:.4f} ({val_gap * 100:.2f}%), cmax={val_cmax:.2f}, "
            f"delta={delta_str}, best_val_gap={best_val_gap:.4f}",
        ]
        if accepted and is_spec_driven and isinstance(policy_snapshot, dict):
            lines.append(f"  incumbent_spec_json: {json.dumps(policy_snapshot)}")
        self._policy_logger.info("\n".join(lines))

    def log_proposal(
        self,
        ce_iter: int,
        ver_iter: int,
        max_ver_itr: int,
        proposal: Any,
        is_spec_driven: bool,
    ) -> None:
        header = f"[CE {ce_iter} | Ver {ver_iter}/{max_ver_itr}] LLM Proposal"
        if getattr(proposal, "target", None):
            header += f" | target={proposal.target}"
        if proposal.hypothesis:
            header += f" | hypothesis={proposal.hypothesis!r}"
        self._logger.info(header)
        if proposal.reasoning:
            self._logger.info(f"  reasoning: {proposal.reasoning}")
        if is_spec_driven and isinstance(proposal.policy, dict):
            spec = proposal.policy
            self._logger.info(
                f"  spec summary: version={spec.get('version')}, routing={spec.get('routing')}, "
                f"units={len(spec.get('units', []))}, experts={len(spec.get('experts', []))}, "
                f"claims={len(spec.get('claims', []))}"
            )
            self._logger.info(f"  spec_json: {json.dumps(spec)}")

    def log_verification(
        self,
        ce_iter: int,
        ver_iter: int,
        max_ver_itr: int,
        ver_result: Any,
    ) -> None:
        if ver_result.passed:
            tiers = ", ".join(
                f"{r.get('id')}:{r.get('status')}[{r.get('tier')}]"
                for r in getattr(ver_result, "claim_results", [])
            )
            self._logger.info(
                f"  [CE {ce_iter} | Ver {ver_iter}/{max_ver_itr}] PASSED"
                + (f" ({tiers})" if tiers else "")
            )
            for warn in getattr(ver_result, "warnings", []):
                self._logger.warning(f"  [CE {ce_iter} | Sanity Warning] {warn}")
        else:
            stage = getattr(ver_result, "repair_stage", "RC")
            self._logger.warning(
                f"  [CE {ce_iter} | Ver {ver_iter}/{max_ver_itr}] FAILED ({stage}) -> {ver_result.feedback}"
            )

    def log_counterexamples(
        self,
        ce_iter: int,
        counterexamples: list[Any],
        max_inline: int = 10,
    ) -> None:
        if not counterexamples:
            self._logger.info(f"  [CE {ce_iter}] Counterexamples: 0")
            return
        ok_records = [ce for ce in counterexamples if getattr(ce, "status", "ok") == "ok"]
        fail_records = [ce for ce in counterexamples if getattr(ce, "status", "ok") != "ok"]
        total_queries = sum(int(getattr(ce, "n_queries", 0)) for ce in counterexamples)
        total_time = sum(float(getattr(ce, "solve_time", 0.0)) for ce in counterexamples)
        self._logger.info(
            f"  [CE {ce_iter}] Counterexamples: {len(ok_records)} ok, {len(fail_records)} failed "
            f"(CP-SAT queries={total_queries}, solve_time={total_time:.2f}s):"
        )
        for idx, ce in enumerate(ok_records[:max_inline], start=1):
            self._logger.info(f"    {idx}. {ce.summary}")
        if len(ok_records) > max_inline:
            self._logger.info(f"    ... ({len(ok_records) - max_inline} more ok counterexample(s))")
        for rec in fail_records:
            self._logger.warning(f"    [FAIL] {rec.summary}")

    def log_feedback_report(self, ce_iter: int, report: Any) -> None:
        if report is None:
            return
        trim_notes: list[str] = []
        if getattr(report, "trimmed_layer3", False):
            trim_notes.append("L3_trimmed")
        if getattr(report, "trimmed_layer2", False):
            trim_notes.append("L2_trimmed")
        trim_str = f" | {','.join(trim_notes)}" if trim_notes else ""
        self._logger.info(
            f"  [CE {ce_iter}] Feedback Report: {len(report.clusters)} cluster(s), "
            f"top_ids={report.cluster_ids}, chars={len(report.text)}/{report.max_report_chars}{trim_str}"
        )
        self._logger.info(report.layer1_text)
        if report.layer2_text:
            self._logger.info(report.layer2_text)
        if getattr(report, "layer3_text", ""):
            self.info_file_only(report.layer3_text)
        if getattr(report, "footer_text", ""):
            self.info_file_only(report.footer_text)

    def log_counterexample_summary(
        self,
        ce_iter: int,
        stall_counter: int,
        summary_result: Any,
        is_refresh: bool = False,
    ) -> None:
        """Log the <=MAX_WORDS counterexample summary produced by the Summarizer Agent."""
        if summary_result is None:
            return
        trunc_tag = " [word-capped]" if getattr(summary_result, "truncated", False) else ""
        fb_tag = " [fallback]" if getattr(summary_result, "used_fallback", False) else ""
        kind_lbl = "Counterexample Summary (REFRESH)" if is_refresh else "Counterexample Summary"
        header = (
            f"  [CE {ce_iter} | Stall {stall_counter}] {kind_lbl} "
            f"({summary_result.word_count}/{summary_result.max_words} words, "
            f"{summary_result.elapsed_s:.2f}s, model={summary_result.model}{trunc_tag}{fb_tag}):"
        )
        self._logger.info(header)
        self._logger.info(f"    {summary_result.summary}")
        self._policy_logger.info(f"\n{header}\n    {summary_result.summary}")

    def log_credit_report(self, credit_report: Optional[dict[str, Any]]) -> None:
        if not credit_report:
            return

        def _usd(v: Any) -> str:
            return f"${float(v):,.4f}" if v is not None else "n/a"

        self.section("OPENROUTER CREDIT REPORT")
        self._logger.info(
            f"LLM Calls: {credit_report.get('llm_calls', 0)} | "
            f"Key Label: {credit_report.get('key_label') or 'n/a'}"
        )
        self._logger.info(
            f"Key Credits Used This Run:     {_usd(credit_report.get('key_credits_used'))} "
            f"(key total used={_usd(credit_report.get('key_usage_end'))}, "
            f"key remaining={_usd(credit_report.get('key_limit_remaining'))} / "
            f"limit={_usd(credit_report.get('key_limit'))})"
        )
        self._logger.info(
            f"Account Credits Used This Run: {_usd(credit_report.get('account_credits_used'))} "
            f"(account remaining={_usd(credit_report.get('account_remaining_credits'))} / "
            f"total={_usd(credit_report.get('account_total_credits'))})"
        )
        if credit_report.get("errors"):
            self._logger.warning(f"Credit API notices: {'; '.join(credit_report['errors'])}")

    def log_test_benchmark_eval(self, rec: dict[str, Any]) -> None:
        """Log one completed background held-out benchmark (e.g., Taillard1993) evaluation."""
        bmk = rec.get("benchmark", "test")
        p_idx = rec.get("policy_idx", "?")
        ce_iter = rec.get("ce_iter", "?")
        cmax = float(rec.get("mean_makespan", 0.0))
        bks = float(rec.get("mean_bks", 0.0))
        gap_pct = float(rec.get("mean_gap_ub", 0.0)) * 100.0
        elapsed = float(rec.get("eval_elapsed_s", 0.0))
        pdir = rec.get("policy_dir", "")
        self._logger.info(
            f"[TEST {bmk} | Policy #{p_idx} (CE {ce_iter})] "
            f"mean_cmax={cmax:.2f} (BKS={bks:.2f}, gap={gap_pct:.2f}%, "
            f"bks_hits={rec.get('n_bks_hits', 0)}/{rec.get('n_instances', 0)}, "
            f"{elapsed:.2f}s) -> {pdir}"
        )

    def log_final_summary(
        self,
        result: Any,
        ckpt_path: Optional[Path] = None,
        spec_path: Optional[Path] = None,
        summary_path: Optional[Path] = None,
        plot_paths: Optional[list[Path]] = None,
        credit_report: Optional[dict[str, Any]] = None,
    ) -> None:
        elapsed = time.time() - self.start_time
        self.section("EXPERIMENT SUMMARY")
        self._logger.info(
            f"Elapsed: {elapsed:.2f}s | CE iterations: {result.ce_iterations} | "
            f"Ver failures: {result.ver_failures_total} | Stall: {result.stall_counter} | "
            f"Converged: {result.converged} | Stopped by stall: {result.stopped_due_to_stall}"
        )
        self._logger.info(
            f"Best Train Gap: {result.best_train_gap:.4f} | Best Val Gap: {result.best_val_gap:.4f}"
            + (
                f" (Val Mean Makespan: {result.val_result.mean_makespan:.2f})"
                if result.val_result is not None
                else ""
            )
        )
        test_hist = getattr(result, "test_benchmark_history", None) or []
        if test_hist:
            bmk = test_hist[-1].get("benchmark", "test")
            best_rec = min(test_hist, key=lambda r: float(r.get("mean_gap_ub", float("inf"))))
            latest_rec = test_hist[-1]
            self._logger.info(
                f"Held-Out Test ({bmk}, {len(test_hist)} accepted policies): "
                f"Best Policy #{best_rec['policy_idx']} (CE {best_rec['ce_iter']}) "
                f"cmax={best_rec['mean_makespan']:.2f} (gap={best_rec['mean_gap_ub'] * 100:.2f}%) | "
                f"Latest Policy #{latest_rec['policy_idx']} (CE {latest_rec['ce_iter']}) "
                f"cmax={latest_rec['mean_makespan']:.2f} (gap={latest_rec['mean_gap_ub'] * 100:.2f}%)"
            )
        if result.hypothesis_history:
            self._logger.info("Hypothesis Evolution:")
            for idx, h in enumerate(result.hypothesis_history, start=1):
                gap_str = f", val_gap={h.val_gap:.4f}" if h.val_gap is not None else ""
                self._logger.info(f"  H{idx} [CE {h.ce_iter} | {h.status}{gap_str}]: {h.hypothesis}")
        if ckpt_path is not None:
            self._logger.info(f"Saved checkpoint:      {ckpt_path}")
        if spec_path is not None:
            self._logger.info(f"Saved best spec:       {spec_path}")
        if summary_path is not None:
            self._logger.info(f"Saved summary:         {summary_path}")
        for p in plot_paths or []:
            self._logger.info(f"Saved plot:            {p}")
        self._logger.info(f"Policy evolution log:  {self.policy_log_path}")
        self._logger.info(f"Exact LLM inputs log:  {self.llm_input_log_path}")
        self._logger.info(f"Full experiment log:   {self.log_path}")
        if credit_report:
            self.log_credit_report(credit_report)

    def close(self) -> None:
        for lg in (self._logger, self._policy_logger, self._llm_in_logger):
            for handler in list(lg.handlers):
                try:
                    handler.flush()
                    handler.close()
                finally:
                    lg.removeHandler(handler)
