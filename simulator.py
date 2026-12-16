from dataclasses import dataclass, field
from typing import Any, Optional
from pathlib import Path

import torch
from torch import Tensor

from models.policy import context_features  # PATCH


@dataclass
class SimulationResult:
    """Batch evaluation result from the Giffler-Thompson simulator."""

    mean_makespan: float
    mean_gap: float
    makespans: list[float]
    traces: list[Any] = field(default_factory=list)
    mean_tardiness: float = 0.0
    tardinesses: list[float] = field(default_factory=list)
    mean_tardiness_gap: float = 0.0


def collate_instances(
    instances: list[dict[str, Any]],
    include_due_dates: bool = True,
) -> dict[str, Tensor]:
    """Stack a list of per-instance dicts into the batched tensor dict expected by `GTSim.simulate`."""
    batch: dict[str, Tensor] = {
        "processing_times": torch.stack([inst["processing_times"] for inst in instances]).float(),
        "machines": torch.stack([inst["machines"] for inst in instances]).long(),
    }
    if include_due_dates and all("due_dates" in inst for inst in instances):
        batch["due_dates"] = torch.stack([inst["due_dates"] for inst in instances]).float()
    return batch


class GTSim:
    def __init__(self, scorer, device="cpu"):
        self.scorer = scorer
        self.device = device


    def simulate(self, instances, record=False):

        processing_times = instances["processing_times"].to(self.device)  #[B, J, M]
        machines = instances["machines"].to(self.device)  #[B, J, M]
        due_dates = instances["due_dates"].to(self.device) if "due_dates" in instances else None

        B, J, M = processing_times.shape

        mu = processing_times.mean((1, 2))        # [B], to sacle ime-valued features by it so the scorer sees ratios instead of raw times.

    
        # work left from op k: how much work is left for op k to complete on each machine.
        work_left_from_op = torch.cat([processing_times.flip(-1).cumsum(-1).flip(-1), processing_times.new_zeros(B, J, 1)], -1)

        # machine load: how much work is on each machine.
        machine_load = torch.zeros(B, M, device=self.device).scatter_add_(1, machines.flatten(1), processing_times.flatten(1))

        # next operation to schedule: which operation should be scheduled next?
        next_op = torch.zeros(B, J, dtype=torch.long, device=self.device)

        # clock simulator keep to track when each job (operation) is ready to scheduled after finishing its last operation.
        job_ready = torch.zeros(B, J, device=self.device)

        # machine ready: when each machine is ready to schedule the next operation.
        machine_ready = torch.zeros(B, M, device=self.device)

        # start time of each operation: when each operation should be scheduled. This is the output of the scheduler.
        start = torch.zeros(B, J, M, device=self.device)

        ar = torch.arange(B, device=self.device) #  instance indeices, it is used to pick exactly one entry per instance from batched tensors.

        log = [] if record else None
        INF = float("inf")

        for _ in range(J * M): # Scheduler has to run J.M number of steps in order to schedule each opertaion
            
            # check if all operations are scheduled
            done = next_op >= M 
            
            # clamp the next operation to the last machine so finished jobs have a valid index
            k = next_op.clamp(max=M - 1) 

            # get the processing time of the next operation
            p = processing_times.gather(2, k[..., None])[..., 0] 

            # get the machine of the next operation
            m = machines.gather(2, k[..., None])[..., 0] 

            # get the machine ready time of the next operation
            mr = machine_ready.gather(1, m) 

            # get the earliest start time of the next operation
            est = torch.maximum(job_ready, mr) 

            # get the earliest completion time of the next operation
            ect = torch.where(done, torch.full_like(est, INF), est + p) 

            # get the operation with the earliest completion time
            cstar, jstar = ect.min(1)

            # get the machine of the operation with the earliest completion time
            mstar = m.gather(1, jstar[:, None])[:, 0] 

            # Prepare the conflict set
            conflict = (~done) & (m == mstar[:, None]) & (est < cstar[:, None])


            # Prepare the feature set 
            k1 = (k + 1).clamp(max=M - 1) #index of the job's following operation.
            last = k >= M - 1 # is this the last operation on the machine?  Ture when current operation is the final one
            next_pt = torch.where(last, torch.zeros_like(p), processing_times.gather(2, k1[..., None])[..., 0])
            next_m = machines.gather(2, k1[..., None])[..., 0]
            next_load = torch.where(last, torch.zeros_like(p), machine_load.gather(1, next_m))


            work_left = work_left_from_op.gather(2, k[..., None])[..., 0]
            ops_left = (M - k).float()

            wait = (mr - job_ready).clamp(min=0)
            idle = (job_ready - mr).clamp(min=0)

            # scale the features by the mean processing time
            mu_ = mu[:, None]

            cols = [p / mu_, work_left / (M * mu_), ops_left / M, wait / mu_, idle / mu_, next_pt / mu_,
                    next_load / (J * mu_), k.float() / M]
            if due_dates is not None:
                cols += [(due_dates - est - work_left) / (M * mu_), (due_dates - est) / (M * mu_)]
            else:
                cols += [torch.zeros_like(p), torch.zeros_like(p)]
            F = torch.stack(cols, -1)
            C = context_features(next_op, conflict, machine_load, mstar, F, J, M, mu)  # PATCH
            ctx = {"F": F, "p": p, "est": est, "work_left": work_left, "ops_left": ops_left, "wait": wait,
                "idle": idle, "due": due_dates, "mu": mu, "conflict": conflict}
            ctx["C"] = C  # PATCH

            scores = self.scorer(ctx).float()
            scores = torch.where(conflict, scores, torch.full_like(scores, -INF))
            choice = scores.argmax(1)                                           # ties -> lowest job index
            s = est[ar, choice]
            c = s + p[ar, choice]
            mc = m[ar, choice]
            kc = k[ar, choice]
            start[ar, choice, kc] = s
            job_ready[ar, choice] = c
            machine_ready[ar, mc] = c
            machine_load[ar, mc] -= p[ar, choice]
            next_op[ar, choice] += 1


            if log is not None:
                log.append({"F": F.cpu(), "conflict": conflict.cpu(), "scores": scores.cpu(), "choice": choice.cpu(),
                            "machine": mstar.cpu()})
                log[-1]["C"] = C.cpu()  # PATCH

        out: Any = {"makespan": job_ready.amax(1).cpu(), "completion": job_ready.cpu(), "start": start.cpu()}
        out["tardiness"] = ((job_ready - due_dates).clamp(min=0).sum(1).cpu() if due_dates is not None
                            else torch.zeros(B))
        if log is not None:
            out["log"] = log
        return out

    def run_batch(
        self,
        instances: list[dict[str, Any]],
        record: bool = True,
        include_due_dates: Optional[bool] = None,
    ) -> SimulationResult:
        """Collate instances (uniform or mixed `(J, M)` shapes), run `simulate()`, and compute makespan/gap stats."""
        if not instances:
            return SimulationResult(mean_makespan=0.0, mean_gap=0.0, makespans=[], traces=[])
        if include_due_dates is None:
            include_due_dates = getattr(self.scorer, "in_features", 10) == 10

        # Group indices by (J, M) shape so both uniform and mixed-configuration splits run vectorized.
        shape_groups: dict[tuple[int, int], list[int]] = {}
        for idx, inst in enumerate(instances):
            sh = tuple(inst["processing_times"].shape[-2:])
            shape_groups.setdefault(sh, []).append(idx)

        makespans: list[float] = [0.0] * len(instances)
        gaps: list[float] = [0.0] * len(instances)
        tardinesses: list[float] = [0.0] * len(instances)
        tardiness_gaps: list[float] = [0.0] * len(instances)
        traces: list[Any] = [None] * len(instances)

        if hasattr(self.scorer, "eval"):
            self.scorer.eval()

        with torch.no_grad():
            for orig_indices in shape_groups.values():
                sub_insts = [instances[i] for i in orig_indices]
                batch_dict = collate_instances(sub_insts, include_due_dates=include_due_dates)
                sim_out = self.simulate(batch_dict, record=record)

                sub_cmax = [float(v) for v in sim_out["makespan"].tolist()]
                sub_tard = [float(v) for v in sim_out["tardiness"].tolist()]
                step_logs = sim_out.get("log") or []
                sim_starts = sim_out["start"]

                for local_b, orig_i in enumerate(orig_indices):
                    inst = instances[orig_i]
                    cmax_i = sub_cmax[local_b]
                    opt_ub = float(inst.get("upper_bound") or inst.get("makespan") or cmax_i)
                    gap_i = (cmax_i - opt_ub) / max(opt_ub, 1.0)
                    makespans[orig_i] = cmax_i
                    gaps[orig_i] = gap_i

                    tard_i = sub_tard[local_b]
                    tardinesses[orig_i] = tard_i
                    t_opt_raw = inst.get("tardiness_opt")
                    if t_opt_raw is None:
                        t_opt_raw = inst.get("tardiness_upper_bound")
                    if t_opt_raw is not None:
                        t_opt = float(t_opt_raw)
                        if tard_i <= t_opt:
                            t_gap_i = 0.0
                        else:
                            pt_t = inst["processing_times"]
                            m_cnt = max(int(pt_t.shape[-1]), 1)
                            fallback_scale = float(pt_t.float().sum().item()) / float(m_cnt)
                            t_gap_i = (tard_i - t_opt) / max(t_opt, fallback_scale if t_opt <= 0.0 else t_opt, 1.0)
                    else:
                        t_gap_i = 0.0
                    tardiness_gaps[orig_i] = t_gap_i

                    traces[orig_i] = {
                        "instance_name": inst.get("name", f"inst_{orig_i}"),
                        "makespan": cmax_i,
                        "gap": gap_i,
                        "tardiness": tard_i,
                        "tardiness_gap": t_gap_i,
                        "sim_start": sim_starts[local_b],
                        "step_logs": step_logs,
                        "batch_idx": local_b,
                    }

        mean_cmax = sum(makespans) / max(len(makespans), 1)
        mean_gap = sum(gaps) / max(len(gaps), 1)
        mean_tard = sum(tardinesses) / max(len(tardinesses), 1)
        mean_tard_gap = sum(tardiness_gaps) / max(len(tardiness_gaps), 1)
        return SimulationResult(
            mean_makespan=mean_cmax,
            mean_gap=mean_gap,
            makespans=makespans,
            traces=traces,
            mean_tardiness=mean_tard,
            tardinesses=tardinesses,
            mean_tardiness_gap=mean_tard_gap,
        )