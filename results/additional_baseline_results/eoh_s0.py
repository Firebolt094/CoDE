
import numpy as np

def priority(cand: np.ndarray, ctx: np.ndarray) -> np.ndarray:
    """Score the candidate operations of one dispatching decision (batched over B instances).
    cand: float array [B, J, 20]. Columns 0-9 are the raw features
          p, work_left, ops_left, wait, idle, next_pt, next_load, job_progress, slack, due_gap
          and columns 10-19 are the same features minus their minimum over the conflict set.
    ctx:  float array [B, 5] = progress, conflict_frac, load_ratio, mload, tardy_frac.
    Return float array [B, J]; the highest-scoring job in the conflict set is dispatched.
    """
    import numpy as np

    p = cand[..., 0]
    mask = p > 0.0

    x = cand[..., :10]
    B, J, K = x.shape

    valid = mask[..., None]

    x_min = np.where(valid, x, np.inf).min(axis=1, keepdims=True)
    x_max = np.where(valid, x, -np.inf).max(axis=1, keepdims=True)

    rng = x_max - x_min
    rng = np.where(rng > 1e-12, rng, 1.0)

    z = (x - x_min) / rng
    z = np.clip(z, 0.0, 1.0)
    z = np.where(valid, z, 0.0)

    directions = np.array(
        [-1.0, 1.0, 1.0, 1.0, -1.0,
         -1.0, 1.0, 1.0, -1.0, -1.0],
        dtype=float,
    )

    b = np.where(directions[None, None, :] > 0.0, z, 1.0 - z)
    b = np.clip(b, 0.0, 1.0)

    progress = ctx[:, 0:1]
    conflict = ctx[:, 1:2]
    load_ratio = ctx[:, 2:3]
    mload = ctx[:, 3:4]
    tardy = ctx[:, 4:5]

    w_p = 0.5 + 1.4 * conflict + 0.8 * (1.0 - progress) + 0.3 * mload
    w_work = 0.8 + 1.6 * (1.0 - progress) + 0.9 * load_ratio + 0.6 * mload
    w_ops = 0.5 + 0.9 * (1.0 - progress) + 0.5 * conflict
    w_wait = 0.4 + 1.1 * tardy + 0.7 * conflict
    w_idle = 0.4 + 0.7 * mload + 0.5 * load_ratio
    w_next_pt = 0.5 + 0.9 * mload + 0.6 * load_ratio
    w_next_load = 0.7 + 1.1 * mload + 0.8 * load_ratio
    w_prog = 0.5 + 1.0 * progress + 0.4 * conflict
    w_slack = 0.5 + 1.3 * tardy + 0.3 * conflict
    w_due = 0.4 + 1.0 * tardy + 0.3 * load_ratio

    weights = np.concatenate(
        [w_p, w_work, w_ops, w_wait, w_idle,
         w_next_pt, w_next_load, w_prog, w_slack, w_due],
        axis=1,
    )
    weights = weights / (weights.sum(axis=1, keepdims=True) + 1e-12)

    gamma = (2.0 + 1.5 * conflict)[:, :, None]
    b_exp = b ** gamma
    neg_exp = (1.0 - b) ** gamma

    pos = np.sum(weights[:, None, :] * b_exp, axis=2)
    neg = np.sum(weights[:, None, :] * neg_exp, axis=2)

    score = pos - 0.75 * neg

    score = score + 0.25 * conflict * b[..., 0]
    score = score + 0.20 * mload * b[..., 1]
    score = score + 0.20 * tardy * b[..., 8]
    score = score + 0.15 * tardy * b[..., 9]

    score = np.where(mask, score, -np.inf)
    return score.astype(float)

