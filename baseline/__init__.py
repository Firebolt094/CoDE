"""Classical fast heuristic baselines for JSSP (e.g. INSA insertion heuristic)."""

from .insa import solve_insa, solve_insa_batch

__all__ = ["solve_insa", "solve_insa_batch"]
