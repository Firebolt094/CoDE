"""JSSP benchmark family loader and dataset discovery helpers."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Optional

import torch

FAMILIES: dict[str, str] = {
    "ta": "Taillard1993",
    "dmu": "DemirkolMehtaUzsoy1998",
    "abz": "AdamsBalasZawack1988",
    "ft": "FisherThompson1963",
    "la": "Lawrence1984",
    "orb": "ApplegateCook1991",
    "swv": "StorerWuVaccari1992",
    "yn": "YamadaNakano1992",
    "tai": "DacolTeppan2022/standard",
}

# Classic benchmark families (82 instances total).
CLASSIC: list[str] = ["ft", "la", "abz", "orb", "swv", "yn"]

# Standard literature benchmark families (excludes ultra-large 1000x1000 `tai` unless requested).
STANDARD_BENCHMARKS: list[str] = ["ft", "la", "abz", "orb", "swv", "yn", "ta", "dmu"]

# Singer & Pinedo (1998) weighted-tardiness set: 22 instances of 10 x 10.
SINGER_PINEDO_BASE: list[str] = (
    ["abz5", "abz6"]
    + [f"la{i}" for i in range(16, 25)]
    + ["ft10"]
    + [f"orb{i:02d}" for i in range(1, 11)]
)

ROOT = Path("./data")


def read_file(file_path: str | Path) -> str:
    """Read a benchmark `.txt` or single-entry `.zip` file into text."""
    path = Path(file_path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "r") as zip_ref:
            return zip_ref.read(zip_ref.namelist()[0]).decode()
    return path.read_text()


def parse_jssp(content: str, name: str = "placeholder") -> dict[str, torch.Tensor]:
    """Parse standard rectangular JSSP text format into `machines` and `processing_times` `(J, M)`."""
    lines = [
        line.split()
        for line in content.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    J, M = int(lines[0][0]), int(lines[0][1])

    jobs = lines[1:]
    rows: list[list[int]] = []
    for j, line in enumerate(jobs):
        values = [int(x) for x in line]
        if len(values) != 2 * M:
            raise ValueError(
                f"{name}: job {j} has {len(values) // 2} operations, expected {M} "
                "(non-rectangular or re-entrant instances need a different simulator)"
            )
        rows.append(values)

    if len(rows) != J:
        raise ValueError(f"{name}: expected {J} jobs, got {len(rows)}")

    t = torch.tensor(rows, dtype=torch.int64)
    machines = t[:, ::2].long()
    processing_times = t[:, 1::2].long()

    expected_m = list(range(M))
    for j in range(J):
        if sorted(machines[j].tolist()) != expected_m:
            raise ValueError(
                f"{name}: job {j} uses machines {machines[j].tolist()} "
                f"which are not a permutation of 0..{M - 1}"
            )

    return {"machines": machines, "processing_times": processing_times}


def load_solution(root: str | Path = ROOT) -> dict[str, dict[str, Any]]:
    """Load Best-Known Solutions (BKS) from `<root>/solutions/bks.json`."""
    solution_path = Path(root) / "solutions" / "bks.json"
    solutions: dict[str, dict[str, Any]] = {}
    with open(solution_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        for d in data:
            solutions[d["instance"]] = {
                "lower_bound": d["lower_bound"],
                "upper_bound": d["upper_bound"],
                "closed": d["lower_bound"] == d["upper_bound"],
                "family": d.get("family"),
                "size": d.get("size"),
            }
    return solutions


def load_family(
    family_name: str,
    root: str | Path = ROOT,
    names: Optional[set[str] | list[str]] = None,
) -> list[dict[str, Any]]:
    """Load all (or filtered `names`) instances of a benchmark family paired with BKS bounds."""
    if family_name not in FAMILIES:
        raise KeyError(f"Unknown benchmark family {family_name!r}. Available: {sorted(FAMILIES)}")

    root_path = Path(root)
    family_path = root_path / "instances" / "text" / FAMILIES[family_name]
    files = sorted(p for p in family_path.iterdir() if p.suffix in (".txt", ".zip"))
    solutions = load_solution(root=root_path)

    wanted = set(names) if names is not None else None
    found: set[str] = set()
    out: list[dict[str, Any]] = []

    for p in files:
        name = p.stem
        if wanted is not None and name not in wanted:
            continue
        found.add(name)

        content = read_file(p)
        jssp = parse_jssp(content, name=name)
        if name not in solutions:
            raise KeyError(f"Solution for instance {name!r} not found in bks.json")

        sol = solutions[name]
        out.append(
            {
                "name": name,
                "family": family_name,
                "machines": jssp["machines"],
                "processing_times": jssp["processing_times"],
                "upper_bound": sol["upper_bound"],
                "lower_bound": sol["lower_bound"],
                "closed": sol["closed"],
                "status": "OPTIMAL" if sol["closed"] else "FEASIBLE",
            }
        )

    if wanted is not None:
        missing = sorted(wanted - found)
        if missing:
            raise KeyError(f"Instance(s) not found in family {family_name!r}: {missing}")
    return out


def group_by_size(instances: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group instances by `(J, M)` shape (supports both 2D `(J, M)` and 3D `(B, J, M)` tensors)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for instance in instances:
        J, M = instance["processing_times"].shape[-2:]
        groups.setdefault(f"{J}x{M}", []).append(instance)
    return groups


def benchmark_families(
    families: list[str],
    root: str | Path = ROOT,
    prefix: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Load multiple benchmark families and group each by `JxM` size."""
    out: dict[str, list[dict[str, Any]]] = {}
    for family_name in families:
        instances = load_family(family_name, root=root)
        groups = group_by_size(instances)
        for size, items in groups.items():
            key = f"{family_name}_{size}" if prefix else size
            out.setdefault(key, []).extend(items)
    return out


def list_available_datasets(root: str | Path = ROOT) -> dict[str, list[str]]:
    """Discover synthetic tensor splits and standard/large benchmark families under `root`."""
    root_path = Path(root)
    synthetic: list[str] = []
    if root_path.is_dir():
        for entry in sorted(root_path.iterdir()):
            if entry.is_dir() and (entry / "instances.pt").is_file() and (entry / "records.jsonl").is_file():
                synthetic.append(entry.name)

    benchmarks: list[str] = []
    large_benchmarks: list[str] = []
    for fam, subdir in FAMILIES.items():
        if (root_path / "instances" / "text" / subdir).is_dir():
            if fam == "tai":
                large_benchmarks.append(fam)
            else:
                benchmarks.append(fam)

    return {
        "synthetic": synthetic,
        "benchmarks": benchmarks,
        "large_benchmarks": large_benchmarks,
    }


def summary_benchmark(benchmark: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Count total and closed instances per family and size."""
    summary: dict[str, Any] = {}
    for names, instances in benchmark.items():
        family_name = names.split("_")[0]
        size = names.split("_")[1]
        closed = sum(1 for inst in instances if inst.get("closed"))
        total = len(instances)
        summary.setdefault(family_name, {}).setdefault(size, {"total": 0, "closed": 0})
        summary[family_name][size]["total"] += total
        summary[family_name][size]["closed"] += closed
    return summary
