"""Run the cells of the experiment grid unattended: select some, skip the ones already complete, run each as its own process.

A cell is one generated experiment config (``configs/experiments/grid_<model>_<setup>.yaml``). Each runs as a separate
``scripts/run_experiment.py`` process with its output in ``logs/<cell>.log``, so a crash never takes the others down, cells can
run in parallel, and the freeze refusal shows up as a failed cell with the reason. Re-running the same command resumes: a cell
that finished (a ``summary.json`` with every expected result and nothing skipped for budget) is skipped; a cell that stopped
half-way is run again from scratch in a new run directory (a partial run cannot be merged; the report takes the newest run).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import CONFIGS, ROOT, load_yaml
from .grid import GRID_PATH, experiments

SETUP_RANK = ["closed_book", "single", "single_verifier", "single_orchestrator", "single_high_effort", "single_self_consistency"]


@dataclass(frozen=True)
class Cell:
    name: str
    path: Path
    group: str
    stage: str
    model: str
    setup: str
    repeats: int


def all_cells() -> list[Cell]:
    grid = load_yaml(GRID_PATH)
    group_of = {m: g for g, spec in grid["groups"].items() for m in spec["models"]}
    cells = []
    for name, exp in experiments(grid).items():
        cells.append(Cell(name, CONFIGS / "experiments" / f"{name}.yaml", group_of[exp["model"]], exp["stage"], exp["model"],
                          exp["setup"], exp["repeats"]))
    return cells


def select(cells: list[Cell], *, group: str | None = None, models: list[str] | None = None, setups: list[str] | None = None,
           stage: str | None = None) -> list[Cell]:
    """The cells matching every given filter, cheapest first: Haiku before Sonnet (a quick end-to-end check), then by setup."""
    out = [c for c in cells if (not group or c.group == group) and (not models or c.model in models)
           and (not setups or c.setup in setups) and (not stage or c.stage == stage)]
    return sorted(out, key=lambda c: ("haiku" not in c.model, c.model, SETUP_RANK.index(c.setup) if c.setup in SETUP_RANK else 99))


def run_dirs(cell: Cell, runs_dir: Path) -> list[Path]:
    pat = re.compile(rf"^\d{{8}}T\d{{6}}Z_{re.escape(cell.name)}_[0-9a-f]{{8}}$")
    return sorted(p for p in runs_dir.glob(f"*_{cell.name}_*") if p.is_dir() and pat.match(p.name))


def status(cell: Cell, expected_records: int, runs_dir: Path = ROOT / "runs") -> tuple[str, Path | None]:
    """('complete' | 'partial' | 'missing', the newest run directory). Complete = a finished run with every expected result."""
    dirs = run_dirs(cell, runs_dir)
    if not dirs:
        return "missing", None
    for d in reversed(dirs):
        f = d / "summary.json"
        if f.exists():
            s: dict[str, Any] = json.loads(f.read_text())
            if s.get("n_records") == expected_records and not s.get("skipped_over_budget"):
                return "complete", d
    return "partial", dirs[-1]


def thread_budget(parallel: int, cpus: int) -> int:
    """Threads per cell process. Every process embeds queries with torch, which by default uses all cores; several processes doing
    that at once oversubscribe the machine and (OpenMP threads spin while they wait) crawl: four cells on 20 cores sat at a load
    average of 57 and produced nothing in six minutes. Each cell gets its share of the cores."""
    return max(1, cpus // max(1, parallel))


def limit_threads(parallel: int, cpus: int | None = None) -> int:
    """Cap the numeric-library threads of this process and of every cell process it launches (they inherit the environment)."""
    import os

    n = thread_budget(parallel, cpus or os.cpu_count() or 1)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, str(n))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return n


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire(lock: Path) -> bool:
    """Take the lock of a cell (a file holding our pid). False if another live process holds it: two runners must never run the
    same cell, which would run it twice and spend twice. A lock left by a process that died is taken over."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                holder = int(lock.read_text().strip() or 0)
            except (ValueError, OSError):
                holder = 0
            if holder and holder != os.getpid() and _alive(holder):
                return False
            lock.unlink(missing_ok=True)  # stale: its owner is gone
            continue
        with os.fdopen(fd, "w") as f:
            f.write(str(os.getpid()))
        return True
    return False


Launch = Callable[[Cell, Path, bool], int]


def subprocess_launch(cell: Cell, log: Path, allow_unfrozen: bool) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "scripts" / "run_experiment.py"), str(cell.path)] + (["--allow-unfrozen"] if allow_unfrozen else [])
    with log.open("w") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT).returncode


def expected_records(cell: Cell) -> int:
    from .eval.runner import ExperimentConfig, select_questions

    exp = ExperimentConfig(**load_yaml(cell.path))
    return len(select_questions(exp)) * exp.repeats


def refusal_reason(log: Path) -> str | None:
    text = log.read_text() if log.exists() else ""
    m = re.search(r"PromptsNotFrozen: (.*)", text)
    return m.group(1).strip() if m else None


def run_cells(cells: list[Cell], *, parallel: int = 1, allow_unfrozen: bool = False, dry_run: bool = False,
              launch: Launch = subprocess_launch, runs_dir: Path = ROOT / "runs", logs_dir: Path = ROOT / "logs",
              expected: Callable[[Cell], int] = expected_records, out: Callable[[str], None] = print) -> dict[str, list[str]]:
    """Run the cells that are not complete. Returns the cell names by outcome: skipped, ran, failed, refused."""
    todo: list[Cell] = []
    result: dict[str, list[str]] = {"skipped": [], "ran": [], "failed": [], "refused": [], "busy": []}
    for c in cells:
        st, d = status(c, expected(c), runs_dir)
        out(f"{c.name}: {st}" + (f" ({d.name})" if d else "") + (" -> run" if st != "complete" else " -> skip"))
        if st == "complete":
            result["skipped"].append(c.name)
        else:
            todo.append(c)
    if dry_run or not todo:
        return result
    out(f"\nrunning {len(todo)} cells, {parallel} at a time; logs in {logs_dir}")

    def one(c: Cell) -> tuple[Cell, int | None, float]:
        t0 = time.time()
        if status(c, expected(c), runs_dir)[0] == "complete":  # finished meanwhile, e.g. by another runner
            return c, None, 0.0
        lock = logs_dir / f"{c.name}.lock"
        if not acquire(lock):
            return c, -1, 0.0
        try:
            out(f"  start  {c.name}")
            return c, launch(c, logs_dir / f"{c.name}.log", allow_unfrozen), time.time() - t0
        finally:
            lock.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        for c, rc, secs in pool.map(one, todo):
            if rc is None:
                result["skipped"].append(c.name)
                out(f"  skip   {c.name}: already complete")
                continue
            if rc == -1 and secs == 0.0:
                result["busy"].append(c.name)
                out(f"  BUSY   {c.name}: another runner is running this cell; not started twice")
                continue
            st, d = status(c, expected(c), runs_dir)
            if rc == 0 and st == "complete":
                result["ran"].append(c.name)
                out(f"  done   {c.name} in {secs / 60:.1f} min -> {d.name if d else ''}")
            else:
                why = refusal_reason(logs_dir / f"{c.name}.log")
                result["refused" if why else "failed"].append(c.name)
                label = "REFUSED" if why else "FAILED "
                out(f"  {label} {c.name} (exit {rc}, {st}): {why or 'see ' + str(logs_dir / (c.name + '.log'))}")
    return result
