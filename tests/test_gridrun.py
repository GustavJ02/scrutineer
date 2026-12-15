from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from scrutineer.gridrun import Cell, all_cells, run_cells, run_dirs, select, status


def cell(name: str = "grid_m_single", model: str = "m", setup: str = "single") -> Cell:
    return Cell(name, Path(f"{name}.yaml"), "api", "all", model, setup, 3)


def make_run(runs: Path, c: Cell, stamp: str = "20261214T100000Z", n: int | None = 6, skipped: int = 0, hash8: str = "abcd1234") -> Path:
    d = runs / f"{stamp}_{c.name}_{hash8}"
    d.mkdir(parents=True)
    if n is not None:  # summary.json only exists for a run that finished
        (d / "summary.json").write_text(json.dumps({"n_records": n, "skipped_over_budget": skipped}))
    return d


def test_the_grid_has_35_cells_and_the_filters_work() -> None:
    cells = all_cells()
    assert len(cells) == 35 and {c.group for c in cells} == {"api", "local", "home_4b", "home_9b"}
    assert len(select(cells, group="api")) == 10 and len(select(cells, group="local", stage="first")) == 9
    assert [c.setup for c in select(cells, models=["claude-haiku-5-5"])] == ["closed_book", "single", "single_verifier", "single_orchestrator",
                                                                             "single_high_effort"]
    assert [c.name for c in select(cells, setups=["single"], group="api")] == ["grid_claude-haiku-5-5_single", "grid_claude-sonnet-5-5_single"]
    assert select(cells, group="api")[0].model == "claude-haiku-5-5"  # cheap end-to-end check first


def test_status_complete_partial_missing_and_names_do_not_collide(tmp_path: Path) -> None:
    c, other = cell("grid_m_single"), cell("grid_m_single_verifier", setup="single_verifier")
    assert status(c, 6, tmp_path) == ("missing", None)
    make_run(tmp_path, other, n=6)  # a different cell whose name starts with ours
    assert run_dirs(c, tmp_path) == [] and status(c, 6, tmp_path)[0] == "missing"
    make_run(tmp_path, c, n=None)  # crashed before summary.json
    assert status(c, 6, tmp_path)[0] == "partial"
    make_run(tmp_path, c, stamp="20261214T110000Z", n=4, hash8="11112222")  # finished but fewer results than expected
    assert status(c, 6, tmp_path)[0] == "partial"
    make_run(tmp_path, c, stamp="20261214T120000Z", n=6, skipped=2, hash8="33334444")  # runs skipped over the budget cap
    assert status(c, 6, tmp_path)[0] == "partial"
    good = make_run(tmp_path, c, stamp="20261214T130000Z", n=6, hash8="55556666")
    assert status(c, 6, tmp_path) == ("complete", good)


def test_complete_cells_are_skipped_the_rest_run_and_failures_do_not_stop_the_others(tmp_path: Path) -> None:
    runs, logs = tmp_path / "runs", tmp_path / "logs"
    runs.mkdir()
    done, ok, bad, frozen = (cell(f"grid_m_{s}", setup=s) for s in ("closed_book", "single", "single_verifier", "single_orchestrator"))
    make_run(runs, done, n=6)
    launched: list[str] = []

    def launch(c: Cell, log: Path, allow: bool) -> int:
        launched.append(c.name)
        log.parent.mkdir(parents=True, exist_ok=True)
        if c is ok:
            make_run(runs, c, n=6)
            log.write_text("fine")
            return 0
        if c is frozen:
            log.write_text("Traceback ...\nscrutineer.freeze.PromptsNotFrozen: refusing to run test-split questions: no freeze\n")
            return 1
        log.write_text("boom")
        return 1

    lines: list[str] = []
    res = run_cells([done, ok, bad, frozen], launch=launch, runs_dir=runs, logs_dir=logs, expected=lambda c: 6, out=lines.append)
    assert launched == [ok.name, bad.name, frozen.name]  # the complete cell was not launched; one failure did not stop the next
    assert res == {"skipped": [done.name], "ran": [ok.name], "failed": [bad.name], "refused": [frozen.name], "busy": []}
    text = "\n".join(lines)
    assert "REFUSED grid_m_single_orchestrator" in text and "no freeze" in text and "FAILED  grid_m_single_verifier" in text
    # running the same command again skips what finished and retries the rest
    launched.clear()
    run_cells([done, ok, bad], launch=launch, runs_dir=runs, logs_dir=logs, expected=lambda c: 6, out=lines.append)
    assert launched == [bad.name]


def test_dry_run_launches_nothing_and_parallel_runs_cells_at_the_same_time(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    cells = [cell(f"grid_m_c{i}") for i in range(4)]
    calls = []
    res = run_cells(cells, dry_run=True, launch=lambda *a: calls.append(a) or 0, runs_dir=runs, expected=lambda c: 6, out=lambda s: None)
    assert calls == [] and res["skipped"] == []
    active = peak = 0
    lock = threading.Lock()

    def launch(c: Cell, log: Path, allow: bool) -> int:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.15)
        make_run(runs, c, n=6)
        with lock:
            active -= 1
        return 0

    res = run_cells(cells, parallel=3, launch=launch, runs_dir=runs, logs_dir=tmp_path / "logs", expected=lambda c: 6, out=lambda s: None)
    assert len(res["ran"]) == 4 and 2 <= peak <= 3


def test_allow_unfrozen_is_passed_on(tmp_path: Path) -> None:
    seen: list[bool] = []
    run_cells([cell()], allow_unfrozen=True, launch=lambda c, log, allow: seen.append(allow) or 1, runs_dir=tmp_path,
              logs_dir=tmp_path / "l", expected=lambda c: 6, out=lambda s: None)
    assert seen == [True]


def test_parallel_cells_share_the_cores_instead_of_each_taking_all(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import os

    from scrutineer.gridrun import limit_threads, thread_budget

    assert [thread_budget(p, 20) for p in (1, 2, 4, 9, 40)] == [20, 10, 5, 2, 1]  # never below one thread
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TOKENIZERS_PARALLELISM"):
        monkeypatch.delenv(var, raising=False)
    assert limit_threads(4, cpus=20) == 5
    assert os.environ["OMP_NUM_THREADS"] == os.environ["MKL_NUM_THREADS"] == "5" and os.environ["TOKENIZERS_PARALLELISM"] == "false"
    monkeypatch.setenv("OMP_NUM_THREADS", "3")  # an explicit setting by the user wins
    limit_threads(4, cpus=20)
    assert os.environ["OMP_NUM_THREADS"] == "3"


def test_two_runners_never_run_the_same_cell(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    from scrutineer.gridrun import acquire

    runs, logs = tmp_path / "runs", tmp_path / "logs"
    runs.mkdir()
    c = cell("grid_m_single")
    lock = logs / f"{c.name}.lock"
    assert acquire(lock) and lock.read_text() == str(os.getpid())
    assert acquire(lock)  # our own lock is not a conflict for us
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])  # a live process holding the cell
    try:
        lock.write_text(str(other.pid))
        launched: list[str] = []
        res = run_cells([c], launch=lambda *a: launched.append("x") or 0, runs_dir=runs, logs_dir=logs, expected=lambda x: 6, out=lambda s: None)
        assert launched == [] and res["busy"] == [c.name] and lock.read_text() == str(other.pid)  # not started, lock untouched
    finally:
        other.kill()
        other.wait()
    # the holder died: its stale lock is taken over, and the lock is released after the run
    res = run_cells([c], launch=lambda cc, log, allow: (make_run(runs, cc, n=6), 0)[1], runs_dir=runs, logs_dir=logs, expected=lambda x: 6,
                    out=lambda s: None)
    assert res["ran"] == [c.name] and not lock.exists()


def test_a_cell_that_finished_while_waiting_is_not_launched_again(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    a, b = cell("grid_m_closed_book", setup="closed_book"), cell("grid_m_single")
    launched: list[str] = []

    def launch(c: Cell, log: Path, allow: bool) -> int:
        launched.append(c.name)
        make_run(runs, c, n=6)
        if c is a:  # while we run a, another runner finishes b
            make_run(runs, b, n=6, hash8="99998888")
        return 0

    res = run_cells([a, b], launch=launch, runs_dir=runs, logs_dir=tmp_path / "logs", expected=lambda x: 6, out=lambda s: None)
    assert launched == [a.name] and res["ran"] == [a.name] and res["skipped"] == [b.name]
