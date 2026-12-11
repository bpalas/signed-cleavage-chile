"""run_tasks: resultados independientes de workers, guardado por partes y reanudación."""

import pandas as pd
import pytest

from signed_cleavage.parallel import TASK_COL, _demo_task, run_tasks

TASKS = [(p, r) for p in range(3) for r in range(10)]


def _sorted(df):
    return df.drop(columns=TASK_COL).sort_values(["period", "rep"]).reset_index(drop=True)


def test_serial_and_parallel_give_same_results(tmp_path):
    a = run_tasks(_demo_task, TASKS, tmp_path / "a.csv", n_workers=1)
    b = run_tasks(_demo_task, TASKS, tmp_path / "b.csv", n_workers=2,
                  flush_every=5)
    assert len(a) == len(TASKS)
    pd.testing.assert_frame_equal(_sorted(a), _sorted(b))


def test_resume_skips_done_tasks(tmp_path):
    out = tmp_path / "r.csv"
    run_tasks(_demo_task, TASKS[:12], out, n_workers=1)
    calls = []

    def counting(task):
        calls.append(task)
        return _demo_task(task)

    df = run_tasks(counting, TASKS, out, n_workers=1)
    assert len(calls) == len(TASKS) - 12
    assert len(df) == len(TASKS)
    assert df[TASK_COL].is_unique


def test_partial_results_survive_a_crash(tmp_path):
    out = tmp_path / "c.csv"

    def crashing(task):
        if task == TASKS[7]:
            raise RuntimeError("boom")
        return _demo_task(task)

    with pytest.raises(RuntimeError):
        run_tasks(crashing, TASKS, out, n_workers=1, flush_every=3)
    assert len(pd.read_csv(out)) == 7


def test_duplicate_tasks_rejected(tmp_path):
    with pytest.raises(ValueError):
        run_tasks(_demo_task, [(0, 0), (0, 0)], tmp_path / "d.csv", n_workers=1)


def _identity(t):
    return {"v": t}


def test_resume_works_for_non_tuple_tasks(tmp_path):
    # Regression: keys "1" were read back as int 1 and never matched.
    out = tmp_path / "i.csv"
    run_tasks(_identity, [1, 2, None], out, n_workers=1)
    calls = []
    df = run_tasks(lambda t: calls.append(t) or _identity(t), [1, 2, None, 3],
                   out, n_workers=1)
    assert calls == [3]
    assert len(df) == 4 and len(pd.read_csv(out)) == 4


def test_columns_stay_aligned_across_appends(tmp_path):
    out = tmp_path / "o.csv"
    run_tasks(lambda t: {"a": t, "b": -t}, [1, 2], out, n_workers=1)
    run_tasks(lambda t: {"b": -t, "a": t}, [1, 2, 3, 4], out, n_workers=1)
    df = pd.read_csv(out)
    assert (df["a"] == -df["b"]).all()


def test_new_columns_on_resume_are_rejected(tmp_path):
    out = tmp_path / "n.csv"
    run_tasks(lambda t: {"a": t}, [1], out, n_workers=1)
    with pytest.raises(ValueError):
        run_tasks(lambda t: {"a": t, "z": 0}, [1, 2], out, n_workers=1)


def test_partial_last_line_is_dropped_and_rerun(tmp_path):
    out = tmp_path / "p.csv"
    run_tasks(_demo_task, TASKS[:4], out, n_workers=1)
    with open(out, "ab") as fh:  # simulate a crash in the middle of a write
        fh.write(b"9,9,0.1")
    df = run_tasks(_demo_task, TASKS[:6], out, n_workers=1)
    assert len(df) == 6 and len(pd.read_csv(out)) == 6


def test_duplicate_check_runs_before_overwrite(tmp_path):
    out = tmp_path / "k.csv"
    run_tasks(_demo_task, TASKS[:3], out, n_workers=1)
    with pytest.raises(ValueError):
        run_tasks(_demo_task, [(0, 0), (0, 0)], out, n_workers=1, resume=False)
    assert len(pd.read_csv(out)) == 3


def test_return_has_only_requested_tasks(tmp_path):
    out = tmp_path / "s.csv"
    run_tasks(_demo_task, TASKS, out, n_workers=1)
    df = run_tasks(_demo_task, TASKS[:5], out, n_workers=1)
    assert len(df) == 5 and len(pd.read_csv(out)) == len(TASKS)


def test_resume_false_overwrites(tmp_path):
    out = tmp_path / "w.csv"
    run_tasks(_demo_task, TASKS, out, n_workers=1)
    run_tasks(_demo_task, TASKS[:2], out, n_workers=1, resume=False)
    assert len(pd.read_csv(out)) == 2


def test_parallel_resume(tmp_path):
    out = tmp_path / "pr.csv"
    run_tasks(_demo_task, TASKS[:10], out, n_workers=2)
    df = run_tasks(_demo_task, TASKS, out, n_workers=2)
    assert len(df) == len(TASKS) and df[TASK_COL].is_unique
