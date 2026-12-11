"""
parallel.py
===========
Ejecución paralela robusta de réplicas (modelos nulos, bootstrap).

Motivo (dic 2026): varias corridas de nulos se lanzaron a la vez con pools de
18 workers sobre 20 núcleos lógicos, con BLAS multihilo en cada worker. El
resultado fue sobresuscripción de CPU, memoria comprometida al límite
(``_ArrayMemoryError``) y pérdida de todas las réplicas, porque ``pool.map``
no escribe nada hasta terminar.

``run_tasks`` evita esos tres problemas:

1. Fija ``OMP/MKL/OPENBLAS_NUM_THREADS=1`` antes de crear los workers
   (en Windows, con ``spawn``, los hijos heredan el entorno).
2. Usa por defecto ``cpu_count() - 2`` workers, para dejar aire al sistema.
3. Usa ``imap_unordered`` y escribe los resultados a disco cada
   ``flush_every`` réplicas. Si la corrida se cae, al relanzarla con el mismo
   ``out_path`` se saltan las tareas ya hechas (``resume=True``).

Reproducibilidad: cada tarea debe derivar su semilla de su propia
identidad (p. ej. ``np.random.default_rng([periodo, rep])``), no del orden de
ejecución; así el resultado no depende del número de workers ni del orden en
que terminan.

Uso::

    from signed_cleavage.parallel import run_tasks

    tasks = [(p, mode, r) for p in periods for mode in ("global", "strat")
             for r in range(R)]
    df = run_tasks(job, tasks, out_path=OUT / "replicas.csv",
                   initializer=init, initargs=(snap,))

``job(task)`` e ``initializer`` deben ser funciones a nivel de módulo
(importables por los workers) y ``job`` devuelve un ``dict`` de escalares con
siempre las mismas claves. En Windows el script que llama a ``run_tasks`` debe
proteger su punto de entrada con ``if __name__ == "__main__":``.

Regla práctica: lanzar **un** nulo pesado a la vez. Dos ``run_tasks``
simultáneos con los workers por defecto vuelven a sobresuscribir la máquina.
"""

from __future__ import annotations

import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import pandas as pd

TASK_COL = "_task"
_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def default_workers(reserve: int = 2) -> int:
    """Número de workers por defecto: núcleos lógicos menos ``reserve``."""
    return max(1, (os.cpu_count() or 1) - reserve)


def _limit_threads() -> None:
    for var in _THREAD_VARS:
        os.environ[var] = "1"


def _call(args: tuple[Callable, Any]) -> tuple[str, dict]:
    func, task = args
    return repr(task), func(task)


def _trim_partial_line(out_path: Path) -> None:
    """Drop a last line left incomplete by a crash during a write."""
    if not out_path.exists() or out_path.stat().st_size == 0:
        return
    data = out_path.read_bytes()
    if not data.endswith(b"\n"):
        cut = data.rfind(b"\n")
        out_path.write_bytes(data[:cut + 1] if cut >= 0 else b"")


def _header(out_path: Path) -> list[str] | None:
    if not out_path.exists() or out_path.stat().st_size == 0:
        return None
    return list(pd.read_csv(out_path, nrows=0).columns)


def _done_tasks(out_path: Path) -> set[str]:
    # Task keys are reprs: read them as text, or "5" comes back as int 5 and
    # "None" as NaN, and no task would ever match on resume.
    if _header(out_path) is None:
        return set()
    return set(pd.read_csv(out_path, usecols=[TASK_COL], dtype=str,
                           keep_default_na=False)[TASK_COL])


def _append(out_path: Path, rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    header = _header(out_path)
    if header is None:
        df.to_csv(out_path, index=False)
        return
    extra = set(df.columns) - set(header)
    if extra:
        raise ValueError(f"run_tasks: results have new columns {sorted(extra)} "
                         f"not in {out_path.name}; use another out_path or "
                         "resume=False")
    # Write in the file's column order; keys missing in this chunk stay empty.
    df.reindex(columns=header).to_csv(out_path, mode="a", header=False,
                                      index=False)


def run_tasks(
    func: Callable[[Any], dict],
    tasks: Sequence[Any] | Iterable[Any],
    out_path: str | Path,
    n_workers: int | None = None,
    initializer: Callable | None = None,
    initargs: tuple = (),
    flush_every: int = 200,
    chunksize: int = 4,
    resume: bool = True,
    progress_every: float = 30.0,
) -> pd.DataFrame:
    """
    Ejecuta ``func(task)`` para cada tarea y guarda los resultados en CSV.

    Parameters
    ----------
    func : callable
        Función a nivel de módulo; recibe una tarea y devuelve un ``dict``.
    tasks : secuencia
        Identidades de tarea (tuplas de escalares). Su ``repr`` se guarda en la
        columna ``_task`` y sirve para retomar.
    out_path : ruta
        CSV de salida. Se escribe en partes (append).
    n_workers : int, opcional
        Default ``cpu_count() - 2``. Con ``n_workers=1`` corre en serie, sin
        pool (útil para depurar).
    initializer, initargs :
        Como en ``multiprocessing.Pool``: para cargar los datos una vez por
        worker en vez de enviarlos con cada tarea.
    flush_every : int
        Cada cuántos resultados se escribe a disco.
    chunksize : int
        Tareas por envío a cada worker. Bajo = mejor balance y avance más fino.
    resume : bool
        Si ``out_path`` existe, saltar las tareas ya guardadas. Con
        ``resume=False`` el archivo se sobrescribe.
    progress_every : float
        Segundos entre líneas de avance (a stderr).

    Returns
    -------
    pd.DataFrame con una fila por tarea de ``tasks`` (incluidas las hechas en
    corridas previas). Filas de otras tareas que estén en el archivo no se
    devuelven, pero se conservan en disco.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = list(tasks)
    keys = [repr(t) for t in tasks]
    if len(set(keys)) != len(keys):
        raise ValueError("run_tasks: task identities (repr) must be unique")

    if not resume and out_path.exists():
        out_path.unlink()
    _trim_partial_line(out_path)
    done = _done_tasks(out_path) if resume else set()
    pending = [t for t, key in zip(tasks, keys) if key not in done]

    n_workers = n_workers or default_workers()
    total = len(pending)
    print(f"[run_tasks] {total} pending of {len(tasks)} tasks, "
          f"{n_workers} workers -> {out_path}", file=sys.stderr, flush=True)

    buffer: list[dict] = []
    t0 = last = time.perf_counter()
    n_done = 0

    def handle(key: str, res: dict) -> None:
        nonlocal n_done, last
        row = dict(res)
        row[TASK_COL] = key
        buffer.append(row)
        n_done += 1
        if len(buffer) >= flush_every:
            _append(out_path, buffer)
            buffer.clear()
        now = time.perf_counter()
        if now - last >= progress_every or n_done == total:
            last = now
            rate = n_done / (now - t0)
            eta = (total - n_done) / rate if rate > 0 else float("nan")
            print(f"[run_tasks] {n_done}/{total} "
                  f"({100 * n_done / total:.1f}%) "
                  f"{rate:.2f} task/s, ETA {eta / 60:.1f} min",
                  file=sys.stderr, flush=True)

    try:
        if total == 0:
            pass
        elif n_workers == 1:
            if initializer is not None:
                initializer(*initargs)
            for t in pending:
                handle(*_call((func, t)))
        else:
            _limit_threads()
            ctx = get_context("spawn")
            with ctx.Pool(n_workers, initializer=initializer,
                          initargs=initargs) as pool:
                for key, res in pool.imap_unordered(
                        _call, [(func, t) for t in pending],
                        chunksize=chunksize):
                    handle(key, res)
    finally:
        if buffer:
            _append(out_path, buffer)

    if _header(out_path) is None:
        return pd.DataFrame()
    df = pd.read_csv(out_path, dtype={TASK_COL: str}, keep_default_na=False,
                     na_values=[""])
    # Exactly the requested tasks (older rows for other tasks stay on disk).
    wanted = set(keys)
    df = df[df[TASK_COL].isin(wanted)].drop_duplicates(TASK_COL, keep="last")
    return df.reset_index(drop=True)


# ---- Tarea de ejemplo (usada por los tests; debe ser importable) ----------- #

def _demo_task(task: tuple[int, int]) -> dict:
    import numpy as np
    period, rep = task
    rng = np.random.default_rng([period, rep])
    return {"period": period, "rep": rep, "value": float(rng.normal())}
