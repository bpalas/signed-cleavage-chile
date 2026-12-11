"""
metrics/dividing_line.py
========================
Línea divisoria L_t (Definición D15 de la tesis) y utilidades derivadas.

    g_i     = nº de aristas de i hacia nodos asignados (x_j != 0)
    nu_i    = (A x)_i restringido a los bloques = Σ_{j∈A} A_ij − Σ_{j∈B} A_ij
    tau_t   = beta (2 max|S_m| + 1)
    L_t     = { i neutral : g_i > tau_t }   (excluye nombres basura)

Funciones:
  classify_signs        tipo de relación de un miembro de L_t con los bloques
  formal_line           filas por actor de L_t + resumen del periodo
  line_transition       persistencia de L_t entre dos periodos frente a una base
                        estratificada (por g o por grado) de quienes no estaban
  sign_test_greater     prueba de signos unilateral (obs > base) entre periodos
  negative_ties_by_bloc negativas de un actor hacia su propio bloque de
                        coalición vs. el otro

Usado por scripts/analysis_dividing_line.py y
scripts/analysis_dividing_line_persistence.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

JUNK = {"0", "nan", ""}
G_BINS = (1, 3, 6, 10)          # estratos de g:   1-2, 3-5, 6-9, 10+
DEG_BINS = (1, 3, 5, 10)        # estratos de grado: 1-2, 3-4, 5-9, 10+


def classify_signs(pos_a: float, pos_b: float, to_a: int, to_b: int) -> str:
    if to_a == 0 and to_b == 0:
        return "solo_neutrales"
    if to_a and to_b:
        if pos_a > 0.5 and pos_b > 0.5:
            return "puente"
        if pos_a < 0.5 and pos_b < 0.5:
            return "blanco_comun"
        return "cruzado_equilibrado"
    return "un_bloque"


def line_threshold(x, beta: float) -> float:
    """tau_t = beta (2 max|S_m| + 1)."""
    x = np.asarray(x)
    size = max(int(np.sum(x == 1)), int(np.sum(x == -1)))
    return beta * (2 * size + 1)


def formal_line(A, nodes, x, period: str, beta: float = 0.01, junk=JUNK):
    """
    Línea divisoria de D15: neutrales con g_i > tau_t = beta (2 max|S_m| + 1).
    Devuelve (resumen del periodo, filas por actor de L_t).
    El resumen cuenta las violaciones de |nu_i| <= tau_t entre los neutrales.
    """
    C = A.tocoo()
    tau = line_threshold(x, beta)
    rows, viol = [], 0
    for i in np.where(np.asarray(x) == 0)[0]:
        if str(nodes[i]) in junk:
            continue
        m = C.row == i
        nb, sg = C.col[m], C.data[m]
        to_a, to_b = x[nb] == 1, x[nb] == -1
        nu = float(sg[to_a].sum() - sg[to_b].sum())
        g = int(to_a.sum() + to_b.sum())
        if abs(nu) > tau + 1e-9:
            viol += 1
        if g <= tau:
            continue
        pa = float(np.mean(sg[to_a] > 0)) if to_a.any() else np.nan
        pb = float(np.mean(sg[to_b] > 0)) if to_b.any() else np.nan
        rows.append({"period": period, "actor": nodes[i], "deg": int(m.sum()), "g": g,
                     "to_a": int(to_a.sum()), "to_b": int(to_b.sum()),
                     "to_neutral": int(m.sum()) - g, "nu": nu, "abs_nu_over_g": abs(nu) / g,
                     "bound_tau_over_g": tau / g, "pos_a": pa, "pos_b": pb,
                     "tipo": classify_signs(pa, pb, int(to_a.sum()), int(to_b.sum()))})
    return {"tau": tau, "n_line": len(rows), "violations": viol}, rows


def node_table(A, nodes, x, period: str, beta: float = 0.01, junk=JUNK) -> pd.DataFrame:
    """Una fila por nodo real: grado, g, bloque y pertenencia a L_t."""
    x = np.asarray(x)
    nz = abs(A) > 0
    deg = np.asarray(nz.sum(axis=1)).ravel().astype(int)
    g = np.asarray(nz @ (x != 0).astype(float)).ravel().astype(int)
    tau = line_threshold(x, beta)
    names = np.asarray(nodes, dtype=object).astype(str)
    d = pd.DataFrame({"period": period, "actor": names, "deg": deg, "g": g,
                      "block": x.astype(int), "tau": tau})
    d["in_line"] = (d.block == 0) & (d.g > tau)
    return d[~d.actor.isin(junk)].reset_index(drop=True)


def _stratum(v: np.ndarray, bins) -> np.ndarray:
    return np.digitize(v, bins)          # 0 = por debajo del primer corte


def line_transition(prev: pd.DataFrame, nxt: pd.DataFrame, by: str = "g",
                    bins=G_BINS, eligible_only: bool = False) -> dict:
    """
    Persistencia de L_t → L_{t+1} entre actores presentes en ambos periodos.

    obs  = P(i ∈ L_{t+1} | i ∈ L_t)
    base = Σ_s w_s · P(i ∈ L_{t+1} | i ∉ L_t, estrato s), con w_s = fracción de
           los miembros de L_t en el estrato s de `by` (g o deg) en t
           (estandarización directa). Los miembros de estratos sin comparadores
           se excluyen de obs y base (n_dropped).
    eligible_only: los comparadores son solo los no miembros con g > tau_t
           (es decir, actores asignados a un bloque con volumen suficiente).
    """
    m = prev.merge(nxt[["actor", "in_line"]], on="actor", suffixes=("", "_next"))
    if eligible_only:
        m = m[m.g > m.tau]            # elegibles por volumen en t (L_t o asignados)
    m = m.assign(s=_stratum(m[by].to_numpy(), bins))
    mem, oth = m[m.in_line], m[~m.in_line]
    rate = oth.groupby("s").in_line_next.mean()
    keep = mem[mem.s.isin(rate.index)]
    out = {"n_common": len(m), "n_line_t": len(mem), "n_dropped": len(mem) - len(keep),
           "n_comparators": len(oth),
           "obs": float(keep.in_line_next.mean()) if len(keep) else np.nan,
           "base_strat": float(keep.s.map(rate).mean()) if len(keep) else np.nan,
           "base_crude": float(oth.in_line_next.mean()) if len(oth) else np.nan}
    return out


def sign_test_greater(obs, base) -> dict:
    """Prueba de signos unilateral H1: obs > base. Empates (y NaN) se descartan."""
    d = np.asarray(obs, dtype=float) - np.asarray(base, dtype=float)
    d = d[~np.isnan(d) & (np.abs(d) > 1e-12)]
    k, n = int((d > 0).sum()), len(d)
    p = binomtest(k, n, 0.5, alternative="greater").pvalue if n else np.nan
    return {"n_pos": k, "n": n, "p": float(p)}


def negative_ties_by_bloc(A, nodes, x, i: int, labels: dict) -> dict:
    """
    Aristas negativas de i hacia nodos asignados (x_j != 0), separadas según el
    bloque de coalición (labels: actor -> izq/der/ctr) de i y del vecino:
    propio (misma etiqueta), otro (izq <-> der), ctr (alguno es ctr y no
    coinciden) y sin_etiqueta (vecino sin etiqueta).
    """
    C = A.tocoo()
    row = C.row == i
    nb, sg = C.col[row], C.data[row]
    keep = (np.asarray(x)[nb] != 0) & (sg < 0)
    own = labels.get(str(nodes[i]))
    out = {"neg_assigned": int(keep.sum()), "neg_own": 0, "neg_other": 0,
           "neg_ctr": 0, "neg_unlabeled": 0,
           "neg_to_izq": 0, "neg_to_der": 0, "neg_to_ctr": 0}
    for j in nb[keep]:
        lj = labels.get(str(nodes[j]))
        if lj in ("izq", "der", "ctr"):
            out[f"neg_to_{lj}"] += 1
        if lj is None or own is None:
            out["neg_unlabeled"] += 1
        elif lj == own:
            out["neg_own"] += 1
        elif {lj, own} == {"izq", "der"}:
            out["neg_other"] += 1
        else:
            out["neg_ctr"] += 1
    return out
