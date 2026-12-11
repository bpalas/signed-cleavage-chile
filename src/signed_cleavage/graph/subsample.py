"""
signed_cleavage.graph.subsample
=====================
Submuestreo de aristas a tamaño fijo, con o sin tope de nodos.

``subsample_edges`` toma M aristas al azar sin reemplazo (versión original de
``analysis_pol_fixed_size.py``): fija m pero no n, así que el número de nodos
activos de la submuestra crece con el n del semestre y la densidad 2M/n_activos
baja en los semestres grandes.

``subsample_edges_node_cap`` fija ambos: recorre las aristas en orden aleatorio
y acepta una arista si sus extremos ya están en el conjunto de nodos o si
agregarlos no supera N; se detiene al llegar a M aristas. Si el conjunto de N
nodos no tiene M aristas internas, la réplica se descarta (devuelve None).
Resultado: M aristas sobre a lo más N nodos activos (exactamente N casi
siempre), con la misma regla de inclusión en todos los semestres.
"""

from __future__ import annotations

import numpy as np


def subsample_edges(n_edges: int, M: int, rng: np.random.Generator) -> np.ndarray:
    """Índices de M aristas al azar, sin reemplazo."""
    return rng.choice(n_edges, M, replace=False)


def subsample_edges_node_cap(rows: np.ndarray, cols: np.ndarray, M: int, N: int,
                             rng: np.random.Generator) -> np.ndarray | None:
    """Índices de M aristas cuyos extremos caen en a lo más N nodos.

    ``rows``/``cols`` son los extremos de cada arista (una vez por arista).
    Devuelve None si no se alcanzan M aristas con el tope de N nodos.
    """
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    order = rng.permutation(len(rows))
    in_set: set = set()
    picked: list[int] = []
    for e in order:
        a, b = rows[e], cols[e]
        new = (a not in in_set) + (b not in in_set and b != a)
        if new and len(in_set) + new > N:
            continue
        in_set.add(a)
        in_set.add(b)
        picked.append(int(e))
        if len(picked) == M:
            return np.asarray(picked)
    return None


def n_active_nodes(rows: np.ndarray, cols: np.ndarray) -> int:
    """Número de nodos que tocan al menos una arista."""
    return int(len(np.union1d(rows, cols)))
