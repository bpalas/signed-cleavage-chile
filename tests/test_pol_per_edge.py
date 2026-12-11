"""
tests/test_pol_per_edge.py
==========================
POL_e = xᵀAx/(2 m_S): fracción neta de aristas entre nodos no neutrales que
respetan la bipartición (peer review 2026-11-22, M9).
"""

import numpy as np

from signed_cleavage.metrics.structural import polarization_per_edge


def test_known_value_and_neutral_exclusion():
    A = np.zeros((5, 5))
    def e(i, j, s): A[i, j] = A[j, i] = s
    e(0, 1, 1)    # intra +  -> respeta
    e(2, 3, 1)    # intra +  -> respeta
    e(0, 2, -1)   # inter -  -> respeta
    e(0, 3, 1)    # inter +  -> viola
    e(0, 4, -1)   # nodo 4 neutral -> excluida
    x = np.array([1, 1, -1, -1, 0])
    assert polarization_per_edge(A, x) == (3 - 1) / 4


def test_invariant_to_replicating_the_graph():
    # Duplicar la red (dos copias disjuntas) duplica xᵀAx/|S|·|S| pero no POL_e
    A = np.array([[0, 1, -1], [1, 0, -1], [-1, -1, 0]], float)
    x = np.array([1, 1, -1])
    A2 = np.block([[A, np.zeros((3, 3))], [np.zeros((3, 3)), A]])
    x2 = np.r_[x, x]
    assert polarization_per_edge(A, x) == polarization_per_edge(A2, x2) == 1.0
