"""
tests/test_kappa.py
===================
Verifica kappa = 1 - lambda_2^+ / lambda_1 (unidimensionalidad espectral):
alto cuando el conflicto colapsa en un eje, bajo cuando hay dos ejes
comparables. Ata la definicion (maths/fundamentos-conceptuales.md, Def 3.2)
al codigo.
"""


import numpy as np
import pytest
from scipy.linalg import block_diag


from signed_cleavage.metrics.temporal import compute_kappa

# Biparticion balanceada {0,1} vs {2,3}: un solo eje de conflicto
_A1 = np.array([
    [0, 1, -1, -1],
    [1, 0, -1, -1],
    [-1, -1, 0, 1],
    [-1, -1, 1, 0],
], dtype=float)


def test_kappa_un_eje_es_alto():
    # un solo eje dominante -> lambda_2 << lambda_1 -> kappa alto
    assert compute_kappa(_A1) > 0.5


def test_kappa_dos_ejes_independientes_es_bajo():
    # dos conflictos disjuntos identicos -> lambda_1 = lambda_2 -> kappa ~ 0
    A2 = block_diag(_A1, _A1)
    assert compute_kappa(A2) < 0.1


def test_kappa_en_rango_unitario():
    k = compute_kappa(_A1)
    assert 0.0 <= k <= 1.0


def test_kappa_sin_segundo_eje_positivo_es_uno():
    # matriz con un unico eigenvalor positivo (lambda_2 <= 0) -> kappa = 1
    A = np.array([[0, 1], [1, 0]], dtype=float)  # lambda = +1, -1
    assert compute_kappa(A) == pytest.approx(1.0)


def test_kappa_matriz_trivial():
    assert compute_kappa(np.zeros((1, 1))) == 1.0
