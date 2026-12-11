"""signed_rewire keeps k+ and k- per node and returns a simple signed graph."""

import numpy as np
from scipy.sparse import csr_matrix

from signed_cleavage.metrics.nulls import signed_rewire


def _graph(n, p, rng):
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                A[i, j] = A[j, i] = rng.choice([-1.0, 1.0])
    return A


def test_signed_degrees_preserved_and_graph_simple():
    rng = np.random.default_rng(0)
    A = _graph(60, 0.1, rng)
    R = signed_rewire(csr_matrix(A), np.random.default_rng(1)).toarray()
    assert np.allclose(R, R.T)
    assert np.all(np.diag(R) == 0)
    assert set(np.unique(R)) <= {-1.0, 0.0, 1.0}
    assert np.array_equal((R > 0).sum(1), (A > 0).sum(1))
    assert np.array_equal((R < 0).sum(1), (A < 0).sum(1))
    assert not np.array_equal(R, A)   # it actually rewires
