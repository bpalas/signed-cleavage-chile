"""Concordancia entre el lado de la proyección espectral (sgn u_1) y el bloque de PCD."""
import contextlib, io
import numpy as np, pandas as pd
from signed_cleavage.data.mart import load_interactions
from signed_cleavage.detectors.pcd import pcd_blocks
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.temporal import _principal_eigvec
from signed_cleavage.paths import RESULTS_DIR as RESULTS

df = load_interactions()
with contextlib.redirect_stdout(io.StringIO()):
    snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
rows = []
for period, G in snaps.items():
    A, nodes = sparse_adjacency_matrix(G); A = A.tocsr()
    x = pcd_blocks(A, nodes, alpha=1.0, beta=0.01, n_restarts=10, max_iter=50, seed=42); u = _principal_eigvec(A)
    nn = x != 0
    agree = np.mean(np.sign(u[nn]) == x[nn]); agree = max(agree, 1 - agree)
    top = nn & (np.abs(u) >= np.median(np.abs(u[nn])))
    at = np.mean(np.sign(u[top]) == x[top]); at = max(at, 1 - at)
    rows.append(dict(period=period, n_blocks=int(nn.sum()), agree_all=agree, agree_top_half=at))
r = pd.DataFrame(rows); r.to_csv(RESULTS / "check_projection_blocks.csv", index=False)
print(r.round(3).to_string(index=False))
print(f"media: todos {r.agree_all.mean():.3f} (min {r.agree_all.min():.3f}); mitad más implicada {r.agree_top_half.mean():.3f}")
