"""
scripts/make_sample.py
======================
Build the small sample used by the end-to-end test: the pairs of the published
aggregated network with at least MIN_INTERACTIONS interactions in a semester,
2019-H1 to 2021-H2. Not statistically representative.

Usage:
    python scripts/make_sample.py
"""

from __future__ import annotations

from signed_cleavage.data.mart import read_mart
from signed_cleavage.paths import SAMPLE_EDGES

SEMESTERS = ("2019-H1", "2021-H2")
MIN_INTERACTIONS = 3   # k_min of the semi-annual networks


def main() -> None:
    m = read_mart()
    m = m[m["semester"].between(*SEMESTERS)]
    n = (m["n_pos"] + m["n_neg"]).groupby([m["actor_1"], m["actor_2"], m["semester"]]).transform("sum")
    m = m[n >= MIN_INTERACTIONS]
    SAMPLE_EDGES.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(SAMPLE_EDGES, index=False, lineterminator="\n")
    print(f"{SAMPLE_EDGES}: {len(m):,} rows, {int((m.n_pos + m.n_neg).sum()):,} interactions")


if __name__ == "__main__":
    main()
