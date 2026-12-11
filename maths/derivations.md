# Mathematical derivations — canonical source

> **Purpose.** *Single source of truth* for the core derivations of the
> thesis. Each definition and each identity lives here **only once**,
> derived and checked against the code. The LaTeX chapters (Ch. 2 and 5) and the
> implementation (`src/`) must be consistent with this file.
>
> Created to close the inconsistencies found in the mathematical review
> (factor 2, eigenvector, double Align_T). Last updated: 29 Nov 2026 (re-review N5).

---

## Global convention (read first)

All sums over edges are over **unordered pairs** $(i,j)\in E$ with
$i<j$ — that is, **single counting**: each edge counts once. This is the
convention used by the implementation (`structural.py`, `pcd.py`, with
`if i >= j: continue`).

The quadratic form $\mathbf{x}^\top A\mathbf{x}=\sum_{i,j}A_{ij}x_ix_j$ runs over
ordered pairs ⇒ **it counts each edge twice**. Hence the recurring factor $\tfrac12$
below. Confusing the two conventions is the origin of the factor-2 bug
(M3).

Notation:
- $A\in\{-1,0,+1\}^{n\times n}$ symmetric — signed adjacency matrix.
- $\mathbf{x}\in\{-1,0,+1\}^n$ — block assignment ($+1=S_1$, $-1=S_2$, $0$=neutral).
- $(S_1,S_2)$ — the blocks (never $A,B$, reserved for the matrix).
- $V_S=\{i:x_i\neq0\}$ (assigned nodes) and $E_S=\{(i,j)\in E: i,j\in V_S\}$ (edges between assigned nodes).
  Every summand $A_{ij}x_ix_j$ with a neutral endpoint is 0, so **all identities are written over $E_S$**. Without neutral nodes, $E_S=E$.
- $S$ = number of **satisfied** edges in $E_S$; $\Phi$ = number of **frustrated** edges in $E_S$; $|E_S|=S+\Phi$.
  An edge $(i,j)$ is satisfied if $A_{ij}x_ix_j=+1$ (positive intra or negative inter).

---

## D1 — Polarity and the factor ½  *(resolves M3)*

**Definition (canonical).** The total polarity of the bipartition $\mathbf{x}$ is the
per-edge sum
$$\mathrm{Pol}(G,\mathbf{x}) \;=\; \sum_{(i,j)\in E_S} A_{ij}x_ix_j \;=\; S-\Phi.$$

**Relation to the quadratic form and the nodal decomposition:**
$$\mathbf{x}^\top A\mathbf{x} \;=\; \sum_{i,j}A_{ij}x_ix_j \;=\; 2\sum_{(i,j)\in E_S}A_{ij}x_ix_j \;=\; 2\,\mathrm{Pol}(G,\mathbf{x}) \;=\; \sum_v \mathrm{pol}(v).$$

That is, $\mathrm{Pol}=\tfrac12\mathbf{x}^\top A\mathbf{x}=\tfrac12\sum_v\mathrm{pol}(v)$.

> **Verification (code).** `pcd.py::_compute_objective` and
> `structural.py::compute_aronsson_metrics` compute the counts $N^\pm$ over
> `i<j` (single counting) ⇒ they work with $\mathrm{Pol}$, not with $\mathbf{x}^\top A\mathbf{x}$.

---

## D2 — Nodal decomposition $\mathrm{pol}(v)=\mathrm{coh}(v)-\mathrm{fru}(v)$

**Statement.** For a node $v$ with assignment $x_v\neq 0$,
$$\mathrm{pol}(v) \;=\; x_v(A\mathbf{x})_v \;=\; \underbrace{d^+_{\mathrm{intra}}(v)+d^-_{\mathrm{inter}}(v)}_{\mathrm{coh}(v)} \;-\; \underbrace{\bigl(d^-_{\mathrm{intra}}(v)+d^+_{\mathrm{inter}}(v)\bigr)}_{\mathrm{fru}(v)}.$$

**Derivation.** $x_v(A\mathbf{x})_v=\sum_j A_{vj}\,x_vx_j$. For each neighbor $j$ with
$x_j\neq0$, the summand $A_{vj}x_vx_j$ equals:

| | $x_vx_j=+1$ (same block) | $x_vx_j=-1$ (opposite block) |
|---|---|---|
| $A_{vj}=+1$ | $+1$  (→ $d^+_{\mathrm{intra}}$) | $-1$  (→ $d^+_{\mathrm{inter}}$) |
| $A_{vj}=-1$ | $-1$  (→ $d^-_{\mathrm{intra}}$) | $+1$  (→ $d^-_{\mathrm{inter}}$) |

Grouping the $+1$ terms into $\mathrm{coh}(v)$ and the $-1$ terms into $-\mathrm{fru}(v)$ gives the statement. ∎

> **Verification (code).** `polarizing_core.py::compute_polarizing_core`:
> `p_obs = x * (A @ x)` — exactly $x_v(A\mathbf{x})_v$.

---

## D3 — Polarity ↔ frustration equivalence  *(resolves M3)*

**Statement.** With $\mathrm{Pol}=\tfrac12\mathbf{x}^\top A\mathbf{x}$ (D1),
$$F(G,\mathbf{x}) \;=\; \Phi \;=\; \frac{|E_S|-\mathrm{Pol}(G,\mathbf{x})}{2} \;=\; \tfrac12\sum_v\mathrm{fru}(v).$$

**Derivation.** From $\mathrm{Pol}=S-\Phi$ and $|E_S|=S+\Phi$:
$$|E_S|-\mathrm{Pol}=(S+\Phi)-(S-\Phi)=2\Phi \;\Longrightarrow\; \frac{|E_S|-\mathrm{Pol}}{2}=\Phi=F.$$
**Caution:** the equivalence max Pol ⇔ min F holds for fixed $V_S$. If PCD also chooses the neutral nodes, $|E_S|$ depends on $\mathbf{x}$.
Moreover, each frustrated edge is counted in $\mathrm{fru}(v)$ at **both** of its
endpoints ⇒ $\sum_v\mathrm{fru}(v)=2\Phi$, hence $F=\tfrac12\sum_v\mathrm{fru}(v)$. ∎

> **Consistency check.** With the **wrong** convention $\mathrm{Pol}=\mathbf{x}^\top A\mathbf{x}=2(S-\Phi)$ one would have obtained $\frac{|E|-\mathbf{x}^\top A\mathbf{x}}{2}=\frac{3\Phi-S}{2}\neq\Phi$ — the M3 bug.
> **Verification (code).** `structural.py::compute_structural_metrics`:
> `frustration = (n_in + n_ep) / total` $=\Phi/|E|$ (fraction), over `i<j`. ✓

---

## D4 — Alignment purity $p_{\mathrm{norm}}$ and the plane taxonomy

**Definition.** $\displaystyle p_{\mathrm{norm}}(i)=\frac{p(i)}{g(i)}\in[-1,1]$, with
$g(i)=\mathrm{coh}(i)+\mathrm{fru}(i)=|\{j: A_{ij}\neq0,\ x_j\neq0\}|$ the number of edges from $i$
to **assigned** nodes (in $V_S$).

**Bound.** $p(i)=\mathrm{coh}(i)-\mathrm{fru}(i)$ with $\mathrm{coh},\mathrm{fru}\ge0$, so
$|p(i)|\le g(i)$. Edges to neutral nodes neither add to nor subtract from $p(i)$, and they do not
enter the denominator either: $p_{\mathrm{norm}}$ is the **net** fraction of the relations
that the axis can judge which confirm it. ∎

**Plane taxonomy.** Among nodes with $x_i\neq0$, $g(i)\ge1$ and $\deg(i)\ge5$, thresholds at the
median of $\deg$ (total degree, horizontal axis) and of $p_{\mathrm{norm}}$: organizing core
(high, high), contested object (high, low), loyal periphery (low, high), marginal (low, low).

> **History.** Until Dec 2026 the code and Ch. 5 divided by the total degree
> $\deg(i)$, while App. B stated $g(i)$. It was unified on $g(i)$. Sensitivity
> to that choice: 90% of roles unchanged, with changes concentrated in the top 2% by degree.
> **Verification (code + test).** `signed_cleavage.core.plane.plane_roles`;
> `tests/test_sponge_plane.py::test_plane_roles_pnorm_uses_edges_to_assigned_nodes`.

---

## D5 — Cleavage axis = dominant eigenvector of $A$  *(resolves M2)*

**Statement.** The continuous relaxation of $\max_{\mathbf{x}\in\{-1,+1\}^n}\mathbf{x}^\top A\mathbf{x}$
over the sphere $\|\mathbf{x}\|^2=n$ has as its optimum the **eigenvector of the largest
algebraic eigenvalue of $A$** (Rayleigh quotient). That eigenvector
$\mathbf{u}$ encodes the cleavage axis (EigenSign, Bonchi 2019).

**Why $A$ and not the Laplacian $L^\pm=D-A$.** $L^\pm$ is PSD with
$\mathbf{x}^\top L^\pm\mathbf{x}=\sum_{i<j}|A_{ij}|(x_i-\operatorname{sgn}(A_{ij})x_j)^2\ge0$.
The cleavage axis **minimizes** this form ⇒ it lies at the **smallest** eigenvalue of
$L^\pm$, not the largest.

> **Verification (code).** `temporal.py::_principal_eigvec` uses
> `eigsh(A, which='LA')` (largest algebraic eigenvalue) ✓; the pending item M2b
> (`'LM'` vs `'LA'`) is resolved.

---

## D6 — Canonical Align_T (fraction of edges) and its controls

**Definition.** For the subgraph $G_\tau$ of macro-topic $\tau$ and a bipartition
$\mathbf{x}$:
$$\mathrm{Align}_T(\tau)=\frac{N^+_{\mathrm{intra}}(G_\tau)+N^-_{\mathrm{inter}}(G_\tau)}{|E(G_\tau)|}\in[0,1],$$
counting only edges with both endpoints non-neutral.

**Expectation under sign permutation** (topology and partition fixed). With
$\pi$ the fraction of intra-block edges and $f^+$ the fraction of positive edges,
$$\mathbb{E}[\mathrm{Align}_T(\tau)]=\pi f^+ + (1-\pi)(1-f^+),$$
which equals $\tfrac12$ only if $\pi=\tfrac12$ or $f^+=\tfrac12$ (observed null-model
means: 0.50–0.66).

**Circularity and controls** (peer review C2, re-review N2). If $\mathbf{x}$ is
estimated with the edges of $\tau$, $\mathrm{Align}_T(\tau)$ is inflated. Controls:
1. *Leave-topic-out*: $\mathbf{x}_{-\tau}$ = PCD without the interactions of $\tau$.
2. *Leave-topic-out by pair*: $\mathbf{x}_{-\tau}$ = PCD without any interaction of
   the pairs present in $G_\tau$.
3. *Label null model*: shuffling the topic across interactions (same $\mathbf{x}$)
   gives the expected $\mathrm{Align}_T$ of an arbitrary topic of the same size
   (graded test).

> **Figures (canonical mapping, 15 topics).** With global $\mathbf{x}$: mean 0.740;
> LTO: 0.725 vs. 0.54 by chance; LTO by pair: 0.711 vs. 0.533; label null model
> ≈0.76. 15/15 topics above chance in both LTO variants.
> **Verification (code + test).** `alignment.py::topic_pair_table`,
> `align_T_from_pairs`, `align_T_label_shuffle_null`, `align_T_sign_null`;
> `tests/test_align_t_controls.py`. Scripts: `analysis_align_t_controls.py`,
> `analysis_align_t_dyad_lto.py`.
> The AMI version between thematic partitions was removed from Ch. 2 (it was not
> computed); the 0.682 over 16 topics (`stage3_H02b_align_t_v2.csv`) is historical.

---

## D7 — Effective dimensionality $D_{\mathrm{eff}}$ (reference only)

$$D_{\mathrm{eff}}=\exp\!\Bigl(-\sum_k w_k\log w_k\Bigr),\qquad w_k=|\lambda_k|/\textstyle\sum_j|\lambda_j|.$$
In these sparse networks it correlates $r=0.92$ with the number of nodes: it measures
size, not dimension. It is reported only as a reference; the operational measure is D8.

---

## D8 — Spectral unidimensionality $\kappa$

$$\kappa(A)=1-\frac{\lambda_2^+(A)}{\lambda_1(A)}\in[0,1],\qquad \lambda_2^+=\max(\lambda_2,0),$$
with $\lambda_1\ge\lambda_2$ the two largest algebraic eigenvalues.
$\kappa\to1$: a single axis; $\kappa\to0$: a comparable second dimension.
Robust to size ($r=-0.20$ with $n$); $\bar\kappa=0.37$.

> **Verification (code + test).** `temporal.py::compute_kappa`; `tests/test_kappa.py`.

---

## D9 — Per-edge polarization $\mathrm{POL}_e$

$$\mathrm{POL}_e=\frac{\mathbf{x}^\top A\mathbf{x}}{2\,m_S}=\frac{S_S-\Phi_S}{m_S}=1-2\,\frac{\Phi_S}{m_S}\in[-1,1],$$
with $m_S=S_S+\Phi_S$ the edges with both endpoints non-neutral (D1:
$\mathbf{x}^\top A\mathbf{x}=2(S_S-\Phi_S)$). Unlike
$\mathrm{POL}=\mathbf{x}^\top A\mathbf{x}/|S|$ (net mean degree, $r=0.96$ with the
number of edges), it is invariant to replicating the network.

> **Verification (code + test).** `structural.py::polarization_per_edge`;
> `tests/test_pol_per_edge.py`.

---

## D10 — Axis stability and block agreement

$$r_t=\bigl|\mathrm{corr}(\mathbf{u}_t,\mathbf{u}_{t+1})\bigr|$$
over common actors (D5). $r_t$ mixes axis and centrality: the eigenvector of
$|A|$ gives an almost identical stability (0.73 vs. 0.72). Controls:
- *Sign null model*: permute the signs in each snapshot (preserves topology and
  centrality); $\bar r_{\mathrm{null}}=0.46$.
- *Block agreement*: among common actors with $|u_{t,i}u_{t+1,i}|$ above the
  median, the fraction with $\operatorname{sgn}u_{t,i}=\operatorname{sgn}u_{t+1,i}$,
  taking $\max(f,1-f)$ because of the sign ambiguity of $\mathbf{u}$.
  Observed 0.83 vs. 0.56 under the null model (24/24 transitions).

> **Verification (code + test).** `temporal.py::permute_signs`,
> `side_agreement`, `eigvec_abs_corr`; `tests/test_rereview_controls.py`.
> Script: `analysis_stability_null.py`.

---

## D11 — "Single axis plus noise" null model for κ

Given $A$, let $\mathbf{x}=\operatorname{sgn}\mathbf{v}_1(A)$ and $\phi$ the fraction of
edges that contradict $\mathbf{x}$. The null model preserves the topology, sets
$A'_{ij}=x_ix_j$ (rank one) and flips each edge with probability $\phi$. It thus
has the same axis and the same noise level as the data, but no structured second
dimension. Result: $\bar\kappa_{\mathrm{null}}=0.35$ versus
$\bar\kappa=0.37$; only 2017-H1 ($p=0.014$) and 2018-H1 ($p=0.03$) are
significantly multidimensional.

> **Verification (code + test).** `temporal.py::rank_one_noise_null`;
> `tests/test_rereview_controls.py`; script `analysis_kappa_rank1_null.py`.

---

## D12 — Anchoring in political blocks (Cl4)

For recurring actors with a stable political block $b_i\in\{0,1\}$
(left/right) and PCD block $c_i\in\{0,1\}$ in the period:
$$\mathrm{acc}=\max\Bigl(\tfrac1n\textstyle\sum_i\mathbb 1[b_i=c_i],\;1-\tfrac1n\sum_i\mathbb 1[b_i=c_i]\Bigr),$$
because PCD block labels are arbitrary. Null model: permute $b$ among
those actors (1000). Result: 0.82 vs 0.56; 20/24 semesters; organizers
0.92, objects 0.74.

> **Verification (code).** `scripts/build_actor_coalitions.py` (labels, to be
> validated), `scripts/analysis_cl4_anchoring.py`.

---

## D13 — Minimum-frustration bipartition (FAULTANA family)

Local search: flipping $x_i$ changes $\mathbf{x}^\top A\mathbf{x}$ by $-4\,p(i)$, with
$p(i)=x_i(A\mathbf{x})_i$ (D2). Flipping the node with the most negative $p(i)$ while
some $p(i)<0$ exists strictly increases $\mathbf{x}^\top A\mathbf{x}$ and ends at a
local optimum with $p(i)\ge0\;\forall i$ (no node improves by switching block).
By D3, maximizing $\mathbf{x}^\top A\mathbf{x}$ with $\mathbf{x}\in\{-1,+1\}^n$ minimizes
frustration.

> **Verification (code + test).** `detectors/minfrust.py`;
> `tests/test_rereview_controls.py::test_minfrust_recovers_planted_and_is_local_optimum`.

## D14 — PCD local search (exact gain)

Objective (single counting, only edges between assigned nodes, D1):
$$f(\mathbf{x})=(N^+_{\text{intra}}-N^-_{\text{intra}})+\alpha(N^-_{\text{inter}}-N^+_{\text{inter}})-\beta\sum_{m=1}^{k}|S_m|^2,\qquad x_i\in\{0,1,\dots,k\}.$$

Let $M=AX$ with $X_{jm}=\mathbf{1}\{x_j=m\}$ (**not** $2AX$), $\eta_i=\sum_m M_{im}$ and
$s_c$ the size of $S_c$ not counting $i$. Since $A_{ii}=0$, $M_{i\cdot}$ does not depend on
$x_i$, and the gain of moving $i$ from neutral to $S_c$ is
$$G_c=f(x_i{=}c)-f(x_i{=}0)=(1+\alpha)M_{ic}-\alpha\,\eta_i-\beta(2s_c+1),\qquad G_0=0.$$

Algorithm: uniform initialization over $\{0,\dots,k\}$; sweeps in random order
in which each node moves to $\arg\max_c G_c$ only if it strictly improves; after each
move, $M$ (only at the neighbors of $i$, $O(\deg i)$) and the block sizes are updated.
It stops when a sweep moves no node or after `max_iter`.
It is repeated with `n_restarts` seeds and the restart with the largest $f$ is kept: the
search and the selection optimize **the same** $f$.

**Corollary (reading β, α = 1).** With α = 1, $G_c=M_{ic}-M_{i,\bar c}=p(i)$ evaluated
with $x_i$ in $S_c$ (D2), so at a local optimum every assigned node satisfies
$$p(i)\ \ge\ \beta\,(2s_c+1),$$
and a node stays neutral if no assignment clears that threshold. Since $p(i)$ is an integer
(±1 edges), β sets the minimum number of net relations confirming the axis needed to enter a
block, and the threshold grows with the block: with the observed blocks (38–100 nodes),
β = 0.01 requires $p(i)\ge2$ in blocks of more than 50 nodes (34 of 50) and $p(i)\ge1$ in the
rest; β = 0.005 always admits $p(i)=1$; β = 0.05 (blocks ~30) requires $p(i)\ge3$. Test: `tests/test_pcd.py::test_assigned_nodes_clear_beta_threshold`.

**Observed convergence.** With β = 0.01 the 250 restarts (25 semesters × 10) converge
in ≤ 17 sweeps (mean 6.7); none reaches `max_iter` = 50.

**History (factor-2 bug).** Until Nov 2026 the search used $M=2AX$ without
doubling the penalty, that is, it maximized $2\,\mathrm{pol}-\beta\sum|S_m|^2$,
while the restarts were ranked by $\mathrm{pol}-\beta\sum|S_m|^2$. Fixed
in `main` (23f4808) and ported to this branch on 5 Dec 2026. **Results that
depend on PCD must be re-run.**

> **Verification (code + test).** `detectors/pcd.py::_local_gains`,
> `_local_search_sparse`; `tests/test_pcd.py` (gain = exact difference in
> $f$, output = local optimum of the reported $f$, recovery of a planted
> bipartition).

---

## D15 — Dividing line: informative neutrality

With $k=2$ and $\alpha=1$, the D14 gain for a neutral node $i$ is
$$G_A=(M_{iA}-M_{iB})-\beta(2s_A+1),\qquad G_B=(M_{iB}-M_{iA})-\beta(2s_B+1),$$
with $M_{iA}=\sum_{j\in S_A}A_{ij}$. Let $\nu_i=M_{iA}-M_{iB}$ be the **net alignment**
of $i$ with the axis (positive edges toward one block and negative edges toward the other
add up on the same side) and $g_i$ its number of edges to non-neutral nodes.

**Neutrality condition.** At a local optimum of the search, $x_i=0$ implies
$G_A\le 0$ and $G_B\le 0$, that is
$$|\nu_i|\le\tau_i,\qquad \tau_i=\beta\,(2\,s_{c(i)}+1),$$
with $c(i)$ the block toward which $\nu_i$ points. Since $|S_m|\le\max_m|S_m|$,
the uniform bound for the period $\tau_t=\beta(2\max_m|S_m|+1)$ suffices.

**Non-informative neutrality.** A perfectly aligned node has $|\nu_i|=g_i$,
so it stays neutral if $g_i\le\tau_t$. For those nodes neutrality is produced by
the size regularization, not by their position: an actor with one or two relations,
all consistent with the axis, stays outside the blocks. With $\beta=0.01$ and
blocks of 40–100 actors, $\tau_t\approx 0.9$–$2.0$ (normalized data, 9 Dec).

**Definition (dividing line).** In period $t$,
$$L_t=\{\,i:\ x_i=0,\ g_i>\tau_t\,\}.$$
These are the neutral nodes that **could** have entered a block given their volume of
relations and did not, because their relations do not align with the axis.

**What holds by construction and what is empirical.**
- By construction: $|\nu_i|/g_i\le\tau_t/g_i<1$ for $i\in L_t$ (they are not
  perfectly aligned). The bound is weak: with $g_i=3$ and $\tau_t=2.4$ it allows
  $|\nu_i|/g_i$ up to $0.8$.
- Empirical: that $|\nu_i|/g_i$ lies well below the bound, that $i$ has edges
  toward **both** blocks, the sign of those edges (bridge: positive toward both;
  common target: negative toward both) and its relation to the political center.

> **Verification (code).** `scripts/analysis_dividing_line.py` computes $\tau_t$,
> $g_i$ and $\nu_i$ per period and checks that no neutral node violates $|\nu_i|\le\tau_t$.

---

## Derivation ↔ code ↔ thesis map

| Deriv. | Concept | Code (`src/signed_cleavage/`) | Thesis | Status |
|---|---|---|---|---|
| D1 | Polarity, factor ½ | `detectors/pcd.py`, `metrics/structural.py` (i<j) | Ch. 2 eq. pol-global | ✅ |
| D2 | Nodal $\mathrm{pol}(v)$ | `core/polarizing_core.py` (`x*(A@x)`) | Ch. 2 eq. pol-nodo | ✅ |
| D3 | Pol ↔ frustration | `metrics/structural.py` | Ch. 2 eq. frustracion | ✅ |
| D4 | $p_{\mathrm{norm}}$ and plane | `core/plane.py` | App. E, eq. pnorm and role taxonomy | ✅ (note corrected) |
| D5 | Eigenvector of $A$ | `metrics/temporal.py::_principal_eigvec` | Ch. 2 §lente, Ch. 3 §met-temporal | ✅ |
| D6 | Align_T and controls | `metrics/alignment.py` + tests | Ch. 3 eq. alignt, Ch. 4 §res-alignt | ✅ |
| D7 | $D_{\mathrm{eff}}$ (reference) | `metrics/temporal.py::compute_d_eff` | App. D (reference only; replaced by κ) | ✅ |
| D8 | $\kappa$ | `metrics/temporal.py::compute_kappa` | Ch. 2 eq. kappa, App. D | ✅ |
| D9 | $\mathrm{POL}_e$ | `metrics/structural.py::polarization_per_edge` | Ch. 3 eq. pole | ✅ |
| D10 | $r_t$, block agreement | `metrics/temporal.py` | Ch. 3 eq. estab, Ch. 4 §res-estabilidad | ✅ |
| D11 | κ null model (one axis + noise) | `metrics/temporal.py::rank_one_noise_null` | Ch. 3 §met-temporal, App. D §res-kappa | ✅ |
| D12 | Cl4 anchoring | `scripts/analysis_cl4_anchoring.py` | Ch. 3 §met-cl4, Ch. 4 §res-anclaje | ✅ (labels revised 9 Dec) |
| D13 | Minimum frustration | `detectors/minfrust.py` | App. E §res-robustez | ✅ |
| D14 | PCD local search | `detectors/pcd.py::_local_gains` | Ch. 2 eq. pcd, eq. pcd-gain, Alg. pcd | ✅ code · ✅ results re-run (9 Dec) |
| D15 | Dividing line (informative neutrality) | `scripts/analysis_dividing_line.py` | Ch. 2 §modelo-pcd (def:linea), App. B §app:pcd, Ch. 4 §res-linea | ✅ |

**Minor pending item:** check the duplicate DOI `sarmiento2025`/`gullo2026densest`.
