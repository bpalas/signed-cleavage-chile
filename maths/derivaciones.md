# Derivaciones matemáticas — fuente canónica

> **Propósito.** Documento *single source of truth* de las derivaciones núcleo
> de la tesis. Cada definición y cada igualdad vive aquí **una sola vez**,
> derivada y verificada contra el código. Los capítulos LaTeX (Cap. 2 y 5) y la
> implementación (`src/`) deben ser consistentes con este archivo.
>
> Creado para cerrar las inconsistencias detectadas en la revisión matemática
> (factor 2, eigenvector, doble Align_T). Última actualización: 29 nov 2026 (re-review N5).

---

## Convención global (leer primero)

Todas las sumas sobre aristas son sobre **pares no ordenados** $(i,j)\in E$ con
$i<j$ — es decir, **conteo simple**: cada arista cuenta una vez. Esta es la
convención que usa la implementación (`structural.py`, `pcd.py`, con
`if i >= j: continue`).

La forma cuadrática $\mathbf{x}^\top A\mathbf{x}=\sum_{i,j}A_{ij}x_ix_j$ recorre
pares ordenados ⇒ **cuenta cada arista dos veces**. De ahí el factor $\tfrac12$
recurrente abajo. Confundir las dos convenciones es el origen del bug de factor 2
(M3).

Notación:
- $A\in\{-1,0,+1\}^{n\times n}$ simétrica — matriz de adyacencia signada.
- $\mathbf{x}\in\{-1,0,+1\}^n$ — asignación de bloque ($+1=S_1$, $-1=S_2$, $0$=neutral).
- $(S_1,S_2)$ — los bloques (nunca $A,B$, reservado para la matriz).
- $V_S=\{i:x_i\neq0\}$ (nodos asignados) y $E_S=\{(i,j)\in E: i,j\in V_S\}$ (aristas entre asignados).
  Todo sumando $A_{ij}x_ix_j$ con un extremo neutral es 0, así que **todas las identidades se escriben sobre $E_S$**. Sin neutrales, $E_S=E$.
- $S$ = nº de aristas de $E_S$ **satisfechas**; $\Phi$ = nº de aristas de $E_S$ **frustradas**; $|E_S|=S+\Phi$.
  Una arista $(i,j)$ está satisfecha si $A_{ij}x_ix_j=+1$ (positiva intra o negativa inter).

---

## D1 — Polaridad y el factor ½  *(resuelve M3)*

**Definición (canónica).** La polaridad total de la bipartición $\mathbf{x}$ es la
suma por arista
$$\mathrm{Pol}(G,\mathbf{x}) \;=\; \sum_{(i,j)\in E_S} A_{ij}x_ix_j \;=\; S-\Phi.$$

**Relación con la forma cuadrática y la descomposición nodal:**
$$\mathbf{x}^\top A\mathbf{x} \;=\; \sum_{i,j}A_{ij}x_ix_j \;=\; 2\sum_{(i,j)\in E_S}A_{ij}x_ix_j \;=\; 2\,\mathrm{Pol}(G,\mathbf{x}) \;=\; \sum_v \mathrm{pol}(v).$$

Es decir $\mathrm{Pol}=\tfrac12\mathbf{x}^\top A\mathbf{x}=\tfrac12\sum_v\mathrm{pol}(v)$.

> **Verificación (código).** `pcd.py::_compute_objective` y
> `structural.py::compute_aronsson_metrics` computan los conteos $N^\pm$ sobre
> `i<j` (conteo simple) ⇒ trabajan con $\mathrm{Pol}$, no con $\mathbf{x}^\top A\mathbf{x}$.

---

## D2 — Descomposición nodal $\mathrm{pol}(v)=\mathrm{coh}(v)-\mathrm{fru}(v)$

**Enunciado.** Para un nodo $v$ con asignación $x_v\neq 0$,
$$\mathrm{pol}(v) \;=\; x_v(A\mathbf{x})_v \;=\; \underbrace{d^+_{\mathrm{intra}}(v)+d^-_{\mathrm{inter}}(v)}_{\mathrm{coh}(v)} \;-\; \underbrace{\bigl(d^-_{\mathrm{intra}}(v)+d^+_{\mathrm{inter}}(v)\bigr)}_{\mathrm{fru}(v)}.$$

**Derivación.** $x_v(A\mathbf{x})_v=\sum_j A_{vj}\,x_vx_j$. Para cada vecino $j$ con
$x_j\neq0$, el sumando $A_{vj}x_vx_j$ vale:

| | $x_vx_j=+1$ (mismo bloque) | $x_vx_j=-1$ (bloque opuesto) |
|---|---|---|
| $A_{vj}=+1$ | $+1$  (→ $d^+_{\mathrm{intra}}$) | $-1$  (→ $d^+_{\mathrm{inter}}$) |
| $A_{vj}=-1$ | $-1$  (→ $d^-_{\mathrm{intra}}$) | $+1$  (→ $d^-_{\mathrm{inter}}$) |

Agrupando los $+1$ en $\mathrm{coh}(v)$ y los $-1$ en $-\mathrm{fru}(v)$ se obtiene el enunciado. ∎

> **Verificación (código).** `polarizing_core.py::compute_polarizing_core`:
> `p_obs = x * (A @ x)` — exactamente $x_v(A\mathbf{x})_v$.

---

## D3 — Equivalencia polaridad ↔ frustración  *(resuelve M3)*

**Enunciado.** Con $\mathrm{Pol}=\tfrac12\mathbf{x}^\top A\mathbf{x}$ (D1),
$$F(G,\mathbf{x}) \;=\; \Phi \;=\; \frac{|E_S|-\mathrm{Pol}(G,\mathbf{x})}{2} \;=\; \tfrac12\sum_v\mathrm{fru}(v).$$

**Derivación.** De $\mathrm{Pol}=S-\Phi$ y $|E_S|=S+\Phi$:
$$|E_S|-\mathrm{Pol}=(S+\Phi)-(S-\Phi)=2\Phi \;\Longrightarrow\; \frac{|E_S|-\mathrm{Pol}}{2}=\Phi=F.$$
**Ojo:** la equivalencia max Pol ⇔ min F vale para $V_S$ fijo. Si PCD también elige los neutrales, $|E_S|$ depende de $\mathbf{x}$.
Además cada arista frustrada se cuenta en $\mathrm{fru}(v)$ por sus **dos**
extremos ⇒ $\sum_v\mathrm{fru}(v)=2\Phi$, de donde $F=\tfrac12\sum_v\mathrm{fru}(v)$. ∎

> **Chequeo de consistencia.** Con la convención **errónea** $\mathrm{Pol}=\mathbf{x}^\top A\mathbf{x}=2(S-\Phi)$ habría dado $\frac{|E|-\mathbf{x}^\top A\mathbf{x}}{2}=\frac{3\Phi-S}{2}\neq\Phi$ — el bug M3.
> **Verificación (código).** `structural.py::compute_structural_metrics`:
> `frustration = (n_in + n_ep) / total` $=\Phi/|E|$ (fracción), sobre `i<j`. ✓

---

## D4 — Pureza de alineación $p_{\mathrm{norm}}$ y taxonomía del plano

**Definición.** $\displaystyle p_{\mathrm{norm}}(i)=\frac{p(i)}{g(i)}\in[-1,1]$, con
$g(i)=\mathrm{coh}(i)+\mathrm{fru}(i)=|\{j: A_{ij}\neq0,\ x_j\neq0\}|$ el número de aristas de $i$
hacia nodos **asignados** (en $V_S$).

**Cota.** $p(i)=\mathrm{coh}(i)-\mathrm{fru}(i)$ con $\mathrm{coh},\mathrm{fru}\ge0$, luego
$|p(i)|\le g(i)$. Las aristas hacia neutrales no suman ni restan en $p(i)$ y tampoco
entran al denominador: $p_{\mathrm{norm}}$ es la fracción **neta** de las relaciones
juzgables por el eje que lo confirman. ∎

**Taxonomía del plano.** Entre nodos con $x_i\neq0$, $g(i)\ge1$ y $\deg(i)\ge5$, umbrales en la
mediana de $\deg$ (grado total, eje horizontal) y de $p_{\mathrm{norm}}$: núcleo organizador
(alto, alto), objeto disputado (alto, bajo), periferia leal (bajo, alto), marginal (bajo, bajo).

> **Historia.** Hasta dic 2026 el código y el Cap. 5 dividían por el grado total
> $\deg(i)$, mientras el Ap. B decía $g(i)$. Se unificó en $g(i)$. La sensibilidad
> a esa elección: 90 % de roles iguales, con cambios concentrados en el top 2 % de grado.
> **Verificación (código + test).** `signed_cleavage.core.plane.plane_roles`;
> `tests/test_sponge_plane.py::test_plane_roles_pnorm_uses_edges_to_assigned_nodes`.

---

## D5 — Eje de clivaje = eigenvector dominante de $A$  *(resuelve M2)*

**Enunciado.** La relajación continua de $\max_{\mathbf{x}\in\{-1,+1\}^n}\mathbf{x}^\top A\mathbf{x}$
sobre la esfera $\|\mathbf{x}\|^2=n$ tiene por óptimo el **eigenvector del mayor
eigenvalor algebraico de $A$** (cociente de Rayleigh). Ese eigenvector
$\mathbf{u}$ codifica el eje de clivaje (EigenSign, Bonchi 2019).

**Por qué $A$ y no la Laplaciana $L^\pm=D-A$.** $L^\pm$ es PSD con
$\mathbf{x}^\top L^\pm\mathbf{x}=\sum_{i<j}|A_{ij}|(x_i-\operatorname{sgn}(A_{ij})x_j)^2\ge0$.
El eje de clivaje **minimiza** esta forma ⇒ está en el eigenvalor **mínimo** de
$L^\pm$, no en el máximo.

> **Verificación (código).** `temporal.py::_principal_eigvec` usa
> `eigsh(A, which='LA')` (mayor eigenvalor algebraico) ✓; el pendiente M2b
> (`'LM'` vs `'LA'`) quedó resuelto.

---

## D6 — Align_T canónico (fracción de aristas) y sus controles

**Definición.** Para el subgrafo $G_\tau$ del macro-tema $\tau$ y una bipartición
$\mathbf{x}$:
$$\mathrm{Align}_T(\tau)=\frac{N^+_{\mathrm{intra}}(G_\tau)+N^-_{\mathrm{inter}}(G_\tau)}{|E(G_\tau)|}\in[0,1],$$
contando solo aristas con ambos extremos no neutrales.

**Esperanza bajo permutación de signos** (topología y partición fijas). Con
$\pi$ la fracción de aristas intra-bloque y $f^+$ la de aristas positivas,
$$\mathbb{E}[\mathrm{Align}_T(\tau)]=\pi f^+ + (1-\pi)(1-f^+),$$
que vale $\tfrac12$ solo si $\pi=\tfrac12$ o $f^+=\tfrac12$ (medias nulas
observadas: 0,50–0,66).

**Circularidad y controles** (peer review C2, re-review N2). Si $\mathbf{x}$ se
estima con las aristas de $\tau$, $\mathrm{Align}_T(\tau)$ está inflado. Controles:
1. *Leave-topic-out*: $\mathbf{x}_{-\tau}$ = PCD sin las interacciones de $\tau$.
2. *Leave-topic-out por par*: $\mathbf{x}_{-\tau}$ = PCD sin ninguna interacción de
   los pares presentes en $G_\tau$.
3. *Null de etiquetas*: barajar el tema entre interacciones (misma $\mathbf{x}$)
   da el $\mathrm{Align}_T$ esperado de un tema arbitrario del mismo tamaño
   (gradación).

> **Cifras (mapping canónico, 15 temas).** Con $\mathbf{x}$ global: media 0,740;
> LTO: 0,725 vs. 0,54 de azar; LTO por par: 0,711 vs. 0,533; null de etiquetas
> ≈0,76. 15/15 temas sobre el azar en ambos LTO.
> **Verificación (código + test).** `alignment.py::topic_pair_table`,
> `align_T_from_pairs`, `align_T_label_shuffle_null`, `align_T_sign_null`;
> `tests/test_align_t_controls.py`. Scripts: `analysis_align_t_controls.py`,
> `analysis_align_t_dyad_lto.py`.
> La versión por AMI entre particiones temáticas fue retirada del Cap. 2 (no se
> computaba); el 0,682 de 16 temas (`stage3_H02b_align_t_v2.csv`) es histórico.

---

## D7 — Dimensionalidad efectiva $D_{\mathrm{eff}}$ (solo referencia)

$$D_{\mathrm{eff}}=\exp\!\Bigl(-\sum_k w_k\log w_k\Bigr),\qquad w_k=|\lambda_k|/\textstyle\sum_j|\lambda_j|.$$
En estas redes dispersas correlaciona $r=0{,}92$ con el número de nodos: mide
tamaño, no dimensión. Se reporta solo como referencia; la medida operativa es D8.

---

## D8 — Unidimensionalidad espectral $\kappa$

$$\kappa(A)=1-\frac{\lambda_2^+(A)}{\lambda_1(A)}\in[0,1],\qquad \lambda_2^+=\max(\lambda_2,0),$$
con $\lambda_1\ge\lambda_2$ los dos mayores eigenvalores algebraicos.
$\kappa\to1$: un solo eje; $\kappa\to0$: segunda dimensión comparable.
Robusta al tamaño ($r=-0{,}20$ con $n$); $\bar\kappa=0{,}37$.

> **Verificación (código + test).** `temporal.py::compute_kappa`; `tests/test_kappa.py`.

---

## D9 — Polarización por arista $\mathrm{POL}_e$

$$\mathrm{POL}_e=\frac{\mathbf{x}^\top A\mathbf{x}}{2\,m_S}=\frac{S_S-\Phi_S}{m_S}=1-2\,\frac{\Phi_S}{m_S}\in[-1,1],$$
con $m_S=S_S+\Phi_S$ las aristas con ambos extremos no neutrales (D1:
$\mathbf{x}^\top A\mathbf{x}=2(S_S-\Phi_S)$). A diferencia de
$\mathrm{POL}=\mathbf{x}^\top A\mathbf{x}/|S|$ (grado medio neto, $r=0{,}96$ con el
número de aristas), es invariante a replicar la red.

> **Verificación (código + test).** `structural.py::polarization_per_edge`;
> `tests/test_pol_per_edge.py`.

---

## D10 — Estabilidad del eje y acuerdo de bloque

$$r_t=\bigl|\mathrm{corr}(\mathbf{u}_t,\mathbf{u}_{t+1})\bigr|$$
sobre actores comunes (D5). $r_t$ mezcla eje y centralidad: el eigenvector de
$|A|$ da una estabilidad casi igual (0,73 vs. 0,72). Controles:
- *Null de signos*: permutar los signos en cada snapshot (preserva topología y
  centralidad); $\bar r_{\mathrm{null}}=0{,}46$.
- *Acuerdo de bloque*: entre actores comunes con $|u_{t,i}u_{t+1,i}|$ sobre la
  mediana, fracción con $\operatorname{sgn}u_{t,i}=\operatorname{sgn}u_{t+1,i}$,
  tomando $\max(f,1-f)$ por la ambigüedad de signo de $\mathbf{u}$.
  Observado 0,83 vs. 0,56 de null (24/24 transiciones).

> **Verificación (código + test).** `temporal.py::permute_signs`,
> `side_agreement`, `eigvec_abs_corr`; `tests/test_rereview_controls.py`.
> Script: `analysis_stability_null.py`.

---

## D11 — Null de "un solo eje más ruido" para κ

Dada $A$, sea $\mathbf{x}=\operatorname{sgn}\mathbf{v}_1(A)$ y $\phi$ la fracción de
aristas que contradicen $\mathbf{x}$. El null conserva la topología, fija
$A'_{ij}=x_ix_j$ (rango uno) e invierte cada arista con probabilidad $\phi$. Así
tiene el mismo eje y el mismo nivel de ruido que los datos, pero ninguna segunda
dimensión estructurada. Resultado: $\bar\kappa_{\mathrm{null}}=0{,}35$ frente a
$\bar\kappa=0{,}37$; solo 2017-H1 ($p=0{,}014$) y 2018-H1 ($p=0{,}03$) son
significativamente multidimensionales.

> **Verificación (código + test).** `temporal.py::rank_one_noise_null`;
> `tests/test_rereview_controls.py`; script `analysis_kappa_rank1_null.py`.

---

## D12 — Anclaje en bloques políticos (Cl4)

Para los actores recurrentes con bloque político estable $b_i\in\{0,1\}$
(izq/der) y bloque PCD $c_i\in\{0,1\}$ en el periodo:
$$\mathrm{acc}=\max\Bigl(\tfrac1n\textstyle\sum_i\mathbb 1[b_i=c_i],\;1-\tfrac1n\sum_i\mathbb 1[b_i=c_i]\Bigr),$$
por la arbitrariedad de la etiqueta de bloque de PCD. Null: permutar $b$ entre
esos actores (1000). Resultado: 0,82 vs 0,56; 20/24 semestres; organizadores
0,92, objetos 0,74.

> **Verificación (código).** `scripts/build_actor_coalitions.py` (etiquetas, a
> validar), `scripts/analysis_cl4_anchoring.py`.

---

## D13 — Bipartición de mínima frustración (familia FAULTANA)

Búsqueda local: invertir $x_i$ cambia $\mathbf{x}^\top A\mathbf{x}$ en $-4\,p(i)$, con
$p(i)=x_i(A\mathbf{x})_i$ (D2). Invertir el nodo con $p(i)$ más negativo mientras
exista $p(i)<0$ aumenta estrictamente $\mathbf{x}^\top A\mathbf{x}$ y termina en un
óptimo local con $p(i)\ge0\;\forall i$ (ningún nodo mejora cambiándose de bloque).
Por D3, maximizar $\mathbf{x}^\top A\mathbf{x}$ con $\mathbf{x}\in\{-1,+1\}^n$ minimiza
la frustración.

> **Verificación (código + test).** `detectors/minfrust.py`;
> `tests/test_rereview_controls.py::test_minfrust_recovers_planted_and_is_local_optimum`.

## D14 — Búsqueda local de PCD (ganancia exacta)

Objetivo (conteo simple, solo aristas entre nodos asignados, D1):
$$f(\mathbf{x})=(N^+_{\text{intra}}-N^-_{\text{intra}})+\alpha(N^-_{\text{inter}}-N^+_{\text{inter}})-\beta\sum_{m=1}^{k}|S_m|^2,\qquad x_i\in\{0,1,\dots,k\}.$$

Sea $M=AX$ con $X_{jm}=\mathbf{1}\{x_j=m\}$ (**no** $2AX$), $\eta_i=\sum_m M_{im}$ y
$s_c$ el tamaño de $S_c$ sin contar a $i$. Como $A_{ii}=0$, $M_{i\cdot}$ no depende de
$x_i$ y la ganancia de mover $i$ de neutral a $S_c$ es
$$G_c=f(x_i{=}c)-f(x_i{=}0)=(1+\alpha)M_{ic}-\alpha\,\eta_i-\beta(2s_c+1),\qquad G_0=0.$$

Algoritmo: inicialización uniforme en $\{0,\dots,k\}$; barridos en orden aleatorio
donde cada nodo pasa a $\arg\max_c G_c$ solo si mejora estrictamente; tras cada
movimiento se actualizan $M$ (solo en los vecinos de $i$, $O(\deg i)$) y los
tamaños. Se detiene cuando un barrido no mueve ningún nodo o tras `max_iter`.
Se repite con `n_restarts` semillas y se retiene el reinicio con mayor $f$: la
búsqueda y la selección optimizan **la misma** $f$.

**Corolario (lectura de β, α = 1).** Con α = 1, $G_c=M_{ic}-M_{i,\bar c}=p(i)$ evaluado
con $x_i$ en $S_c$ (D2), así que en un óptimo local todo nodo asignado cumple
$$p(i)\ \ge\ \beta\,(2s_c+1),$$
y un nodo queda neutral si ninguna asignación supera ese umbral. Como $p(i)$ es entero
(aristas ±1), β fija el mínimo de relaciones netas que confirman el eje para entrar a un
bloque, y el umbral crece con el bloque: con los bloques observados (38–100 nodos),
β = 0,01 exige $p(i)\ge2$ en bloques de más de 50 nodos (34 de 50) y $p(i)\ge1$ en el
resto; β = 0,005 admite siempre $p(i)=1$; β = 0,05 (bloques ~30) exige $p(i)\ge3$. Test: `tests/test_pcd.py::test_assigned_nodes_clear_beta_threshold`.

**Convergencia observada.** Con β = 0,01 los 250 reinicios (25 semestres × 10) convergen
en ≤ 17 barridos (media 6,7); ninguno toca `max_iter` = 50.

**Historia (bug de factor 2).** Hasta nov 2026 la búsqueda usaba $M=2AX$ sin
duplicar la penalización, es decir, maximizaba $2\,\mathrm{pol}-\beta\sum|S_m|^2$,
mientras los reinicios se rankeaban con $\mathrm{pol}-\beta\sum|S_m|^2$. Arreglado
en `main` (23f4808) y portado a esta rama el 5 dic 2026. **Los resultados que
dependen de PCD deben re-ejecutarse.**

> **Verificación (código + test).** `detectors/pcd.py::_local_gains`,
> `_local_search_sparse`; `tests/test_pcd.py` (ganancia = diferencia exacta de
> $f$, salida = óptimo local de la $f$ reportada, recuperación de bipartición
> plantada).

---

## D15 — Línea divisoria: neutralidad informativa

Con $k=2$ y $\alpha=1$, la ganancia de D14 para un nodo neutral $i$ es
$$G_A=(M_{iA}-M_{iB})-\beta(2s_A+1),\qquad G_B=(M_{iB}-M_{iA})-\beta(2s_B+1),$$
con $M_{iA}=\sum_{j\in S_A}A_{ij}$. Sea $\nu_i=M_{iA}-M_{iB}$ la **alineación neta**
de $i$ con el eje (aristas positivas hacia un bloque y negativas hacia el otro
suman del mismo lado) y $g_i$ su número de aristas hacia nodos no neutrales.

**Condición de neutralidad.** En un óptimo local de la búsqueda, $x_i=0$ implica
$G_A\le 0$ y $G_B\le 0$, es decir
$$|\nu_i|\le\tau_i,\qquad \tau_i=\beta\,(2\,s_{c(i)}+1),$$
con $c(i)$ el bloque hacia el que apunta $\nu_i$. Como $|S_m|\le\max_m|S_m|$,
basta la cota uniforme del periodo $\tau_t=\beta(2\max_m|S_m|+1)$.

**Neutralidad no informativa.** Un nodo perfectamente alineado tiene $|\nu_i|=g_i$,
así que queda neutral si $g_i\le\tau_t$. Para esos nodos la neutralidad la produce
la regularización de tamaño, no su posición: un actor con una o dos relaciones,
todas coherentes con el eje, queda fuera de los bloques. Con $\beta=0{,}01$ y
bloques de 40–100 actores, $\tau_t\approx 0{,}9$–$2{,}0$ (datos normalizados, 9 dic).

**Definición (línea divisoria).** En el periodo $t$,
$$L_t=\{\,i:\ x_i=0,\ g_i>\tau_t\,\}.$$
Son los neutrales que **podrían** haber entrado a un bloque por volumen de
relaciones y no entraron porque sus relaciones no se alinean con el eje.

**Qué es por construcción y qué es empírico.**
- Por construcción: $|\nu_i|/g_i\le\tau_t/g_i<1$ para $i\in L_t$ (no están
  perfectamente alineados). La cota es débil: con $g_i=3$ y $\tau_t=2{,}4$ permite
  $|\nu_i|/g_i$ hasta $0{,}8$.
- Empírico: que $|\nu_i|/g_i$ quede muy por debajo de la cota, que $i$ tenga aristas
  hacia **ambos** bloques, el signo de esas aristas (puente: positivas hacia ambos;
  blanco común: negativas hacia ambos) y su relación con el centro político.

> **Verificación (código).** `scripts/analysis_dividing_line.py` calcula $\tau_t$,
> $g_i$ y $\nu_i$ por periodo y comprueba que ningún neutral viola $|\nu_i|\le\tau_t$.

---

## Mapa derivación ↔ código ↔ tesis

| Deriv. | Concepto | Código (`src/signed_cleavage/`) | Tesis | Estado |
|---|---|---|---|---|
| D1 | Polaridad, factor ½ | `detectors/pcd.py`, `metrics/structural.py` (i<j) | Cap 2 ec. pol-global | ✅ |
| D2 | $\mathrm{pol}(v)$ nodal | `core/polarizing_core.py` (`x*(A@x)`) | Cap 2 ec. pol-nodo | ✅ |
| D3 | Pol ↔ frustración | `metrics/structural.py` | Cap 2 ec. frustracion | ✅ |
| D4 | $p_{\mathrm{norm}}$ y plano | `core/plane.py` | Ap. del núcleo, ec. pnorm y taxonomía de roles | ✅ (nota corregida) |
| D5 | Eigenvector de $A$ | `metrics/temporal.py::_principal_eigvec` | Cap 2 §lente, Cap 3 §met-temporal | ✅ |
| D6 | Align_T y controles | `metrics/alignment.py` + tests | Cap 3 ec. alignt, Cap 4 §res-alignt | ✅ |
| D7 | $D_{\mathrm{eff}}$ (referencia) | `metrics/temporal.py::compute_d_eff` | Ap. de robustez (solo como referencia; reemplazado por κ) | ✅ |
| D8 | $\kappa$ | `metrics/temporal.py::compute_kappa` | Cap 2 ec. kappa, Ap. de robustez | ✅ |
| D9 | $\mathrm{POL}_e$ | `metrics/structural.py::polarization_per_edge` | Cap 3 ec. pole | ✅ |
| D10 | $r_t$, acuerdo de bloque | `metrics/temporal.py` | Cap 3 ec. estab, Cap 4 §res-estabilidad | ✅ |
| D11 | Null de κ (un eje + ruido) | `metrics/temporal.py::rank_one_noise_null` | Cap 3 §met-temporal, Ap. de robustez §res-kappa | ✅ |
| D12 | Cl4 anclaje | `scripts/analysis_cl4_anchoring.py` | Cap 3 §met-cl4, Cap 4 §res-anclaje | ✅ (etiquetas revisadas 9 dic) |
| D13 | Mínima frustración | `detectors/minfrust.py` | Ap. del núcleo §res-robustez | ✅ |
| D14 | Búsqueda local de PCD | `detectors/pcd.py::_local_gains` | Cap. 2 ec. pcd, ec. pcd-gain, Alg. pcd | ✅ código · ✅ resultados re-ejecutados (9 dic) |
| D15 | Línea divisoria (neutralidad informativa) | `scripts/analysis_dividing_line.py` | Cap. 2 §modelo-pcd (def:linea), Ap. B §app:pcd, Cap. 4 §res-linea | ✅ |

**Pendiente menor:** verificar el DOI duplicado `sarmiento2025`/`gullo2026densest`.
