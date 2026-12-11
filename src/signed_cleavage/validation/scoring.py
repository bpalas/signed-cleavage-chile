from __future__ import annotations

import collections
import unicodedata

# Validacion de la Capa 1 (extraccion LLM) contra el gold multi-juez
# (gold_standard_v5, Bro 2026). Reconcilia los nombres que emite el extractor de
# la tesis con los union_id del gold via canonical_names + surfaces, y empareja
# relaciones por par de uniones. El prompt de la tesis solo extrae individuos
# identificables, asi que el scope se restringe a actores no institucionales
# para una comparacion apples-to-apples.
#
# Variantes de emparejamiento (revision 2026-12-10, PR-03-precision-extraccion):
#   directed=True   par ORDENADO (u_from, u_to): A->B != B->A (definicion original)
#   directed=False  par NO ordenado {A, B}: el grafo de la tesis es no dirigido
#   dup="last"      definicion original: dentro de un articulo, si el mismo par
#                   aparece varias veces, la ultima relacion sobrescribe a las
#                   anteriores (en emitidas y en gold). Unidad mixta: los
#                   no reconciliables cuentan por relacion y los reconciliados por par.
#   dup="majority"  unidad = par unico (tambien para los no reconciliables, por
#                   par de nombres normalizados); la polaridad del par es la de
#                   la suma de signos (n_pos - n_neg; empate -> neutral), la
#                   misma regla 'sum' con que builder agrega el grafo.
#   dup="multiset"  unidad = relacion: cada relacion emitida cuenta. Por par,
#                   tp = min(n_emitidas, n_gold); el exceso emitido es FP y el
#                   exceso gold es FN. Polaridad: emparejamiento que maximiza
#                   el acuerdo (primero polaridades iguales).
# Los FP se separan en
#   fp_unreconciled       algun extremo no se reconcilia con una union individual
#                         (actor fuera de las entidades del gold, institucion,
#                         apellido solo o nombre ambiguo)
#   fp_reconciled_no_gold ambos extremos se reconcilian, pero el gold no trae
#                         esa relacion (puede ser error del extractor u omision
#                         del gold; no se distingue sin revision manual)

_INDIVIDUAL_TYPES = {"roster_actor", "non_roster_actor"}
_POLS = ("positive", "negative", "neutral")
DUP_MODES = ("last", "majority", "multiset")


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.lower().split())


def _tokens(s: str) -> frozenset:
    return frozenset(normalize(s).split())


def reconcile(name: str, unions: dict, individuals_only: bool = True) -> str | None:
    # WHY subconjunto de tokens: el gold guarda el nombre legal completo
    # ("Sebastian Pinera Echenique") y el extractor emite la forma de uso
    # ("Sebastian Pinera"). Match si los tokens emitidos son subconjunto de
    # algun nombre de la union. >=2 tokens exigidos (un apellido solo es
    # ambiguo); si dos uniones distintas matchean, None (no inventar).
    nt = _tokens(name)
    if len(nt) < 2:
        return None
    hits = {}
    for uid, u in unions.items():
        if individuals_only and u.get("type") not in _INDIVIDUAL_TYPES:
            continue
        best = 0
        for cand in list(u.get("canonical_names", [])) + list(u.get("surfaces", [])):
            ct = _tokens(cand)
            if nt <= ct and len(ct) > best:
                best = len(ct)
        if best:
            hits[uid] = best
    if not hits:
        return None
    top = max(hits.values())
    winners = [uid for uid, v in hits.items() if v == top]
    return winners[0] if len(winners) == 1 else None


def _is_individual(uid: str, unions: dict) -> bool:
    return unions.get(uid, {}).get("type") in _INDIVIDUAL_TYPES


def _key(a, b, directed: bool):
    return (a, b) if directed else tuple(sorted((a, b)))


def aggregate_polarity(pols) -> str:
    """Polaridad de un par con varias relaciones: signo de n_pos - n_neg
    (regla 'sum' del grafo; los neutrales suman 0; empate -> neutral)."""
    s = sum(1 if p == "positive" else -1 if p == "negative" else 0 for p in pols)
    return "positive" if s > 0 else "negative" if s < 0 else "neutral"


def _match_counts(e_pols: list, g_pols: list) -> tuple[list, list]:
    """Empareja dos multiconjuntos de polaridades maximizando el acuerdo.
    Devuelve (pares (gold, emitida) emparejados, polaridades emitidas sobrantes)."""
    ce, cg = collections.Counter(e_pols), collections.Counter(g_pols)
    pairs = []
    for p in _POLS:                       # primero las coincidencias
        k = min(ce[p], cg[p])
        pairs += [(p, p)] * k
        ce[p] -= k
        cg[p] -= k
    rest_e = [p for p in _POLS for _ in range(ce[p])]
    rest_g = [p for p in _POLS for _ in range(cg[p])]
    k = min(len(rest_e), len(rest_g))
    pairs += list(zip(rest_g[:k], rest_e[:k]))
    return pairs, rest_e[k:]


def match_detail(emitted: list, gold: list, unions: dict,
                 individuals_only: bool = True, directed: bool = True,
                 dup: str = "last") -> dict:
    """Emparejamiento completo de un articulo (ver variantes arriba).

    Devuelve los conteos de match_article mas `pairs` (lista de
    (polaridad_gold, polaridad_emitida) emparejadas) y `unmatched_emitted`
    (polaridades de las relaciones emitidas sin contraparte en el gold, en la
    unidad del modo)."""
    if dup not in DUP_MODES:
        raise ValueError(f"dup debe ser uno de {DUP_MODES}: {dup!r}")

    g_rel = collections.defaultdict(list)          # par -> [polaridad, ...]
    for g in gold:
        if individuals_only and not (
            _is_individual(g["u_from"], unions) and _is_individual(g["u_to"], unions)
        ):
            continue
        g_rel[_key(g["u_from"], g["u_to"], directed)].append(g["polarity"])

    e_rel = collections.defaultdict(list)
    unrec = []                                     # [(clave de nombres, polaridad)]
    for e in emitted:
        uf = reconcile(e["from"], unions, individuals_only)
        ut = reconcile(e["to"], unions, individuals_only)
        pol = e.get("sentiment")
        if uf is None or ut is None:
            unrec.append((_key(normalize(str(e["from"])), normalize(str(e["to"])),
                               directed), pol))
            continue
        e_rel[_key(uf, ut, directed)].append(pol)

    pairs, unmatched = [], []
    tp = fn = fp_rec = 0
    if dup == "multiset":
        for p in set(g_rel) | set(e_rel):
            m, rest = _match_counts(e_rel.get(p, []), g_rel.get(p, []))
            pairs += m
            unmatched += rest
            tp += len(m)
            fn += len(g_rel.get(p, [])) - len(m)
            fp_rec += len(rest)
        fp_unrec = len(unrec)
        unmatched += [pol for _, pol in unrec]
        n_emitted = len(emitted)
    else:
        agg = (lambda v: v[-1]) if dup == "last" else aggregate_polarity
        gp = {p: agg(v) for p, v in g_rel.items()}
        ep = {p: agg(v) for p, v in e_rel.items()}
        for p, gpol in gp.items():
            if p in ep:
                tp += 1
                pairs.append((gpol, ep[p]))
            else:
                fn += 1
        extra = [p for p in ep if p not in gp]
        fp_rec = len(extra)
        unmatched += [ep[p] for p in extra]
        if dup == "last":                          # definicion original: por relacion
            fp_unrec = len(unrec)
            unmatched += [pol for _, pol in unrec]
        else:                                      # por par de nombres unico
            u_agg = collections.defaultdict(list)
            for k, pol in unrec:
                u_agg[k].append(pol)
            fp_unrec = len(u_agg)
            unmatched += [aggregate_polarity(v) for v in u_agg.values()]
        n_emitted = len(ep) + fp_unrec

    pol_ok = sum(1 for g, e in pairs if g == e)
    return {"tp": tp, "fp": fp_unrec + fp_rec, "fn": fn,
            "fp_unreconciled": fp_unrec, "fp_reconciled_no_gold": fp_rec,
            "polarity_correct": pol_ok, "polarity_total": len(pairs),
            "gold_individual": sum(len(v) for v in g_rel.values())
            if dup == "multiset" else len(g_rel),
            "n_emitted": n_emitted,
            "unmatched_non_neutral": sum(1 for p in unmatched
                                         if p in ("positive", "negative")),
            "pairs": pairs, "unmatched_emitted": unmatched}


def match_article(emitted: list, gold: list, unions: dict,
                  individuals_only: bool = True, directed: bool = True,
                  dup: str = "last") -> dict:
    """Conteos tp/fp/fn y de polaridad de un articulo. Con los valores por
    defecto (dirigido, dup='last') reproduce la definicion original."""
    d = match_detail(emitted, gold, unions, individuals_only, directed, dup)
    d.pop("pairs")
    d.pop("unmatched_emitted")
    return d


def polarity_pairs(emitted: list, gold: list, unions: dict,
                   individuals_only: bool = True, directed: bool = True,
                   dup: str = "last") -> list:
    """Pares (polaridad_gold, polaridad_emitida) de las relaciones emparejadas,
    con el mismo emparejamiento que match_article (para matrices de confusión)."""
    return match_detail(emitted, gold, unions, individuals_only, directed, dup)["pairs"]


_SUM_KEYS = ("fp_unreconciled", "fp_reconciled_no_gold", "n_emitted",
             "unmatched_non_neutral")


def score_corpus(per_article: list) -> dict:
    tp = sum(a["tp"] for a in per_article)
    fp = sum(a["fp"] for a in per_article)
    fn = sum(a["fn"] for a in per_article)
    pol_ok = sum(a["polarity_correct"] for a in per_article)
    pol_total = sum(a["polarity_total"] for a in per_article)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    out = {"precision": precision, "recall": recall, "f1": f1,
           "polarity_accuracy": pol_ok / pol_total if pol_total else 0.0,
           "tp": tp, "fp": fp, "fn": fn,
           "polarity_correct": pol_ok, "polarity_total": pol_total,
           "n_articles": len(per_article)}
    if per_article and all("fp_reconciled_no_gold" in a for a in per_article):
        for k in _SUM_KEYS:
            out[k] = sum(a[k] for a in per_article)
        # precision sin castigar los no reconciliables (cota optimista)
        den = tp + out["fp_reconciled_no_gold"]
        out["precision_reconciled"] = tp / den if den else 0.0
    return out


def recovery_by_pair(emitted: list, gold: list, unions: dict,
                     directed: bool = True) -> list:
    """
    Por cada relación gold entre individuos: (tipo_from, tipo_to, recuperada).
    Permite medir si la cobertura depende de la prominencia del actor
    (roster_actor = élite del roster vs non_roster_actor). Re-review N7.
    """
    emitted_pairs = set()
    for e in emitted:
        uf = reconcile(e["from"], unions, True)
        ut = reconcile(e["to"], unions, True)
        if uf is not None and ut is not None:
            emitted_pairs.add(_key(uf, ut, directed))
    out = []
    for g in gold:
        if not (_is_individual(g["u_from"], unions) and _is_individual(g["u_to"], unions)):
            continue
        out.append((unions[g["u_from"]]["type"], unions[g["u_to"]]["type"],
                    _key(g["u_from"], g["u_to"], directed) in emitted_pairs))
    return out
