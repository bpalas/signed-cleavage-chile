from __future__ import annotations


import pytest


from signed_cleavage.validation.scoring import (
    match_article,
    normalize,
    polarity_pairs,
    reconcile,
    score_corpus,
)

# Fixture: un articulo con 3 actores individuales + 1 institucional
UNIONS = {
    "U1": {"type": "non_roster_actor", "canonical_names": ["Ericka Farías"],
           "surfaces": ["delegada Farías", "la autoridad"]},
    "U3": {"type": "roster_actor", "canonical_names": ["José Antonio Kast Adriasola"],
           "surfaces": ["José Antonio Kast"]},
    "U6": {"type": "roster_actor", "canonical_names": ["Ramon Farias Ponce"], "surfaces": []},
    "U4": {"type": "institutional_actor", "canonical_names": ["Gobierno de Chile"],
           "surfaces": ["el gobierno"]},
}


def test_normalize_quita_tildes_y_baja():
    assert normalize("José Antonio KAST") == "jose antonio kast"
    assert normalize("  Ericka  Farías ") == "ericka farias"


def test_reconcile_por_canonical_name():
    assert reconcile("José Antonio Kast", UNIONS) == "U3"


def test_reconcile_por_surface():
    assert reconcile("la autoridad", UNIONS) == "U1"


def test_reconcile_sin_match_devuelve_none():
    assert reconcile("Pedro Pérez", UNIONS) is None


def test_reconcile_nombre_parcial_subconjunto():
    # el gold guarda nombre legal completo; el extractor emite la forma corta
    unions = {"U3": {"type": "roster_actor",
                     "canonical_names": ["José Antonio Kast Adriasola"], "surfaces": []}}
    assert reconcile("José Antonio Kast", unions) == "U3"
    assert reconcile("Sebastián Piñera", {"U4": {"type": "roster_actor",
        "canonical_names": ["Sebastián Piñera Echenique"], "surfaces": []}}) == "U4"


def test_reconcile_un_solo_token_es_ambiguo():
    # un apellido solo no basta para reconciliar (riesgo de falso match)
    assert reconcile("Piñera", {"U4": {"type": "roster_actor",
        "canonical_names": ["Sebastián Piñera Echenique"], "surfaces": []}}) is None


def test_reconcile_ambiguo_entre_dos_uniones_devuelve_none():
    unions = {
        "U1": {"type": "roster_actor", "canonical_names": ["Andrés Chadwick Piñera"], "surfaces": []},
        "U4": {"type": "roster_actor", "canonical_names": ["Sebastián Piñera Echenique"], "surfaces": []},
    }
    # "Piñera Piñera" no debe resolver a ninguno con confianza
    assert reconcile("Andrés Chadwick", unions) == "U1"  # subconjunto unico de U1


def test_reconcile_ignora_institucional():
    # el gobierno es institucional → fuera del scope individual de la tesis
    assert reconcile("el gobierno", UNIONS, individuals_only=True) is None


def test_match_article_tp_fp_fn():
    gold = [
        {"u_from": "U3", "u_to": "U1", "polarity": "negative"},
        {"u_from": "U1", "u_to": "U6", "polarity": "positive"},
    ]
    emitted = [
        {"from": "José Antonio Kast", "to": "delegada Farías", "sentiment": "negative"},
        {"from": "Ericka Farías", "to": "Pedro Pérez", "sentiment": "positive"},  # actor desconocido
    ]
    r = match_article(emitted, gold, UNIONS)
    assert r["tp"] == 1
    assert r["fn"] == 1  # U1->U6 no emitida
    assert r["fp"] == 1  # par con actor no reconciliable
    assert r["polarity_correct"] == 1
    assert r["polarity_total"] == 1


def test_match_article_polaridad_incorrecta():
    gold = [{"u_from": "U3", "u_to": "U1", "polarity": "negative"}]
    emitted = [{"from": "José Antonio Kast", "to": "Ericka Farías", "sentiment": "positive"}]
    r = match_article(emitted, gold, UNIONS)
    assert r["tp"] == 1
    assert r["polarity_correct"] == 0
    assert r["polarity_total"] == 1


def test_match_excluye_pares_institucionales_del_gold():
    # gold con una relacion hacia institucion: fuera del scope, no cuenta como fn
    gold = [
        {"u_from": "U3", "u_to": "U4", "polarity": "negative"},  # -> institucion
        {"u_from": "U3", "u_to": "U1", "polarity": "negative"},
    ]
    emitted = [{"from": "José Antonio Kast", "to": "Ericka Farías", "sentiment": "negative"}]
    r = match_article(emitted, gold, UNIONS)
    assert r["gold_individual"] == 1
    assert r["tp"] == 1
    assert r["fn"] == 0


def test_score_corpus_agrega_y_calcula_metricas():
    per_article = [
        {"tp": 3, "fp": 1, "fn": 2, "polarity_correct": 2, "polarity_total": 3,
         "gold_individual": 5},
        {"tp": 1, "fp": 0, "fn": 1, "polarity_correct": 1, "polarity_total": 1,
         "gold_individual": 2},
    ]
    m = score_corpus(per_article)
    assert m["precision"] == pytest.approx(4 / 5)   # tp/(tp+fp)=4/5
    assert m["recall"] == pytest.approx(4 / 7)      # tp/(tp+fn)=4/6? no: tp=4 fn=3 ->4/7
    assert m["polarity_accuracy"] == pytest.approx(3 / 4)
    assert m["f1"] == pytest.approx(2 * (4/5) * (4/7) / ((4/5) + (4/7)))


def test_polarity_pairs_usa_el_mismo_emparejamiento():
    gold = [{"u_from": "U3", "u_to": "U1", "polarity": "negative"},
            {"u_from": "U1", "u_to": "U3", "polarity": "positive"},
            {"u_from": "U3", "u_to": "U4", "polarity": "negative"}]   # institucional -> fuera
    emitted = [{"from": "José Antonio Kast", "to": "Ericka Farías", "sentiment": "negative"},
               {"from": "Ericka Farías", "to": "José Antonio Kast", "sentiment": "neutral"}]
    pairs = sorted(polarity_pairs(emitted, gold, UNIONS))
    assert pairs == [("negative", "negative"), ("positive", "neutral")]
    m = match_article(emitted, gold, UNIONS)
    assert m["polarity_total"] == len(pairs)


# ---- 2026-12-10 (PR-03-precision-extraccion): FP separados, no dirigido, duplicados ---- #

def test_fp_se_separa_en_no_reconciliable_y_sin_gold():
    gold = [{"u_from": "U3", "u_to": "U1", "polarity": "negative"}]
    emitted = [
        {"from": "José Antonio Kast", "to": "Ericka Farías", "sentiment": "negative"},  # TP
        {"from": "José Antonio Kast", "to": "Pedro Pérez", "sentiment": "negative"},    # no reconc.
        {"from": "Ramon Farias", "to": "José Antonio Kast", "sentiment": "positive"},   # sin gold
    ]
    r = match_article(emitted, gold, UNIONS)
    assert r["fp"] == 2
    assert r["fp_unreconciled"] == 1
    assert r["fp_reconciled_no_gold"] == 1
    assert r["fp"] == r["fp_unreconciled"] + r["fp_reconciled_no_gold"]


def test_no_dirigido_empareja_la_relacion_inversa():
    gold = [{"u_from": "U3", "u_to": "U1", "polarity": "negative"}]
    emitted = [{"from": "Ericka Farías", "to": "José Antonio Kast", "sentiment": "negative"}]
    d = match_article(emitted, gold, UNIONS)                  # dirigido: B->A != A->B
    assert (d["tp"], d["fp"], d["fn"]) == (0, 1, 1)
    u = match_article(emitted, gold, UNIONS, directed=False)  # no dirigido: {A,B}
    assert (u["tp"], u["fp"], u["fn"]) == (1, 0, 0)
    assert u["polarity_correct"] == 1


def test_duplicados_last_sobrescribe_y_majority_agrega():
    gold = [{"u_from": "U3", "u_to": "U1", "polarity": "negative"}]
    emitted = [
        {"from": "José Antonio Kast", "to": "Ericka Farías", "sentiment": "negative"},
        {"from": "José Antonio Kast", "to": "Ericka Farías", "sentiment": "negative"},
        {"from": "José Antonio Kast", "to": "Ericka Farías", "sentiment": "positive"},
    ]
    last = match_article(emitted, gold, UNIONS)
    assert last["tp"] == 1 and last["polarity_correct"] == 0     # gana la última (+)
    maj = match_article(emitted, gold, UNIONS, dup="majority")
    assert maj["tp"] == 1 and maj["polarity_correct"] == 1       # 2 negativas vs 1 positiva
    assert maj["n_emitted"] == 1


def test_multiset_cuenta_cada_relacion_emitida():
    gold = [{"u_from": "U3", "u_to": "U1", "polarity": "negative"}]
    emitted = [
        {"from": "José Antonio Kast", "to": "Ericka Farías", "sentiment": "positive"},
        {"from": "José Antonio Kast", "to": "Ericka Farías", "sentiment": "negative"},
    ]
    m = match_article(emitted, gold, UNIONS, dup="multiset")
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 0)
    assert m["fp_reconciled_no_gold"] == 1
    assert m["polarity_correct"] == 1 and m["polarity_total"] == 1  # empareja la que acierta
    assert m["n_emitted"] == 2
    assert m["unmatched_non_neutral"] == 1                          # la positiva sobrante


def test_multiset_no_dirigido_con_ambas_direcciones_en_gold():
    gold = [{"u_from": "U3", "u_to": "U1", "polarity": "negative"},
            {"u_from": "U1", "u_to": "U3", "polarity": "negative"}]
    emitted = [{"from": "José Antonio Kast", "to": "Ericka Farías", "sentiment": "negative"}]
    m = match_article(emitted, gold, UNIONS, directed=False, dup="multiset")
    assert (m["tp"], m["fp"], m["fn"]) == (1, 0, 1)
    p = match_article(emitted, gold, UNIONS, directed=False, dup="majority")
    assert (p["tp"], p["fp"], p["fn"]) == (1, 0, 0)               # un solo par no dirigido


def test_majority_cuenta_no_reconciliables_por_par():
    emitted = [{"from": "Pedro Pérez", "to": "Juan Soto", "sentiment": "negative"},
               {"from": "Pedro Pérez", "to": "Juan Soto", "sentiment": "negative"}]
    assert match_article(emitted, [], UNIONS)["fp_unreconciled"] == 2
    assert match_article(emitted, [], UNIONS, dup="majority")["fp_unreconciled"] == 1
    assert match_article(emitted, [], UNIONS, dup="multiset")["fp_unreconciled"] == 2


def test_aggregate_polarity_regla_suma():
    from signed_cleavage.validation.scoring import aggregate_polarity
    assert aggregate_polarity(["negative", "negative", "positive"]) == "negative"
    assert aggregate_polarity(["neutral", "positive"]) == "positive"
    assert aggregate_polarity(["positive", "negative"]) == "neutral"


def test_dup_invalido_falla():
    with pytest.raises(ValueError):
        match_article([], [], UNIONS, dup="first")


def test_score_corpus_suma_fp_separados_y_precision_reconciliada():
    per_article = [
        {"tp": 2, "fp": 3, "fn": 1, "fp_unreconciled": 1, "fp_reconciled_no_gold": 2,
         "polarity_correct": 2, "polarity_total": 2, "gold_individual": 3,
         "n_emitted": 5, "unmatched_non_neutral": 2},
        {"tp": 1, "fp": 1, "fn": 0, "fp_unreconciled": 1, "fp_reconciled_no_gold": 0,
         "polarity_correct": 1, "polarity_total": 1, "gold_individual": 1,
         "n_emitted": 2, "unmatched_non_neutral": 1},
    ]
    m = score_corpus(per_article)
    assert m["fp_unreconciled"] == 2 and m["fp_reconciled_no_gold"] == 2
    assert m["precision"] == pytest.approx(3 / 7)
    assert m["precision_reconciled"] == pytest.approx(3 / 5)


def test_intervalos_binomiales():
    from signed_cleavage.validation.intervals import binomial_ci, zero_event_upper
    ci = binomial_ci(52, 55)
    assert ci["wilson_low"] < 52 / 55 < ci["wilson_high"]
    assert ci["cp_low"] <= ci["wilson_low"] + 0.02
    z = zero_event_upper(46)
    assert z["rule_of_three"] == pytest.approx(3 / 46)
    assert (1 - z["exact_one_sided"]) ** 46 == pytest.approx(0.05)
    # la bilateral de Clopper–Pearson con 0 eventos coincide con binomial_ci
    assert z["cp_two_sided"] == pytest.approx(binomial_ci(0, 46)["cp_high"])
