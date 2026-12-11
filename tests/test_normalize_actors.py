import pandas as pd

from signed_cleavage.data.loader import _is_placeholder, _name_key, normalize_actor_names


def _df(pairs):
    return pd.DataFrame([{"actor_1": a, "actor_2": b, "sign": 1, "topic": "t",
                          "date": "2020-01-01", "article_id": i}
                         for i, (a, b) in enumerate(pairs)])


def test_name_key_ignora_tildes_y_mayusculas():
    assert _name_key("Sebastián  Piñera") == _name_key("sebastian pinera")
    assert _name_key("josè antonio kast") == _name_key("jose antonio kast")


def test_name_key_ignora_guiones_apostrofes_y_espacios():
    assert _name_key("alejandro garcía-huidobro") == _name_key("alejandro garcía huidobro")
    assert _name_key("adriana delpiano") == _name_key("adriana del piano")
    assert _name_key("miguel o´ryan") == _name_key("miguel o'ryan")
    assert _name_key("ana pérez") != _name_key("ana pérez soto")


def test_marcadores_de_la_extraccion():
    for junk in ["no node", "no_target", "sin destinatario específico", "desconocido",
                 "undefined", "medidas_fiscales", "anónimo militante"]:
        assert _is_placeholder(junk), junk
    for name in ["noam titelman", "sinclair", "nolberto díaz", "ninoska payauna",
                 "luciano cruz-coke", "michel de l'herbe"]:
        assert not _is_placeholder(name), name


def test_unifica_variantes_con_guion():
    d = normalize_actor_names(_df([
        ("alejandro garcía-huidobro", "x"), ("alejandro garcía-huidobro", "y"),
        ("alejandro garcía huidobro", "z"), ("no node", "x"),
    ]))
    assert len(d) == 3
    assert set(d["actor_1"]) == {"alejandro garcía-huidobro"}


def test_unifica_en_la_grafia_mas_frecuente():
    d = normalize_actor_names(_df([
        ("álvaro elizalde", "x"), ("álvaro elizalde", "y"),
        ("alvaro elizalde", "z"),
    ]))
    assert set(d["actor_1"]) == {"álvaro elizalde"}


def test_descarta_actores_sin_letras_y_autolazos():
    d = normalize_actor_names(_df([
        ("0", "ana"), ("7", "luis"), ("ana", "luis"),
        ("joaquín lavín", "joaquin lavin"),
    ]))
    assert len(d) == 1
    assert set(d.iloc[0][["actor_1", "actor_2"]]) == {"ana", "luis"}
