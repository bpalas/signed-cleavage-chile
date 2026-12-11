import pandas as pd

from signed_cleavage.validation.sampling import BottomKSampler, context_window


def test_bottomk_keeps_k_per_stratum_and_covers_whole_file():
    df = pd.DataFrame({"s": ["a", "b"] * 500, "pos": range(1000)})
    smp = BottomKSampler(k=50, strata=["s"], seed=1)
    for i in range(0, 1000, 100):          # 10 chunks en orden
        smp.update(df.iloc[i:i + 100])
    out = smp.result()
    assert out.groupby("s").size().to_dict() == {"a": 50, "b": 50}
    assert out["pos"].is_unique
    # no se queda con los primeros chunks: hay filas de la segunda mitad
    assert (out["pos"] >= 500).sum() > 20


def test_bottomk_small_stratum_returns_all():
    smp = BottomKSampler(k=10, strata=["s"])
    smp.update(pd.DataFrame({"s": ["a"] * 3}))
    assert len(smp.result()) == 3


def test_context_window_centers_on_evidence():
    body = "x " * 2000 + "El senador criticó duramente al ministro. " + "y " * 2000
    frag, found = context_window(body, "criticó duramente al ministro", width=200)
    assert found
    assert "criticó duramente al ministro" in frag
    assert frag.startswith("…") and frag.endswith("…")


def test_context_window_finds_trimmed_or_quoted_evidence():
    body = "a " * 1500 + "Dijo que «el gobierno ha fracasado en seguridad» y se fue. " + "b " * 1500
    # la evidencia viene con otras comillas y con una frase extra al inicio
    ev = 'Según el texto: "el gobierno ha fracasado en seguridad"'
    frag, found = context_window(body, ev, width=300)
    assert found
    assert "el gobierno ha fracasado en seguridad" in frag


def test_context_window_fallback_to_start():
    frag, found = context_window("inicio del texto " * 10, "no está", width=20)
    assert not found
    assert frag == ("inicio del texto " * 10)[:20]


def test_context_window_handles_nan():
    frag, found = context_window(float("nan"), float("nan"))
    assert frag == "" and not found
