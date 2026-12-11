import tempfile
from signed_cleavage.swarm.config import Config
from signed_cleavage.swarm.loop import should_stop, apply_proposed_config

def test_should_stop_plateau(tmp_path):
    from signed_cleavage.swarm.archive import Archive
    arc = Archive(tmp_path / "h.jsonl")
    cfg = Config(prompt_text="x")
    for i, s in enumerate([0.5, 0.501, 0.502, 0.503, 0.504]):
        arc.record(i, cfg, s, {})
    assert should_stop(arc, iteration=5, max_iter=80, target_score=0.85, budget_tokens=1_000_000) is True

def test_should_stop_max_iter(tmp_path):
    from signed_cleavage.swarm.archive import Archive
    arc = Archive(tmp_path / "h.jsonl")
    assert should_stop(arc, iteration=80, max_iter=80, target_score=0.85, budget_tokens=1_000_000) is True

def test_should_stop_target_reached(tmp_path):
    from signed_cleavage.swarm.archive import Archive
    arc = Archive(tmp_path / "h.jsonl")
    cfg = Config(prompt_text="x")
    arc.record(0, cfg, 0.86, {})
    assert should_stop(arc, iteration=1, max_iter=80, target_score=0.85, budget_tokens=1_000_000) is True

def test_apply_proposed_config_valid():
    current = Config(prompt_text="v1", few_shots=[], architecture="one_pass")
    proposed_json = '{"prompt_text": "v2", "few_shots": [], "architecture": "one_pass", "rubric_weights": {"F1_rel": 0.4, "Polarity_acc": 0.3, "F1_ent": 0.15, "Act_acc": 0.15}, "model": "gemini-2.5-flash"}'
    result = apply_proposed_config(current, proposed_json)
    assert result.prompt_text == "v2"

def test_apply_proposed_config_invalid_falls_back():
    current = Config(prompt_text="v1")
    result = apply_proposed_config(current, "esto no es json")
    assert result.prompt_text == "v1"  # fallback al actual
