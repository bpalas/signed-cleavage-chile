import json
from unittest.mock import patch, MagicMock
from signed_cleavage.swarm.extractor import parse_llm_output, build_prompt
from signed_cleavage.swarm.config import Config

VALID_JSON = json.dumps({
    "entities": [{"name": "Gabriel Boric", "type": "roster_actor"}],
    "relations": [{
        "from_entity": "Gabriel Boric",
        "to_entity": "el gobierno",
        "act_type": "endorses",
        "polarity": "positive",
        "issue": "government_management",
        "evidence_quote": "Boric apoyó la medida",
    }]
})

def test_parse_valid_json():
    result = parse_llm_output(VALID_JSON)
    assert len(result["entities"]) == 1
    assert len(result["relations"]) == 1
    assert result["relations"][0]["act_type"] == "endorses"

def test_parse_json_in_markdown():
    """Gemini a veces envuelve el JSON en ```json ... ```"""
    wrapped = f"```json\n{VALID_JSON}\n```"
    result = parse_llm_output(wrapped)
    assert len(result["entities"]) == 1

def test_parse_invalid_returns_empty():
    result = parse_llm_output("esto no es JSON válido")
    assert result == {"entities": [], "relations": []}

def test_build_prompt_one_pass():
    cfg = Config(prompt_text="Extrae relaciones.", few_shots=[])
    prompt = build_prompt(cfg, body="Noticia de prueba.", union={}, few_shot_examples=[])
    assert "Noticia de prueba." in prompt
    assert "Extrae relaciones." in prompt

def test_build_prompt_given_entities():
    cfg = Config(prompt_text="Extrae relaciones.", architecture="given_entities")
    union = {"U1": {"type": "roster_actor", "canonical_names": ["Boric"], "surfaces": ["Boric"]}}
    prompt = build_prompt(cfg, body="Noticia.", union=union, few_shot_examples=[])
    assert "U1" in prompt
    assert "Boric" in prompt
