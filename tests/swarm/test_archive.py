import json
from pathlib import Path
import tempfile
from signed_cleavage.swarm.archive import Archive
from signed_cleavage.swarm.config import Config


def test_archive_record_and_best():
    with tempfile.TemporaryDirectory() as tmpdir:
        arc = Archive(Path(tmpdir) / "history.jsonl")
        c1 = Config(prompt_text="v1")
        c2 = Config(prompt_text="v2")
        arc.record(0, c1, 0.4, {"F1_rel": 0.4})
        arc.record(1, c2, 0.7, {"F1_rel": 0.7})
        best_cfg, best_score = arc.best()
        assert best_score == 0.7
        assert best_cfg.prompt_text == "v2"


def test_archive_persists_to_disk():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "history.jsonl"
        arc = Archive(path)
        arc.record(0, Config(prompt_text="x"), 0.5, {})
        lines = path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["score"] == 0.5
        assert entry["iteration"] == 0


def test_archive_plateau_detection():
    with tempfile.TemporaryDirectory() as tmpdir:
        arc = Archive(Path(tmpdir) / "h.jsonl")
        cfg = Config(prompt_text="x")
        for i, s in enumerate([0.5, 0.51, 0.511, 0.512, 0.513]):
            arc.record(i, cfg, s, {})
        assert arc.is_plateau(window=5, min_delta=0.005) is True


def test_archive_no_plateau_when_improving():
    with tempfile.TemporaryDirectory() as tmpdir:
        arc = Archive(Path(tmpdir) / "h.jsonl")
        cfg = Config(prompt_text="x")
        for i, s in enumerate([0.5, 0.55, 0.60, 0.65, 0.70]):
            arc.record(i, cfg, s, {})
        assert arc.is_plateau(window=5, min_delta=0.005) is False
