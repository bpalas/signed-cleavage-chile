from __future__ import annotations
import json
from dataclasses import asdict
from pathlib import Path

from signed_cleavage.swarm.config import Config


class Archive:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._history: list[dict] = []

    def record(self, iteration: int, config: Config, score: float, metrics: dict) -> None:
        entry = {
            "iteration": iteration,
            "score": score,
            "metrics": metrics,
            "config": asdict(config),
        }
        self._history.append(entry)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def best(self) -> tuple[Config, float]:
        if not self._history:
            raise RuntimeError("Archive is empty — cannot retrieve best config.")
        best = max(self._history, key=lambda e: e["score"])
        return Config(**best["config"]), best["score"]

    def is_plateau(self, window: int = 5, min_delta: float = 0.005) -> bool:
        if len(self._history) < window:
            return False
        recent = [e["score"] for e in self._history[-window:]]
        slope = (recent[-1] - recent[0]) / (window - 1)
        return abs(slope) < min_delta

    def total_tokens(self) -> int:
        return sum(e.get("metrics", {}).get("tokens", 0) for e in self._history)
