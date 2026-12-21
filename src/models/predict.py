from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


class JobRolePredictor:
    """Inference wrapper around the saved champion scikit-learn Pipeline."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.pipeline = bundle["pipeline"]
        self.classes: list[str] = list(bundle["classes"])
        self.model_name: str = str(bundle.get("model_name", "unknown"))
        self.metrics: dict[str, Any] = dict(bundle.get("metrics", {}))

    @classmethod
    def from_file(cls, model_path: str | Path = "models/champion_pipeline.joblib") -> JobRolePredictor:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Champion model artifact not found at: {path.resolve()}")
        bundle = joblib.load(path)
        return cls(bundle)

    def predict_batch(self, items: list[dict[str, str]]) -> list[dict[str, Any]]:
        if not items:
            return []
        df = pd.DataFrame(
            [
                {
                    "title": str(item.get("title", "")),
                    "description_text": str(item.get("description_text", "")),
                }
                for item in items
            ]
        )
        proba_matrix = self.pipeline.predict_proba(df)
        results: list[dict[str, Any]] = []
        for probs in proba_matrix:
            best_idx = int(np.argmax(probs))
            prob_map = {
                label: round(float(score), 4)
                for label, score in sorted(
                    zip(self.classes, probs, strict=True),
                    key=lambda kv: kv[1],
                    reverse=True,
                )
            }
            results.append(
                {
                    "role_category": self.classes[best_idx],
                    "confidence": round(float(probs[best_idx]), 4),
                    "probabilities": prob_map,
                    "model_name": self.model_name,
                }
            )
        return results

    def predict_one(self, title: str, description_text: str) -> dict[str, Any]:
        return self.predict_batch([{"title": title, "description_text": description_text}])[0]

