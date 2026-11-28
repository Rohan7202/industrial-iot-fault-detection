"""Derived views over the raw experiment cells (curves, rankings, summaries)."""

from __future__ import annotations

from typing import Any

from ..config import MODEL_KEYS, MODEL_LABELS, NOISE_LEVELS, ROBUSTNESS_TEST_LEVELS

METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")


def _cells(results: dict[str, Any], arm: str) -> list[dict]:
    return [c for c in results.get("cells", []) if c["arm"] == arm]


def curves(results: dict[str, Any]) -> dict[str, Any]:
    """Per-model series for Recharts: one row per sigma, one key per metric."""
    matched = _cells(results, "matched")
    robustness = _cells(results, "robustness")

    series = []
    for model_key in MODEL_KEYS:
        rows = []
        for sigma in NOISE_LEVELS:
            cell = next(
                (c for c in matched if c["model"] == model_key and c["test_sigma"] == sigma),
                None,
            )
            if cell:
                rows.append(
                    {
                        "sigma": sigma,
                        "sigma_label": f"σ={sigma:g}",
                        **{m: round(cell[m], 4) for m in METRICS},
                    }
                )
        series.append(
            {
                "model": model_key,
                "model_label": MODEL_LABELS[model_key],
                "metrics": rows,
            }
        )

    robustness_series = []
    for model_key in MODEL_KEYS:
        rows = []
        clean = next(
            (c for c in matched if c["model"] == model_key and c["test_sigma"] == 0.0),
            None,
        )
        if clean:
            rows.append(
                {
                    "sigma": 0.0,
                    "sigma_label": "σ=0",
                    **{m: round(clean[m], 4) for m in METRICS},
                }
            )
        for sigma in ROBUSTNESS_TEST_LEVELS:
            cell = next(
                (c for c in robustness if c["model"] == model_key and c["test_sigma"] == sigma),
                None,
            )
            if cell:
                rows.append(
                    {
                        "sigma": sigma,
                        "sigma_label": f"σ={sigma:g}",
                        **{m: round(cell[m], 4) for m in METRICS},
                    }
                )
        robustness_series.append(
            {
                "model": model_key,
                "model_label": MODEL_LABELS[model_key],
                "metrics": rows,
            }
        )

    return {
        "matched": series,
        "robustness": robustness_series,
        "metrics": list(METRICS),
        "noise_levels": list(NOISE_LEVELS),
    }


def leaderboard(results: dict[str, Any]) -> dict[str, Any]:
    """Best model per noise level, by macro-averaged rank across all metrics."""
    matched = _cells(results, "matched")
    per_sigma = []
    for sigma in NOISE_LEVELS:
        rows = [c for c in matched if c["test_sigma"] == sigma]
        ranked = sorted(rows, key=lambda c: -c["f1"])
        per_sigma.append(
            {
                "sigma": sigma,
                "rows": [
                    {
                        "model": r["model"],
                        "model_label": r["model_label"],
                        "rank": i + 1,
                        **{m: round(r[m], 4) for m in METRICS},
                        "fit_seconds": r["fit_seconds"],
                    }
                    for i, r in enumerate(ranked)
                ],
            }
        )

    # Mean F1 across the four noise levels, per model.
    overall = []
    for model_key in MODEL_KEYS:
        vals = [c for c in matched if c["model"] == model_key]
        if not vals:
            continue
        overall.append(
            {
                "model": model_key,
                "model_label": MODEL_LABELS[model_key],
                "mean_f1": round(sum(v["f1"] for v in vals) / len(vals), 4),
                "mean_accuracy": round(sum(v["accuracy"] for v in vals) / len(vals), 4),
                "mean_roc_auc": round(sum(v["roc_auc"] for v in vals) / len(vals), 4),
            }
        )
    overall.sort(key=lambda r: -r["mean_f1"])

    return {"per_sigma": per_sigma, "overall": overall}


def degradation(results: dict[str, Any]) -> list[dict]:
    """Accuracy/F1 drop from clean to sigma = 0.3, per model (Arm A)."""
    matched = _cells(results, "matched")
    out = []
    for model_key in MODEL_KEYS:
        clean = next(
            (c for c in matched if c["model"] == model_key and c["test_sigma"] == 0.0), None
        )
        worst = next(
            (c for c in matched if c["model"] == model_key and c["test_sigma"] == 0.3), None
        )
        if clean and worst:
            out.append(
                {
                    "model": model_key,
                    "model_label": MODEL_LABELS[model_key],
                    "accuracy_drop": round(clean["accuracy"] - worst["accuracy"], 4),
                    "f1_drop": round(clean["f1"] - worst["f1"], 4),
                    "roc_auc_drop": round(clean["roc_auc"] - worst["roc_auc"], 4),
                }
            )
    out.sort(key=lambda r: r["accuracy_drop"])
    return out
