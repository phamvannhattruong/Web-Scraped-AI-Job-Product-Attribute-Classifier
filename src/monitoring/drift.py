from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.utils.config import load_config, setup_logging

logger = logging.getLogger(__name__)


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current numeric arrays."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(ref, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_categorical_tvd(ref_series: pd.Series, cur_series: pd.Series) -> dict[str, Any]:
    """Compute Total Variation Distance (TVD) between categorical distributions."""
    ref_dist = ref_series.fillna("missing").astype(str).value_counts(normalize=True)
    cur_dist = cur_series.fillna("missing").astype(str).value_counts(normalize=True)
    all_keys = sorted(set(ref_dist.index) | set(cur_dist.index))

    tvd = 0.5 * sum(abs(float(ref_dist.get(k, 0.0)) - float(cur_dist.get(k, 0.0))) for k in all_keys)
    return {
        "tvd": round(float(tvd), 4),
        "drifted": bool(tvd >= 0.15),
        "reference_distribution": {k: round(float(ref_dist.get(k, 0.0)), 4) for k in all_keys},
        "current_distribution": {k: round(float(cur_dist.get(k, 0.0)), 4) for k in all_keys},
    }


def compute_oov_rate(ref_texts: pd.Series, cur_texts: pd.Series) -> float:
    """Compute Out-Of-Vocabulary (OOV) token rate in current texts relative to reference corpus."""
    token_re = re.compile(r"[a-zA-Z]{2,}")
    ref_vocab: set[str] = set()
    for text in ref_texts.fillna("").astype(str):
        ref_vocab.update(token_re.findall(text.lower()))

    cur_tokens: list[str] = []
    for text in cur_texts.fillna("").astype(str):
        cur_tokens.extend(token_re.findall(text.lower()))

    if not cur_tokens:
        return 0.0
    oov_count = sum(1 for tok in cur_tokens if tok not in ref_vocab)
    return round(float(oov_count / len(cur_tokens)), 4)


def evaluate_drift(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> dict[str, Any]:
    """Run numeric, categorical, and vocabulary drift checks."""
    numeric_checks: dict[str, Any] = {}
    for col in ["text_length", "word_count"]:
        if col in reference_df.columns and col in current_df.columns:
            ref_vals = reference_df[col].dropna().to_numpy(dtype=np.float64)
            cur_vals = current_df[col].dropna().to_numpy(dtype=np.float64)
            ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)
            psi = compute_psi(ref_vals, cur_vals)
            numeric_checks[col] = {
                "ks_statistic": round(float(ks_stat), 4),
                "ks_p_value": round(float(ks_p), 4),
                "psi": round(float(psi), 4),
                "drifted": bool(psi >= 0.2 or (ks_p < 0.01 and ks_stat >= 0.15)),
            }

    categorical_checks: dict[str, Any] = {}
    for col in ["role_category", "work_mode"]:
        if col in reference_df.columns and col in current_df.columns:
            categorical_checks[col] = compute_categorical_tvd(reference_df[col], current_df[col])

    oov_title = (
        compute_oov_rate(reference_df["title"], current_df["title"])
        if "title" in reference_df.columns and "title" in current_df.columns
        else 0.0
    )
    oov_desc = (
        compute_oov_rate(reference_df["description_text"], current_df["description_text"])
        if "description_text" in reference_df.columns and "description_text" in current_df.columns
        else 0.0
    )
    vocab_drift = {
        "title_oov_rate": oov_title,
        "description_oov_rate": oov_desc,
        "drifted": bool(oov_title >= 0.35 or oov_desc >= 0.25),
    }

    any_drift = (
        any(v["drifted"] for v in numeric_checks.values())
        or any(v["drifted"] for v in categorical_checks.values())
        or vocab_drift["drifted"]
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "drift_detected": bool(any_drift),
        "retrain_recommended": bool(any_drift),
        "numeric_drift": numeric_checks,
        "categorical_drift": categorical_checks,
        "vocabulary_drift": vocab_drift,
    }


def render_html_report(report: dict[str, Any]) -> str:
    """Render a clean, standalone HTML drift monitoring report."""
    badge_color = "#dc2626" if report["drift_detected"] else "#16a34a"
    badge_text = "DRIFT DETECTED — RETRAIN RECOMMENDED" if report["drift_detected"] else "HEALTHY — NO SIGNIFICANT DRIFT"

    num_rows = "".join(
        f"<tr><td>{col}</td><td>{m['ks_statistic']}</td><td>{m['ks_p_value']}</td>"
        f"<td>{m['psi']}</td><td>{'DRIFT' if m['drifted'] else 'OK'}</td></tr>"
        for col, m in report["numeric_drift"].items()
    )
    cat_rows = "".join(
        f"<tr><td>{col}</td><td>{m['tvd']}</td><td>{'DRIFT' if m['drifted'] else 'OK'}</td></tr>"
        for col, m in report["categorical_drift"].items()
    )
    vocab = report["vocabulary_drift"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Job Attribute Classifier — Drift Monitoring Report</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 900px; color: #1f2937; }}
    .badge {{ display: inline-block; padding: 0.4rem 0.9rem; border-radius: 6px; color: #fff; font-weight: 600; background: {badge_color}; }}
    table {{ width: 100%; border-collapse: collapse; margin: 1rem 0 2rem; }}
    th, td {{ border: 1px solid #e5e7eb; padding: 0.6rem 0.8rem; text-align: left; }}
    th {{ background: #f9fafb; }}
    .meta {{ color: #6b7280; font-size: 0.9rem; }}
  </style>
</head>
<body>
  <h1>Data &amp; Vocabulary Drift Report</h1>
  <p class="meta">Generated at: {report['generated_at']} | Reference rows: {report['reference_rows']} | Current rows: {report['current_rows']}</p>
  <p><span class="badge">{badge_text}</span></p>

  <h2>1. Numeric Feature Drift (KS-Test &amp; PSI)</h2>
  <table>
    <thead><tr><th>Feature</th><th>KS Stat</th><th>p-value</th><th>PSI</th><th>Status</th></tr></thead>
    <tbody>{num_rows}</tbody>
  </table>

  <h2>2. Categorical / Target Drift (Total Variation Distance)</h2>
  <table>
    <thead><tr><th>Feature</th><th>TVD</th><th>Status</th></tr></thead>
    <tbody>{cat_rows}</tbody>
  </table>

  <h2>3. NLP Vocabulary (OOV) Drift</h2>
  <table>
    <thead><tr><th>Metric</th><th>Value</th><th>Status</th></tr></thead>
    <tbody>
      <tr><td>Title OOV Rate</td><td>{vocab['title_oov_rate']}</td><td rowspan="2">{'DRIFT' if vocab['drifted'] else 'OK'}</td></tr>
      <tr><td>Description OOV Rate</td><td>{vocab['description_oov_rate']}</td></tr>
    </tbody>
  </table>
</body>
</html>
"""


def run_drift_monitoring(
    config_path: str | Path = "configs/config.yaml",
    current_path: str | Path | None = None,
    output_dir: str | Path = "monitoring/reports",
) -> dict[str, Any]:
    """Compare reference dataset against current dataset and write JSON + HTML drift reports."""
    config = load_config(config_path)
    prep_cfg = config["preprocessing"]

    ref_file = Path(prep_cfg.get("reference_dir", "data/reference")) / "reference_data.parquet"
    cur_file = (
        Path(current_path)
        if current_path is not None
        else Path(prep_cfg.get("processed_dir", "data/processed")) / "test.parquet"
    )

    if not ref_file.exists():
        raise FileNotFoundError(f"Reference dataset not found: {ref_file}")
    if not cur_file.exists():
        raise FileNotFoundError(f"Current dataset not found: {cur_file}")

    ref_df = pd.read_parquet(ref_file)
    cur_df = pd.read_parquet(cur_file)

    report = evaluate_drift(ref_df, cur_df)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "drift_report.json"
    html_path = out_dir / "drift_report.html"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    html_path.write_text(render_html_report(report), encoding="utf-8")

    logger.info(
        "Drift report generated (drift_detected=%s) -> %s, %s",
        report["drift_detected"],
        json_path,
        html_path,
    )
    return report


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Run data & vocabulary drift monitoring.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--current", type=str, default=None, help="Path to current Parquet dataset.")
    parser.add_argument("--output-dir", type=str, default="monitoring/reports", help="Output directory for reports.")
    args = parser.parse_args()
    run_drift_monitoring(args.config, current_path=args.current, output_dir=args.output_dir)


if __name__ == "__main__":
    main()

