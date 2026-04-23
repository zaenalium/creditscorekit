"""
Report generation for credit scoring model evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from creditscorekit.evaluation.gains_table import gains_table
from creditscorekit.evaluation.metrics import perf_eva


def generate_report(
    label: pl.Series | np.ndarray,
    pred: pl.Series | np.ndarray,
    score: pl.Series | np.ndarray | None = None,
    df: pl.LazyFrame | pl.DataFrame | None = None,
    score_col: str | None = None,
    label_col: str | None = None,
    output_path: str = "report",
    formats: list[Literal["html", "excel"]] | None = None,
    title: str = "Credit Scorecard Report",
) -> dict:
    """
    Generate evaluation report in HTML and/or Excel format.

    Args:
        label: Binary target (0/1).
        pred: Predicted probabilities.
        score: Optional score values for gains table.
        df: Optional LazyFrame/DataFrame for gains table computation.
        score_col: Column name for scores in df.
        label_col: Column name for labels in df.
        output_path: Base path for output files (without extension).
        formats: Output formats to generate. Defaults to ["html", "excel"].
        title: Report title.

    Returns:
        dict with keys:
            - metrics: dict from perf_eva()
            - gains: pl.DataFrame from gains_table() or None
            - files: list of generated file paths
    """
    if formats is None:
        formats = ["html", "excel"]

    if isinstance(label, pl.Series):
        label = label.to_numpy()
    if isinstance(pred, pl.Series):
        pred = pred.to_numpy()
    if isinstance(score, pl.Series):
        score = score.to_numpy()

    label = np.asarray(label)
    pred = np.asarray(pred)

    metrics = perf_eva(label, pred, title=title, plot=False)

    gains = None
    if df is not None and score_col is not None and label_col is not None:
        gains = gains_table(df, score_col, label_col)

    files = []

    if "excel" in formats:
        excel_path = f"{output_path}.xlsx"
        _write_excel(metrics, gains, excel_path, title)
        files.append(excel_path)

    if "html" in formats:
        html_path = f"{output_path}.html"
        _write_html(metrics, gains, html_path, title)
        files.append(html_path)

    return {"metrics": metrics, "gains": gains, "files": files}


def _write_excel(metrics: dict, gains: pl.DataFrame | None, path: str, title: str) -> None:
    """Write report to Excel using openpyxl."""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    wb = Workbook()

    ws = wb.active
    ws.title = "Summary"

    header_font = Font(bold=True, size=14)
    ws.append([title])
    ws["A1"].font = header_font

    ws.append([])
    ws.append(["Metric", "Value"])
    ws["A3"].font = Font(bold=True)
    ws["B3"].font = Font(bold=True)

    ws.append(["KS", round(metrics["ks"], 4)])
    ws.append(["AUC", round(metrics["auc"], 4)])
    ws.append(["Gini", round(metrics["gini"], 4)])

    roc_df = metrics.get("roc_df", {})
    if roc_df:
        ws_roc = wb.create_sheet("ROC")
        ws_roc.append(["FPR", "TPR", "Threshold"])
        for fpr, tpr, thr in zip(roc_df["fpr"], roc_df["tpr"], roc_df["thresholds"], strict=False):
            ws_roc.append([round(fpr, 6), round(tpr, 6), round(thr, 6)])

    if gains is not None:
        ws_gains = wb.create_sheet("Gains Table")
        cols = gains.columns
        ws_gains.append(cols)
        for row in gains.iter_rows():
            ws_gains.append(list(row))

    wb.save(path)


def _write_html(metrics: dict, gains: pl.DataFrame | None, path: str, title: str) -> None:
    """Write report to HTML using jinja2."""
    from jinja2 import Template

    template = Template(_HTML_TEMPLATE)
    html = template.render(
        title=title,
        ks=round(metrics["ks"], 4),
        auc=round(metrics["auc"], 4),
        gini=round(metrics["gini"], 4),
        roc_fpr=metrics.get("roc_df", {}).get("fpr", []),
        roc_tpr=metrics.get("roc_df", {}).get("tpr", []),
        gains=gains,
    )

    Path(path).write_text(html, encoding="utf-8")


_HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
    <title>{{ title }}</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; }
        h1 { color: #2c3e50; }
        table { border-collapse: collapse; margin: 20px 0; }
        th, td { border: 1px solid #ddd; padding: 8px 12px; text-align: right; }
        th { background-color: #3498db; color: white; }
        tr:nth-child(even) { background-color: #f2f2f2; }
        .metric-card { display: inline-block; margin: 10px 20px; padding: 20px;
                       border: 1px solid #ddd; border-radius: 8px; text-align: center; }
        .metric-value { font-size: 2em; font-weight: bold; color: #2c3e50; }
        .metric-label { font-size: 0.9em; color: #7f8c8d; }
    </style>
</head>
<body>
    <h1>{{ title }}</h1>
    <div>
        <div class="metric-card">
            <div class="metric-value">{{ ks }}</div>
            <div class="metric-label">KS Statistic</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{{ auc }}</div>
            <div class="metric-label">AUC</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{{ gini }}</div>
            <div class="metric-label">Gini</div>
        </div>
    </div>
    {% if gains is not none %}
    <h2>Gains Table</h2>
    <table>
        <tr>
            {% for col in gains.columns %}<th>{{ col }}</th>{% endfor %}
        </tr>
        {% for row in gains.iter_rows() %}
        <tr>
            {% for val in row %}<td>{{ val }}</td>{% endfor %}
        </tr>
        {% endfor %}
    </table>
    {% endif %}
</body>
</html>
"""
