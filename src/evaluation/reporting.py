"""Report tables generated from results/metrics (markdown helpers implemented)."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT

README_START = "<!-- RESULTS:START -->"
README_END = "<!-- RESULTS:END -->"


def dataframe_to_markdown(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """Minimal GitHub markdown table (no ``tabulate`` dependency)."""
    def fmt(v):
        if isinstance(v, float):
            return "–" if pd.isna(v) else floatfmt.format(v)
        return str(v)

    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join(":---" if i == 0 else ":---:" for i in range(len(df.columns))) + " |"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body])


def build_ladder_table(cv_summary: pd.DataFrame, test_results: pd.DataFrame | None = None) -> pd.DataFrame:
    """README §7 table: ``Level, Model, CV PR-AUC (mean ± std), Test PR-AUC, Test F2,
    Event Recall, False Alarms/Week, Median Lead (bars)``. Owner: TV4."""
    rows=[]
    test={} if test_results is None else {r.get("model",r.get("key")):r for r in test_results.to_dict("records")}
    for item in cv_summary.to_dict("records"):
        model=item.get("model",item.get("key",item.get("index")))
        spec=next((s for s in __import__("src.models.ladder",fromlist=["LADDER"]).LADDER if s.key==model),None)
        tr=test.get(model,{})
        fmt=item.get("candle_pr_auc_fmt",item.get("candle_pr_auc_mean", "TBD"))
        rows.append({"Level":f"Cấp {spec.level}" if spec else "—","Model":model,"CV PR-AUC (Mean ± Std)":fmt,
            "Test PR-AUC":tr.get("candle_pr_auc","TBD"),"Test F2":tr.get("candle_f_beta","TBD"),
            "Event Recall":tr.get("event_event_recall","TBD"),"False Alarms/Week":tr.get("event_false_alarms_per_week","TBD"),
            "Median Lead (bars)":tr.get("event_median_lead_bars","TBD")})
    return pd.DataFrame(rows)


def update_readme_results(markdown_table: str, readme: Path = PROJECT_ROOT / "README.md") -> None:
    """Replace the block between the RESULTS markers in README.md."""
    text = readme.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        raise ValueError("README.md is missing the RESULTS markers")
    pattern = re.compile(re.escape(README_START) + r".*?" + re.escape(README_END), re.S)
    readme.write_text(pattern.sub(f"{README_START}\n{markdown_table}\n{README_END}", text), encoding="utf-8")
