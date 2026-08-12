from __future__ import annotations

import html
import json
import math
import re
import shutil
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "January2015toNovember2025.csv"
PROCESSED = ROOT / "data" / "processed"
CHARTS = ROOT / "assets" / "charts"
REPORT_ASSETS = ROOT / "nlp_report" / "assets"


HAZARD_RULES = {
    "Falls": [
        "fell",
        "fall",
        "ladder",
        "scaffold",
        "roof",
        "slip",
        "trip",
        "stair",
        "elevated",
        "platform",
    ],
    "Struck by": [
        "struck",
        "hit by",
        "hit him",
        "hit her",
        "falling object",
        "dropped",
        "forklift struck",
        "crane",
        "swinging",
    ],
    "Caught in / between": [
        "caught",
        "crushed",
        "pinched",
        "compressed",
        "between",
        "entangled",
        "conveyor",
        "machine guard",
        "amputat",
    ],
    "Burns / fire": [
        "burn",
        "fire",
        "explod",
        "ignition",
        "torch",
        "hot",
        "steam",
        "welding",
        "arc flash",
    ],
    "Vehicle / transport": [
        "vehicle",
        "truck",
        "forklift",
        "trailer",
        "backing",
        "roadway",
        "collision",
        "rollover",
        "tractor",
    ],
    "Chemical / exposure": [
        "chemical",
        "inhal",
        "exposure",
        "acid",
        "chlorine",
        "carbon monoxide",
        "toxic",
        "respiratory",
        "fumes",
    ],
    "Overexertion / strain": [
        "lifting",
        "strain",
        "overexert",
        "pulling",
        "pushing",
        "twisted",
        "sprain",
        "back",
    ],
}


OFFICIAL_EVENT_RULES = {
    "Falls": ["fall", "slip", "trip"],
    "Struck by": ["struck", "hit by", "contact with objects"],
    "Caught in / between": ["caught", "compressed", "pinched", "amputation"],
    "Burns / fire": ["fire", "explosion", "ignition", "burn", "thermal"],
    "Vehicle / transport": ["vehicle", "transportation", "roadway"],
    "Chemical / exposure": ["exposure", "chemical", "inhalation", "oxygen"],
    "Overexertion / strain": ["overexertion", "bodily reaction"],
}


SECTOR_MAP = {
    "11": "Agriculture",
    "21": "Mining",
    "22": "Utilities",
    "23": "Construction",
    "31": "Manufacturing",
    "32": "Manufacturing",
    "33": "Manufacturing",
    "42": "Wholesale",
    "44": "Retail",
    "45": "Retail",
    "48": "Transportation",
    "49": "Transportation",
    "51": "Information",
    "52": "Finance",
    "53": "Real estate",
    "54": "Professional services",
    "55": "Management",
    "56": "Administrative services",
    "61": "Education",
    "62": "Healthcare",
    "71": "Arts / entertainment",
    "72": "Accommodation / food",
    "81": "Other services",
    "92": "Public administration",
}


def normalize_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").lower()).strip()


def classify_narrative(text: str) -> str:
    scores = {}
    for family, keywords in HAZARD_RULES.items():
        score = 0
        for keyword in keywords:
            if keyword in text:
                score += 2 if " " in keyword else 1
        scores[family] = score
    best_family, best_score = max(scores.items(), key=lambda item: item[1])
    return best_family if best_score > 0 else "Other / unclear"


def classify_official_event(event_title: str) -> str:
    event = normalize_text(event_title)
    for family, keywords in OFFICIAL_EVENT_RULES.items():
        if any(keyword in event for keyword in keywords):
            return family
    return "Other / unclear"


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def money(value: float) -> str:
    return f"${value:,.0f}"


def bar_svg(rows: pd.DataFrame, label_col: str, value_col: str, title: str, filename: str, color: str) -> None:
    rows = rows.copy().head(8)
    width, height = 980, 460
    left, right, top, bottom = 260, 70, 78, 54
    plot_w = width - left - right
    row_h = (height - top - bottom) / len(rows)
    max_v = max(float(rows[value_col].max()), 1)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="28" y="42" font-family="Inter, Arial" font-size="24" font-weight="800" fill="#101828">{html.escape(title)}</text>',
    ]
    for i, row in rows.reset_index(drop=True).iterrows():
        y = top + i * row_h
        label = str(row[label_col])
        value = float(row[value_col])
        bar_w = plot_w * value / max_v
        parts.append(f'<text x="28" y="{y + 24:.1f}" font-family="Inter, Arial" font-size="16" font-weight="700" fill="#344054">{html.escape(label)}</text>')
        parts.append(f'<rect x="{left}" y="{y + 5:.1f}" width="{plot_w}" height="26" rx="13" fill="#edf2f7"/>')
        parts.append(f'<rect x="{left}" y="{y + 5:.1f}" width="{bar_w:.1f}" height="26" rx="13" fill="{color}"/>')
        parts.append(f'<text x="{left + bar_w + 10:.1f}" y="{y + 24:.1f}" font-family="Inter, Arial" font-size="15" font-weight="800" fill="#101828">{value:,.0f}</text>')
    parts.append("</svg>")
    (CHARTS / filename).write_text("\n".join(parts), encoding="utf-8")


def rate_svg(rows: pd.DataFrame, label_col: str, value_col: str, title: str, filename: str, color: str) -> None:
    rows = rows.copy().head(8)
    width, height = 980, 460
    left, right, top, bottom = 270, 80, 78, 54
    plot_w = width - left - right
    row_h = (height - top - bottom) / len(rows)
    max_v = max(float(rows[value_col].max()), 0.01)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="28" y="42" font-family="Inter, Arial" font-size="24" font-weight="800" fill="#101828">{html.escape(title)}</text>',
    ]
    for i, row in rows.reset_index(drop=True).iterrows():
        y = top + i * row_h
        label = str(row[label_col])
        value = float(row[value_col])
        bar_w = plot_w * value / max_v
        parts.append(f'<text x="28" y="{y + 24:.1f}" font-family="Inter, Arial" font-size="16" font-weight="700" fill="#344054">{html.escape(label)}</text>')
        parts.append(f'<rect x="{left}" y="{y + 5:.1f}" width="{plot_w}" height="26" rx="13" fill="#edf2f7"/>')
        parts.append(f'<rect x="{left}" y="{y + 5:.1f}" width="{bar_w:.1f}" height="26" rx="13" fill="{color}"/>')
        parts.append(f'<text x="{left + bar_w + 10:.1f}" y="{y + 24:.1f}" font-family="Inter, Arial" font-size="15" font-weight="800" fill="#101828">{pct(value)}</text>')
    parts.append("</svg>")
    (CHARTS / filename).write_text("\n".join(parts), encoding="utf-8")


def build_keyword_table(df: pd.DataFrame) -> pd.DataFrame:
    stopwords = {
        "the", "and", "was", "were", "with", "from", "that", "this", "when", "while", "after",
        "employee", "worker", "he", "she", "his", "her", "into", "onto", "using", "received",
        "hospital", "transported", "right", "left", "area", "work", "working", "had", "for",
    }
    records = []
    for family, group in df.groupby("nlp_hazard_family"):
        if family == "Other / unclear":
            continue
        words = Counter()
        for text in group["narrative_clean"].head(6000):
            words.update(w for w in re.findall(r"[a-z][a-z]{3,}", text) if w not in stopwords)
        top = ", ".join(word for word, _ in words.most_common(8))
        records.append({"hazard_family": family, "top_terms": top})
    return pd.DataFrame(records).sort_values("hazard_family")


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)
    REPORT_ASSETS.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_FILE, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df["event_date"] = pd.to_datetime(df["EventDate"], errors="coerce")
    df["narrative_clean"] = df["Final Narrative"].fillna("").map(normalize_text)
    df["nlp_hazard_family"] = df["narrative_clean"].map(classify_narrative)
    df["official_event_family"] = df["EventTitle"].fillna("").map(classify_official_event)
    df["sector"] = df["Primary NAICS"].fillna("").astype(str).str[:2].map(SECTOR_MAP).fillna("Other / unknown")
    df["injury_count"] = df[["Hospitalized", "Amputation", "Loss of Eye"]].fillna(0).sum(axis=1)
    df["has_amputation"] = df["Amputation"].fillna(0) > 0
    df["has_hospitalization"] = df["Hospitalized"].fillna(0) > 0

    covered = df[df["nlp_hazard_family"] != "Other / unclear"].copy()
    comparable = covered[covered["official_event_family"] != "Other / unclear"].copy()
    comparable["nlp_matches_official"] = comparable["nlp_hazard_family"] == comparable["official_event_family"]

    hazard_summary = (
        df.groupby("nlp_hazard_family", dropna=False)
        .agg(
            incidents=("ID", "count"),
            hospitalizations=("Hospitalized", "sum"),
            amputations=("Amputation", "sum"),
            eye_losses=("Loss of Eye", "sum"),
        )
        .reset_index()
        .sort_values("incidents", ascending=False)
    )
    hazard_summary["incident_share"] = hazard_summary["incidents"] / len(df)
    hazard_summary["amputation_rate"] = hazard_summary["amputations"] / hazard_summary["incidents"]

    sector_summary = (
        df.groupby("sector")
        .agg(incidents=("ID", "count"), amputations=("Amputation", "sum"))
        .reset_index()
        .sort_values("incidents", ascending=False)
    )
    sector_summary["amputation_rate"] = sector_summary["amputations"] / sector_summary["incidents"]

    state_summary = (
        df.groupby("State")
        .agg(incidents=("ID", "count"), amputations=("Amputation", "sum"))
        .reset_index()
        .sort_values("incidents", ascending=False)
        .head(10)
    )

    high_amputation_hazards = hazard_summary[hazard_summary["incidents"] >= 500].sort_values("amputation_rate", ascending=False)
    keyword_table = build_keyword_table(df)

    examples = (
        df[df["nlp_hazard_family"].isin(["Caught in / between", "Falls", "Burns / fire", "Vehicle / transport"])]
        .sort_values(["nlp_hazard_family", "event_date"])
        .groupby("nlp_hazard_family")
        .head(1)[["nlp_hazard_family", "EventTitle", "NatureTitle", "Final Narrative"]]
        .copy()
    )
    examples["Final Narrative"] = examples["Final Narrative"].map(lambda x: textwrap.shorten(str(x).replace("\n", " "), width=230, placeholder="..."))

    summary = {
        "records": int(len(df)),
        "date_min": str(df["event_date"].min().date()),
        "date_max": str(df["event_date"].max().date()),
        "narratives_with_text": int((df["narrative_clean"].str.len() > 0).sum()),
        "nlp_coverage": float(len(covered) / len(df)),
        "official_comparison_records": int(len(comparable)),
        "agreement_rate": float(comparable["nlp_matches_official"].mean()),
        "hospitalizations": int(df["Hospitalized"].fillna(0).sum()),
        "amputations": int(df["Amputation"].fillna(0).sum()),
        "eye_losses": int(df["Loss of Eye"].fillna(0).sum()),
        "top_hazard": str(hazard_summary.iloc[0]["nlp_hazard_family"]),
        "top_hazard_incidents": int(hazard_summary.iloc[0]["incidents"]),
        "highest_amputation_hazard": str(high_amputation_hazards.iloc[0]["nlp_hazard_family"]),
        "highest_amputation_rate": float(high_amputation_hazards.iloc[0]["amputation_rate"]),
    }

    export_cols = [
        "ID", "event_date", "Employer", "City", "State", "Primary NAICS", "sector",
        "Hospitalized", "Amputation", "Loss of Eye", "Final Narrative", "EventTitle",
        "NatureTitle", "SourceTitle", "nlp_hazard_family", "official_event_family",
    ]
    df[export_cols].to_csv(PROCESSED / "osha_nlp_tagged_incidents.csv", index=False)
    hazard_summary.to_csv(PROCESSED / "hazard_summary.csv", index=False)
    sector_summary.to_csv(PROCESSED / "sector_summary.csv", index=False)
    state_summary.to_csv(PROCESSED / "state_summary.csv", index=False)
    high_amputation_hazards.to_csv(PROCESSED / "high_amputation_hazards.csv", index=False)
    keyword_table.to_csv(PROCESSED / "hazard_keywords.csv", index=False)
    examples.to_csv(PROCESSED / "narrative_examples.csv", index=False)
    (PROCESSED / "executive_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    bar_svg(hazard_summary, "nlp_hazard_family", "incidents", "Narratives tagged by hazard family", "hazard_volume.svg", "#2563eb")
    rate_svg(high_amputation_hazards, "nlp_hazard_family", "amputation_rate", "Amputation rate by text-tagged hazard", "amputation_risk.svg", "#f97316")
    bar_svg(sector_summary, "sector", "incidents", "Severe injury narratives by sector", "sector_volume.svg", "#14b8a6")
    bar_svg(state_summary, "State", "incidents", "Top states in the OSHA severe injury sample", "state_volume.svg", "#7c3aed")

    for chart in CHARTS.glob("*.svg"):
        shutil.copy2(chart, REPORT_ASSETS / chart.name)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
