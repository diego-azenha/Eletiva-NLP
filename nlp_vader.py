from __future__ import annotations
import argparse, json, re, os, math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from dateutil import tz
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# --- NOVO: VADER ---
# pip install vaderSentiment
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

LEX_NAME = "VADER"     # aparece nos títulos
LEX_TAG  = "vader"     # usado nos nomes de arquivo

# ------------------------- Configurações-padrão ------------------------- #
BASE_DIR = Path(__file__).resolve().parent

DEFAULT_IN_PATH = BASE_DIR / "republican_texts.jsonl"
DEFAULT_ANEW_PATH = BASE_DIR / "anew.csv"     # mantido só para compatibilidade de CLI (não é usado)
DEFAULT_OUT_DIR = BASE_DIR / "out"
DEFAULT_FREQ = "W"  # D=diário, W=semanal, M=mensal

# Mantidos, mas não utilizados pelo VADER (compatibilidade)
VALENCE_POS_THR = 6.0
VALENCE_NEG_THR = 4.0
MAX_VALENCE_SD = 2.0
DROP_NEUTRAL_WINDOW = 0.25

# ------------------------- Leitura do JSONL do Reddit ------------------------- #
def parse_epoch(ts) -> pd.Timestamp | None:
    try:
        ts = float(ts)
    except Exception:
        return None
    if ts > 1e11:  # ms
        ts = ts / 1000.0
    return pd.to_datetime(ts, unit="s", utc=True)

def load_reddit_jsonl(path: str) -> pd.DataFrame:
    rows = []
    text_keys = ["body","text","selftext","title","content","comment"]
    time_keys = ["created_utc","created","createdAt","created_at","timestamp","time"]
    id_keys   = ["comment_id","id"]
    sid_keys  = ["submission_id","link_id","post_id","linkid"]
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                j = json.loads(line)
            except Exception:
                continue
            body = next((j.get(k) for k in text_keys if j.get(k)), "")
            raw_ts = next((j.get(k) for k in time_keys if k in j and j.get(k) is not None), None)
            dt = parse_epoch(raw_ts) if raw_ts is not None else None
            rid = next((j.get(k) for k in id_keys if j.get(k)), None)
            sid = next((j.get(k) for k in sid_keys if j.get(k)), None)
            rows.append({"id": rid, "submission_id": sid, "created_dt": dt, "body": body})
    df = pd.DataFrame(rows).dropna(subset=["body","created_dt"])
    df["created_local"] = df["created_dt"].dt.tz_convert(tz.tzlocal())
    return df.reset_index(drop=True)

# ------------------------- Z-Score e rótulos ------------------------- #
def z_score(x: float, mu: float, sd: float) -> float:
    if pd.isna(x) or sd == 0 or np.isnan(sd):
        return np.nan
    return (x - mu) / sd

def polarity_from_vz(vz: float) -> str:
    if pd.isna(vz): return "unscored"
    if vz > 0: return "positive"
    if vz < 0: return "negative"
    return "neutral"

# ------------------------- Agregações e visualização ------------------------- #
def aggregate_time(df_scored: pd.DataFrame, freq: str) -> pd.DataFrame:
    ts = df_scored.set_index("created_local").sort_index()
    grp = ts.resample(freq)
    agg = pd.DataFrame({
        "valence_mean": grp["valence"].mean(),
        "valence_z_mean": grp["valence_z"].mean(),
        "positive_share": grp.apply(lambda g: (g["polarity_z"]=="positive").mean()),
        "negative_share": grp.apply(lambda g: (g["polarity_z"]=="negative").mean()),
        "neutral_share": grp.apply(lambda g: (g["polarity_z"]=="neutral").mean()),
        "n_docs": grp.size()
    }).reset_index().rename(columns={"created_local": "period"})
    return agg

def plot_polarity_bar(out_df: pd.DataFrame, out_png: str):
    counts = out_df["polarity_z"].value_counts().reindex(["positive", "neutral", "negative", "unscored"]).fillna(0)
    plt.figure(figsize=(5, 4))
    counts.plot(kind="bar")
    plt.title(f"Sentiment Polarity ({LEX_NAME})")
    plt.ylabel("Number of Posts")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140)
    plt.close()

def plot_va_timeseries(agg: pd.DataFrame, out_png: str, title: str):
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(agg["period"], agg["valence_z_mean"], label="Valence_z")
    ax1.axhline(0.0, linestyle="--", linewidth=1)
    ax1.set_ylabel("Z-score")
    ax1.set_xlabel("Time")
    ax1.set_title(title)  # passaremos o título já com LEX_NAME
    ax1.legend()
    # ... (resto da função igual)


    # --- Marcar os dois maiores picos positivos ---
    top_pos = agg.nlargest(2, "valence_z_mean")
    for i, row in top_pos.iterrows():
        ax1.scatter(row["period"], row["valence_z_mean"], color="C{}".format(i), s=80, zorder=5)
        ax1.annotate(
            row["period"].strftime("%Y-%m-%d"),
            (row["period"], row["valence_z_mean"]),
            textcoords="offset points",
            xytext=(0,10),
            ha="center",
            fontsize=9,
            fontweight="bold"
        )

    # --- Marcar o maior pico negativo ---
    min_row = agg.loc[agg["valence_z_mean"].idxmin()]
    ax1.scatter(min_row["period"], min_row["valence_z_mean"], color="red", s=80, zorder=5)
    ax1.annotate(
        min_row["period"].strftime("%Y-%m-%d"),
        (min_row["period"], min_row["valence_z_mean"]),
        textcoords="offset points",
        xytext=(0,-15),
        ha="center",
        fontsize=9,
        fontweight="bold",
        color="red"
    )

    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


# ------------------------- Scoring com VADER ------------------------- #
_vader = SentimentIntensityAnalyzer()

def score_vader(text: str) -> float:
    if not isinstance(text, str) or not text.strip():
        return np.nan
    return float(_vader.polarity_scores(text)["compound"])  # [-1, +1]

# ------------------------- Pipeline principal ------------------------- #
def run_pipeline(in_path: str, anew_path: str, out_dir: str, freq: str, use_tfidf: bool):
    os.makedirs(out_dir, exist_ok=True)

    print(">> Reading Reddit comments...")
    docs = load_reddit_jsonl(in_path)

    print(">> Scoring with VADER...")
    compounds = [score_vader(t) for t in tqdm(docs["body"].tolist(), desc="vader")]
    score_df = pd.DataFrame({"valence": compounds})   # aqui 'valence' = compound ∈ [-1, 1]
    score_df["matched_types"] = np.nan                # compatibilidade de esquema

    # z-score com base na própria distribuição VADER
    mu, sd = float(pd.Series(compounds).mean(skipna=True)), float(pd.Series(compounds).std(ddof=0, skipna=True))
    score_df["valence_z"] = score_df["valence"].apply(lambda x: z_score(x, mu, sd))
    score_df["polarity_z"] = score_df["valence_z"].map(polarity_from_vz)

    # Saída por comentário
    out_comments = pd.concat([docs[["id", "submission_id", "created_dt", "created_local", "body"]], score_df], axis=1)
    out_comments.to_csv(os.path.join(out_dir, "comments_scored.csv"), index=False)

    print(">> Aggregating sentiment over time...")
    agg = aggregate_time(out_comments, freq=freq)
    agg.to_csv(os.path.join(out_dir, "sentiment_timeseries.csv"), index=False)

    print(">> Generating visualizations...")
    bar_path = os.path.join(out_dir, f"polarity_bar_{LEX_TAG}.png")
    ts_path  = os.path.join(out_dir, f"sentiment_timeseries_{LEX_TAG}.png")

    plot_polarity_bar(out_comments, bar_path)
    plot_va_timeseries(
        agg,
        ts_path,
        title=f"Political Sentiment ({LEX_NAME})"
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default=DEFAULT_IN_PATH)
    ap.add_argument("--anew", dest="anew_path", default=DEFAULT_ANEW_PATH)  # mantido por compatibilidade
    ap.add_argument("--out", dest="out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--freq", dest="freq", default=DEFAULT_FREQ, help="D, W, M etc.")
    ap.add_argument("--tfidf", action="store_true", help="(ignorado com VADER; mantido por compatibilidade)")
    args = ap.parse_args()
    run_pipeline(str(args.in_path), str(args.anew_path), str(args.out_dir), str(args.freq), args.tfidf)

if __name__ == "__main__":
    main()
