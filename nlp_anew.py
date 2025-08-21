from __future__ import annotations
import argparse, json, re, os, math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from dateutil import tz
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ------------------------- Configurações-padrão ------------------------- #
BASE_DIR = Path(__file__).resolve().parent

DEFAULT_IN_PATH = BASE_DIR / "republican_texts.jsonl"
DEFAULT_ANEW_PATH = BASE_DIR / "anew.csv"
DEFAULT_OUT_DIR = BASE_DIR / "out"
DEFAULT_FREQ = "W"  # D=diário, W=semanal, M=mensal

# Limiar de polaridade (modo 1–9); *não* usados para z-score (abaixo defino banda neutra)
VALENCE_POS_THR = 6.0
VALENCE_NEG_THR = 4.0
# Filtros opcionais no léxico:
MAX_VALENCE_SD = 2.0          # None para desativar
DROP_NEUTRAL_WINDOW = 0.25    # remove termos ~5.0±janela; 0 para desativar

STOPWORDS = {
    "the","a","an","and","or","but","of","to","in","on","for","with","at","by","from","as",
    "is","are","was","were","be","been","being","this","that","it","its","i","you","he","she",
    "we","they","them","me","my","your","his","her","our","their","so","if","not","no","yes",
}
TOKEN_RE = re.compile(r"[a-z']+")

# ------------------------- Estruturas auxiliares ------------------------- #
@dataclass
class AnewLexicon:
    table: pd.DataFrame
    map_: Dict[str, Tuple[float, float, float]]  # valores em **escala 1–9**
    v_mean: float
    v_std: float
    a_mean: float
    a_std: float

# ------------------------- Utilidades de texto ------------------------- #
def tokenize(text: str) -> List[str]:
    if not text:
        return []
    text = text.lower()
    toks = TOKEN_RE.findall(text)
    return [t for t in toks if t not in STOPWORDS and len(t) > 1]

def _pick(df: pd.DataFrame, candidates: List[str]) -> str:
    norm = {c.lower().strip(): c for c in df.columns}
    for name in candidates:
        if name in norm:
            return norm[name]
    raise KeyError(f"Coluna não encontrada; tente uma de {candidates}; colunas={list(df.columns)}")

# ------------------------- Leitura e validação do ANEW ------------------------- #
def _maybe_to_1_9(x: pd.Series) -> pd.Series:
    """Detecta escala 0–100 e normaliza para 1–9 via 1 + 8*(x/100)."""
    if x.max() > 20 or x.mean() > 10:   # heurística robusta
        return 1.0 + 8.0*(x/100.0)
    return x

def load_anew(path: str) -> AnewLexicon:
    df = pd.read_csv(path)
    word_col = _pick(df, ["word","description","stimuli","item","terms","term"])
    val_col  = _pick(df, ["valence mean","valence_mean","valencemean","valence","pleasure"])
    aro_col  = _pick(df, ["arousal mean","arousal_mean","arousalmean","arousal"])
    dom_col  = _pick(df, ["dominance mean","dominance_mean","dominancemean","dominance","control"])
    vsd_col  = next((c for c in df.columns if c.lower().strip() in {"valence sd","valence_sd","valencesd"}), None)

    lex = df[[word_col, val_col, aro_col, dom_col] + ([vsd_col] if vsd_col else [])].copy()
    lex.columns = ["word","valence","arousal","dominance"] + (["valence_sd"] if vsd_col else [])
    lex["word"] = lex["word"].astype(str).str.lower().str.strip()

    # Normaliza escalas para 1–9 se vierem em 0–100
    lex["valence"]   = _maybe_to_1_9(lex["valence"].astype(float))
    lex["arousal"]   = _maybe_to_1_9(lex["arousal"].astype(float))
    lex["dominance"] = _maybe_to_1_9(lex["dominance"].astype(float))

    # Filtros (opcionais)
    if "valence_sd" in lex.columns and MAX_VALENCE_SD is not None:
        lex = lex[lex["valence_sd"].fillna(0) <= MAX_VALENCE_SD]
    if DROP_NEUTRAL_WINDOW and DROP_NEUTRAL_WINDOW > 0:
        low, high = 5.0 - DROP_NEUTRAL_WINDOW, 5.0 + DROP_NEUTRAL_WINDOW
        lex = lex[~lex["valence"].between(low, high)]

    # Estatísticas (para z-score)
    v_mean, v_std = float(lex["valence"].mean()), float(lex["valence"].std(ddof=0))

    lex_map = {r.word: (float(r.valence), float(r.arousal), float(r.dominance)) for r in lex.itertuples(index=False)}
    return AnewLexicon(table=lex.reset_index(drop=True), map_=lex_map,
                       v_mean=v_mean, v_std=v_std, a_mean=0, a_std=0)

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

# ------------------------- Pontuação de documentos ------------------------- #
def score_doc(tokens: List[str], lex: AnewLexicon, tf_weights: Dict[str, float] | None = None) -> Tuple[float, int]:
    if not tokens:
        return (np.nan, 0)
    
    vals, ws = [], []
    counts = Counter(tokens)
    matched_types = 0
    
    for w, c in counts.items():
        if w in lex.map_:
            v, a, d = lex.map_[w]  # We only care about valence (v)
            wgt = tf_weights.get(w, c) if tf_weights else c
            vals.append(v * wgt)  # Focus on valence
            ws.append(wgt)
            matched_types += 1
    
    if not ws:
        return (np.nan, 0)
    
    # Calculate the weighted average of valence
    W = float(np.sum(ws))
    avg_valence = float(np.sum(vals) / W)
    
    return avg_valence, matched_types

# ------------------------- Z-Score para Valência ------------------------- #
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
    plt.title("Polarity Distribution (ANEW Lexicon)")
    plt.ylabel("Number of Posts")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140)
    plt.close()

def plot_va_timeseries(agg: pd.DataFrame, out_png: str, title: str = "Sentiment Over Time"):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    # --- Garantir que 'period' seja tz-naive ---
    if agg["period"].dt.tz is not None:
        agg["period"] = agg["period"].dt.tz_localize(None)

    fig, ax1 = plt.subplots(figsize=(10, 5))

    # Plot the full valence z-score line
    ax1.plot(agg["period"], agg["valence_z_mean"], label="Valence Z-score")
    ax1.axhline(0.0, linestyle="--", linewidth=1, color="gray")
    ax1.set_ylabel("Valence Z-score")
    ax1.set_xlabel("Time")
    ax1.set_title(f"{title} (ANEW Lexicon)")

    # --- Consider peaks only before August ---
    cutoff = pd.Timestamp(year=agg["period"].dt.year.max(), month=8, day=1)
    agg_pre_aug = agg[agg["period"] < cutoff]
    vals_pre_aug = agg_pre_aug["valence_z_mean"]
    dates_pre_aug = agg_pre_aug["period"]

    # Two highest positive peaks
    if len(vals_pre_aug) >= 2:
        top2_idx = vals_pre_aug.nlargest(2).index
        ax1.scatter(agg.loc[top2_idx, "period"], agg.loc[top2_idx, "valence_z_mean"],
                    color='green', s=80, zorder=5, label="Top Positive Peaks")
        for i in top2_idx:
            ax1.annotate(agg.loc[i, "period"].strftime("%Y-%m-%d"),
                         (agg.loc[i, "period"], agg.loc[i, "valence_z_mean"]),
                         xytext=(0, 8), textcoords="offset points",
                         ha="center", fontsize=9, color='green')

    # Single lowest negative peak
    if len(vals_pre_aug) >= 1:
        neg_idx = vals_pre_aug.idxmin()
        ax1.scatter(agg.loc[neg_idx, "period"], agg.loc[neg_idx, "valence_z_mean"],
                    color='red', s=80, zorder=5, label="Lowest Negative Peak")
        ax1.annotate(agg.loc[neg_idx, "period"].strftime("%Y-%m-%d"),
                     (agg.loc[neg_idx, "period"], agg.loc[neg_idx, "valence_z_mean"]),
                     xytext=(0, -12), textcoords="offset points",
                     ha="center", fontsize=9, color='red')

    ax1.legend()

    # Format X-axis
    locator = mdates.AutoDateLocator(minticks=12, maxticks=20)
    formatter = mdates.ConciseDateFormatter(locator)
    ax1.xaxis.set_major_locator(locator)
    ax1.xaxis.set_major_formatter(formatter)
    for label in ax1.get_xticklabels():
        label.set_rotation(0)
        label.set_ha("center")

    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


# ------------------------- Pipeline principal ------------------------- #
def run_pipeline(in_path: str, anew_path: str, out_dir: str, freq: str, use_tfidf: bool):
    os.makedirs(out_dir, exist_ok=True)

    print(">> Reading ANEW lexicon...")
    anew = load_anew(anew_path)

    print(">> Reading Reddit comments...")
    docs = load_reddit_jsonl(in_path)

    print(">> Tokenizing...")
    tokens_list = [tokenize(t) for t in tqdm(docs["body"].tolist(), desc="tokenizing")]
    weights_list = [None] * len(tokens_list)  # Using raw counts instead of TF-IDF

    print(">> Scoring documents...")
    scores = []
    for toks in tqdm(tokens_list, desc="scoring"):
        v, mt = score_doc(toks, anew)
        scores.append((v, mt))

    score_df = pd.DataFrame(scores, columns=["valence", "matched_types"])

    # Assign z-scores and polarity labels
    score_df["valence_z"] = score_df["valence"].apply(lambda x: z_score(x, anew.v_mean, anew.v_std))
    score_df["polarity_z"] = score_df["valence_z"].map(polarity_from_vz)

    # Output the scored documents
    out_comments = pd.concat([docs[["id", "submission_id", "created_dt", "created_local", "body"]], score_df], axis=1)
    out_comments.to_csv(os.path.join(out_dir, "comments_scored.csv"), index=False)

    print(">> Aggregating sentiment over time...")
    agg = aggregate_time(out_comments, freq=freq)
    agg.to_csv(os.path.join(out_dir, "sentiment_timeseries.csv"), index=False)

    print(">> Generating visualizations...")
    plot_polarity_bar(
        out_comments, 
        os.path.join(out_dir, "polarity_bar_ANEW.png")  # <- added ANEW
    )
    plot_va_timeseries(
    agg, 
    os.path.join(out_dir, "sentiment_timeseries_ANEW.png"),  # <- added ANEW
    "Political Sentiment (Valence)"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default=DEFAULT_IN_PATH)
    ap.add_argument("--anew", dest="anew_path", default=DEFAULT_ANEW_PATH)
    ap.add_argument("--out", dest="out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--freq", dest="freq", default=DEFAULT_FREQ, help="D, W, M etc.")
    ap.add_argument("--tfidf", action="store_true", help="use TF-IDF (otherwise uses frequency)")
    args = ap.parse_args()
    run_pipeline(str(args.in_path), str(args.anew_path), str(args.out_dir), str(args.freq), args.tfidf)

if __name__ == "__main__":
    main()
