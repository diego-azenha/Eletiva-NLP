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

# Banda neutra para z-score de valence (abordagem intermediária)
VALENCE_Z_NEU_BAND = 0.2      # |z| <= 0.2 => neutro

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
    a_mean, a_std = float(lex["arousal"].mean()), float(lex["arousal"].std(ddof=0))

    lex_map = {r.word: (float(r.valence), float(r.arousal), float(r.dominance)) for r in lex.itertuples(index=False)}
    return AnewLexicon(table=lex.reset_index(drop=True), map_=lex_map,
                       v_mean=v_mean, v_std=v_std, a_mean=a_mean, a_std=a_std)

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

# ------------------------- Pesos (TF-IDF) ------------------------- #
def compute_tfidf_weights(docs_tokens: List[List[str]]) -> List[Dict[str,float]]:
    N = len(docs_tokens)
    dfreq = Counter()
    for toks in docs_tokens:
        for w in set(toks):
            dfreq[w] += 1
    idf = {w: math.log((N + 1) / (dfreq[w] + 1)) + 1.0 for w in dfreq}
    weights: List[Dict[str,float]] = []
    for toks in docs_tokens:
        tf = Counter(toks)
        weights.append({w: tf[w] * idf.get(w, 1.0) for w in tf})
    return weights

# ------------------------- Pontuação de documentos ------------------------- #
def score_doc(tokens: List[str],
              lex: AnewLexicon,
              tf_weights: Dict[str,float] | None = None) -> Tuple[float,float,float,int,int]:
    if not tokens:
        return (np.nan, np.nan, np.nan, 0, 0)
    vals, aros, doms, ws = [], [], [], []
    counts = Counter(tokens)
    matched_types = 0
    for w, c in counts.items():
        if w in lex.map_:
            v, a, d = lex.map_[w]
            wgt = tf_weights.get(w, c) if tf_weights else c
            vals.append(v * wgt); aros.append(a * wgt); doms.append(d * wgt); ws.append(wgt)
            matched_types += 1
    if not ws:
        return (np.nan, np.nan, np.nan, 0, 0)
    W = float(np.sum(ws))
    return (float(np.sum(vals)/W), float(np.sum(aros)/W), float(np.sum(doms)/W),
            matched_types, int(sum(counts[w] for w in counts if w in lex.map_)))

def z_score(x: float, mu: float, sd: float) -> float:
    if pd.isna(x) or sd == 0 or np.isnan(sd):
        return np.nan
    return (x - mu) / sd

def polarity_from_vz(vz: float) -> str:
    if pd.isna(vz): return "unscored"
    if vz > VALENCE_Z_NEU_BAND: return "positive"
    if vz < -VALENCE_Z_NEU_BAND: return "negative"
    return "neutral"

def quadrant_from_vz_az(vz: float, az: float) -> str:
    if pd.isna(vz) or pd.isna(az):
        return "unclassified"
    if vz > 0 and az > 0:   return "pos_engaged"     # entusiasmado
    if vz > 0 and az <= 0:  return "pos_calm"        # satisfeito/sereno
    if vz <= 0 and az > 0:  return "neg_engaged"     # indignado/raivoso
    return "neg_apathetic"                           # desânimo/apático

# ------------------------- Agregações e visualização ------------------------- #

import matplotlib.dates as mdates

def aggregate_time(df_scored: pd.DataFrame, freq: str) -> pd.DataFrame:
    ts = df_scored.set_index("created_local").sort_index()
    grp = ts.resample("W-MON")   # ou "W-SUN", se preferir fechar no domingo
    agg = pd.DataFrame({
        "valence_mean": grp["valence"].mean(),
        "arousal_mean": grp["arousal"].mean(),
        "valence_z_mean": grp["valence_z"].mean(),
        "arousal_z_mean": grp["arousal_z"].mean(),
        "pos_share": grp.apply(lambda g: (g["polarity_z"]=="positive").mean()),
        "neg_share": grp.apply(lambda g: (g["polarity_z"]=="negative").mean()),
        "neu_share": grp.apply(lambda g: (g["polarity_z"]=="neutral").mean()),
        "coverage_types_mean": grp["matched_types"].mean(),
        "coverage_tokens_mean": grp["matched_tokens"].mean(),
        "n_docs": grp.size()
    }).reset_index().rename(columns={"created_local":"period"})
    return agg

def plot_polarity_bar(out_df: pd.DataFrame, out_png: str):
    counts = out_df["polarity_z"].value_counts().reindex(["positive","neutral","negative","unscored"]).fillna(0)
    plt.figure(figsize=(5,4))
    counts.plot(kind="bar")
    plt.title("Polaridade (z-score de Valence; |z| ≤ {:.2f} = neutro)".format(VALENCE_Z_NEU_BAND))
    plt.ylabel("Nº de posts"); plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(out_png, dpi=140); plt.close()

def plot_quadrants_bar(out_df: pd.DataFrame, out_png: str):
    order = ["pos_engaged","pos_calm","neg_engaged","neg_apathetic","unclassified"]
    counts = out_df["quadrant"].value_counts().reindex(order).fillna(0)
    plt.figure(figsize=(7,4))
    counts.plot(kind="bar")
    plt.title("Quadrantes Valence × Arousal (Circumplex)")
    plt.ylabel("Nº de posts"); plt.xticks(rotation=20, ha="right"); plt.tight_layout()
    plt.savefig(out_png, dpi=140); plt.close()

def plot_va_timeseries(agg: pd.DataFrame, out_png: str, title: str):
    fig, ax1 = plt.subplots(figsize=(10,5))
    ax1.plot(agg["period"], agg["valence_z_mean"], label="Valence_z")
    ax1.plot(agg["period"], agg["arousal_z_mean"], label="Arousal_z")
    ax1.axhline(0.0, linestyle="--", linewidth=1)
    ax1.set_ylabel("z-score"); ax1.set_xlabel("Tempo")
    ax1.set_title(title); ax1.legend()

    # >>> NOVO: mais marcas de data no eixo X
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


def plot_legacy_mood(agg: pd.DataFrame, out_png: str, title: str):
    fig, ax1 = plt.subplots(figsize=(10,5))
    ax1.plot(agg["period"], agg["valence_mean"], label="Valência média (1–9)")
    ax1.axhline(5.0, linestyle="--", linewidth=1)
    ax1.set_ylabel("Valência média (1–9)"); ax1.set_xlabel("Tempo")
    ax2 = ax1.twinx()
    saldo = agg["pos_share"] - agg["neg_share"]
    ax2.plot(agg["period"], saldo, linestyle=":", label="Pos - Neg (z)")
    ax2.set_ylabel("Saldo (positivos - negativos)")
    ax1.set_title(title)

    # >>> NOVO: mais marcas de data no eixo X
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

    print(">> Lendo ANEW...")
    anew = load_anew(anew_path)
    print(f"   {len(anew.table)} termos ANEW ativos (após filtros). Escalas normalizadas para 1–9.")

    print(">> Lendo JSONL...")
    docs = load_reddit_jsonl(in_path)
    print(f"   {len(docs)} documentos lidos.")

    print(">> Tokenizando...")
    tokens_list = [tokenize(t) for t in tqdm(docs["body"].tolist(), desc="tokenize")]
    if use_tfidf:
        print(">> Calculando TF-IDF...")
        weights_list = compute_tfidf_weights(tokens_list)
    else:
        weights_list = [None] * len(tokens_list)

    print(">> Pontuando documentos...")
    scores = []
    for toks, wts in tqdm(zip(tokens_list, weights_list), total=len(tokens_list), desc="score"):
        v, a, d, mt, mk = score_doc(toks, anew, wts)
        scores.append((v, a, d, mt, mk))
    score_df = pd.DataFrame(scores, columns=["valence","arousal","dominance","matched_types","matched_tokens"])

    out_comments = pd.concat([docs[["id","submission_id","created_dt","created_local","body"]], score_df], axis=1)

    # z-scores com base no próprio léxico ANEW
    out_comments["valence_z"] = out_comments["valence"].apply(lambda x: z_score(x, anew.v_mean, anew.v_std))
    out_comments["arousal_z"] = out_comments["arousal"].apply(lambda x: z_score(x, anew.a_mean, anew.a_std))

    # Rótulos (abordagem intermediária)
    out_comments["polarity_z"] = out_comments["valence_z"].map(polarity_from_vz)
    out_comments["quadrant"]   = out_comments.apply(lambda r: quadrant_from_vz_az(r["valence_z"], r["arousal_z"]), axis=1)

    # Export detalhado
    out_comments.to_csv(os.path.join(out_dir, "comments_scored.csv"), index=False)

    print(">> Agregando no tempo...")
    agg = aggregate_time(out_comments, freq=freq)
    agg.to_csv(os.path.join(out_dir, "mood_timeseries.csv"), index=False)

    print(">> Gerando figuras...")
    plot_polarity_bar(out_comments, os.path.join(out_dir, "polarity_bar.png"))
    plot_quadrants_bar(out_comments, os.path.join(out_dir, "quadrant_bar.png"))
    plot_va_timeseries(agg, os.path.join(out_dir, "va_timeseries.png"),
                       "Evolução diária de Valence_z e Arousal_z (ANEW)")
    plot_legacy_mood(agg, os.path.join(out_dir, "mood_figure.png"),
                     "Termômetro de humor (ANEW)")

    # Relatório rápido de cobertura
    coverage = {
        "docs_total": int(len(out_comments)),
        "docs_com_pontuacao": int(out_comments["polarity_z"].ne("unscored").sum()),
        "tokens_medios_cobertos": float(out_comments["matched_tokens"].replace(0, np.nan).mean()),
        "tipos_medios_cobertos": float(out_comments["matched_types"].replace(0, np.nan).mean()),
    }
    pd.DataFrame([coverage]).to_csv(os.path.join(out_dir, "coverage_report.csv"), index=False)
    print(">> Concluído. Saídas em:", os.path.abspath(out_dir))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default=DEFAULT_IN_PATH)
    ap.add_argument("--anew", dest="anew_path", default=DEFAULT_ANEW_PATH)
    ap.add_argument("--out", dest="out_dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--freq", dest="freq", default=DEFAULT_FREQ, help="D, W, M etc.")
    ap.add_argument("--tfidf", action="store_true", help="usa TF-IDF (senão usa frequência)")
    args = ap.parse_args()
    run_pipeline(str(args.in_path), str(args.anew_path), str(args.out_dir), str(args.freq), args.tfidf)

if __name__ == "__main__":
    main()
