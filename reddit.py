from __future__ import annotations
import os, re, json, time
from datetime import datetime, timezone, timedelta
from typing import Tuple, Dict, Set
from dotenv import load_dotenv
from tqdm import tqdm
import praw
from prawcore.exceptions import RequestException, ResponseException, ServerError, Forbidden
from praw.models import MoreComments
import matplotlib.pyplot as plt

# ===================== CONFIGURAÇÕES DO PROJETO ===================== #
CONFIG = {
    "SUBREDDIT": "republican",
    "OUT_PATH": "aula2_reddit/republican_texts.jsonl",

    "MAX_POSTS": None,                # nº máx. de posts a varrer (total)
    "MAX_COMMENTS_PER_POST": None,     # nº máx. de comentários por post

    "WEEKS_BACK": 32,
    "END_DATE": "",                  # "" => agora (UTC). Ex: "2025-08-19"
    "MIN_DATE": "2025-01-01",                  # "" => ignorar. Ex: "2024-01-01"

    "TARGET_PER_WEEK": 500,          # meta de textos (posts+comentários) por semana

    "SLEEP_BETWEEN_POSTS": 0,

    "SKIP_EMPTY": True,
    "CLEAN_TEXT": True,
}
# ==================================================================== #


def load_creds():
    load_dotenv()
    cid = os.getenv("REDDIT_CLIENT_ID")
    csec = os.getenv("REDDIT_CLIENT_SECRET")
    ua = os.getenv("REDDIT_USER_AGENT")
    missing = [k for k, v in [("REDDIT_CLIENT_ID", cid), ("REDDIT_CLIENT_SECRET", csec), ("REDDIT_USER_AGENT", ua)] if not v]
    if missing:
        raise RuntimeError(f"Variáveis ausentes no .env: {', '.join(missing)}")
    return cid, csec, ua


def clean_text(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r"http\S+|www\.\S+", " ", s)  # remove URLs
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_date_utc(date_str: str | None) -> datetime | None:
    if not date_str:
        return None
    return datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)


def week_key_from_epoch(sec: int) -> Tuple[int, int]:
    dt = datetime.fromtimestamp(sec, tz=timezone.utc)
    iso_year, iso_week, _ = dt.isocalendar()
    return int(iso_year), int(iso_week)


def in_window(epoch_sec: int, start_utc: datetime, end_utc: datetime) -> bool:
    dt = datetime.fromtimestamp(epoch_sec, tz=timezone.utc)
    return start_utc <= dt <= end_utc


def expand_comments_with_backoff(submission):
    delay = 1.0
    while True:
        try:
            submission.comments.replace_more(limit=0)
            return
        except (RequestException, ResponseException, ServerError):
            delay = min(delay * 2, 32)
            time.sleep(delay)
        except Forbidden:
            return


def iter_posts(sr, start_dt: datetime, end_dt: datetime, max_posts: int | None):
    """
    Iterate chronologically through subreddit posts using .new(),
    stopping when we've passed beyond the start of our window.
    """
    yielded: Set[str] = set()
    count = 0
    # sr.new() returns newest first
    for sub in sr.new(limit=None):
        created = datetime.fromtimestamp(int(sub.created_utc), tz=timezone.utc)
        if created > end_dt:
            continue  # too new, skip
        if created < start_dt:
            break    # we've gone past the window, stop

        if sub.id in yielded:
            continue
        yielded.add(sub.id)

        yield sub
        count += 1
        if max_posts is not None and count >= max_posts:
            break




def main():
    cid, csec, ua = load_creds()
    reddit = praw.Reddit(client_id=cid, client_secret=csec, user_agent=ua)
    sr = reddit.subreddit(CONFIG["SUBREDDIT"])

    end_dt = parse_date_utc(CONFIG.get("END_DATE") or "") or datetime.now(timezone.utc)
    start_dt_auto = end_dt - timedelta(weeks=int(CONFIG["WEEKS_BACK"]))
    min_dt_cfg = parse_date_utc(CONFIG.get("MIN_DATE") or "")
    start_dt = max(start_dt_auto, min_dt_cfg) if min_dt_cfg else start_dt_auto

    target_per_week = int(CONFIG["TARGET_PER_WEEK"])
    out_path = CONFIG["OUT_PATH"]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    seen_ids: Set[str] = set()
    weekly_counts: Dict[Tuple[int, int], int] = {}
    n_written_total = 0
    n_posts_scanned = 0

    with open(out_path, "w", encoding="utf-8") as f:
        pbar = tqdm(iter_posts(sr, start_dt, end_dt, CONFIG["MAX_POSTS"]), desc="posts")
        for sub in pbar:
            n_posts_scanned += 1
            try:
                # --- POST COMO TEXTO ---
                post_epoch = int(sub.created_utc)
                y, w = week_key_from_epoch(post_epoch)
                pbar.set_description(f"posts (week {y}-W{w})")

                if in_window(post_epoch, start_dt, end_dt):
                    wkey = (y, w)
                    if weekly_counts.get(wkey, 0) < target_per_week:
                        pid = f"post_{sub.id}"
                        if pid not in seen_ids:
                            seen_ids.add(pid)
                            txt = (sub.title or "") + " " + (sub.selftext or "")
                            if CONFIG["CLEAN_TEXT"]:
                                txt = clean_text(txt)
                            if not (CONFIG["SKIP_EMPTY"] and not txt.strip()):
                                rec = {
                                    "id": pid,
                                    "type": "post",
                                    "created_utc": post_epoch,
                                    "week": wkey,
                                    "text": txt,
                                    "score": int(getattr(sub, "score", 0)),
                                    "url": sub.url,
                                    "num_comments": int(getattr(sub, "num_comments", 0)),
                                }
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                weekly_counts[wkey] = weekly_counts.get(wkey, 0) + 1
                                n_written_total += 1

                    # --- COMENTÁRIOS ---
                    expand_comments_with_backoff(sub)
                    n_c = 0
                    for c in sub.comments.list():
                        if CONFIG["MAX_COMMENTS_PER_POST"] is not None and n_c >= CONFIG["MAX_COMMENTS_PER_POST"]:
                            break
                        if isinstance(c, MoreComments):
                            continue
                        cid = f"comment_{c.id}"
                        if cid in seen_ids:
                            continue
                        c_epoch = int(c.created_utc)
                        if not in_window(c_epoch, start_dt, end_dt):
                            continue
                        wy, ww = week_key_from_epoch(c_epoch)
                        wkey = (wy, ww)
                        if weekly_counts.get(wkey, 0) >= target_per_week:
                            continue
                        txt = c.body or ""
                        if CONFIG["CLEAN_TEXT"]:
                            txt = clean_text(txt)
                        if CONFIG["SKIP_EMPTY"] and (not txt or txt.lower() in {"[deleted]", "[removed]"}):
                            continue
                        seen_ids.add(cid)
                        rec = {
                            "id": cid,
                            "type": "comment",
                            "created_utc": c_epoch,
                            "week": wkey,
                            "text": txt,
                            "score": int(getattr(c, "score", 0)),
                            "is_submitter": bool(getattr(c, "is_submitter", False)),
                            "permalink": f"https://reddit.com{c.permalink}",
                            "submission_id": sub.id,
                        }
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        weekly_counts[wkey] = weekly_counts.get(wkey, 0) + 1
                        n_written_total += 1
                        n_c += 1

                if CONFIG["SLEEP_BETWEEN_POSTS"] > 0:
                    time.sleep(CONFIG["SLEEP_BETWEEN_POSTS"])

            except Exception as e:
                print(f"[warn] falha em submission {getattr(sub,'id','?')}: {e}")
                continue

    # --- Preenche semanas vazias ---
    all_weeks = []
    dt = start_dt
    while dt <= end_dt:
        y, w, _ = dt.isocalendar()
        all_weeks.append((y, w))
        dt += timedelta(weeks=1)
    for wk in all_weeks:
        if wk not in weekly_counts:
            weekly_counts[wk] = 0

    # Relato final
    weeks_total = len(all_weeks)
    mean_per_week = sum(weekly_counts.values()) / weeks_total if weeks_total > 0 else 0
    print(f"Concluído! {n_written_total} textos (posts+comentários) salvos em {out_path}")
    print(f"Posts escaneados: {n_posts_scanned}")
    print(f"Semanas cobertas: {weeks_total} | Média textos/semana: {mean_per_week:.1f}")

    # --- Bar chart ---
    weeks = sorted(all_weeks)
    counts = [weekly_counts[w] for w in weeks]
    labels = [f"{y}-W{w}" for y, w in weeks]

    plt.figure(figsize=(14,6))
    plt.bar(labels, counts)
    plt.xticks(rotation=90)
    plt.title("Texts collected per ISO week")
    plt.xlabel("ISO Week")
    plt.ylabel("Number of texts")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
