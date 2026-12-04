"""AI の出力が読み取れなかった時の記録 (2026-12-04 利用者の指示: 飛ばさずに REVIEW として記録し、報告に件数を出す)。
journal/ai_review.csv: time_utc, job, model, kind, snippet (AI の出力の先頭。公開の見出しや合図の中身だけで、個人の情報は入らない)"""
import os

import pandas as pd

PATH = os.path.join(os.path.dirname(__file__), "..", "..", "journal", "ai_review.csv")


def log(job: str, model: str, snippet, kind: str = "読めない出力"):
    try:
        row = pd.DataFrame([{"time_utc": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}", "job": job, "model": model or "-", "kind": kind,
                             "snippet": str(snippet)[:200].replace("\n", " ")}])
        os.makedirs(os.path.dirname(PATH), exist_ok=True)
        row.to_csv(PATH, mode="a", header=not os.path.exists(PATH), index=False)
        print(f"(REVIEW) {job} / {model}: {kind}")
    except Exception as e:
        print("REVIEW の記録に失敗:", e)


def counts(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    if not os.path.exists(PATH):
        return pd.Series(dtype=int)
    d = pd.read_csv(PATH)
    t = pd.to_datetime(d.time_utc, utc=True)
    d = d[(t >= start) & (t < end)]
    return d.groupby("job").size().sort_values(ascending=False)


def line(start: pd.Timestamp, end: pd.Timestamp, label: str) -> str:
    c = counts(start, end)
    if c.empty:
        return f"🧾 AI の読めない出力 (REVIEW) {label}: 0件"
    return f"🧾 AI の読めない出力 (REVIEW) {label}: {int(c.sum())}件（" + "・".join(f"{j} {n}" for j, n in c.head(5).items()) + "）"
