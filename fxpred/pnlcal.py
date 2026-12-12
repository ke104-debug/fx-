"""利益のカレンダー用のデータ (2026-12-12 利用者『利益のカレンダーとか作れない？』)。
journal/closed.csv の決済を日本時間の日付ごとにまとめる。金額は出さない (pips と R だけ)。
使い方: python -m fxpred.pnlcal > 出力.json (データだけ) / python -m fxpred.pnlcal --html 出力.html (tools/pnl_calendar_tpl.html に埋め込んだページ)
ページは利用者の claude.ai の非公開ページ https://claude.ai/artifact/7PLdjwYZCr7mtFrK6Tca47 に Claude が載せる (頼まれた時に作り直す)"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
NOTIFY = {"SF", "S", "TF", "TL", "TLB", "MC", "MC4", "D1", "GT", "GTB", "H4"}
NAMES = {"U": "あなた", "TL": "組織A", "TLB": "組織B", "MC": "組織C", "MC4": "組織C (4時間)", "D1": "組織D", "GT": "組織F (五十日 売り)",
         "GTB": "組織F (五十日 買い)", "OP": "組織E (記録だけ)", "H4": "レンジ逆張り (旧)", "SF": "組織S", "S": "組織S", "TF": "流れ"}


def build() -> dict:
    d = pd.read_csv(os.path.join(ROOT, "journal", "closed.csv"))
    d["key"] = d.id.str.split("-").str[0]
    d = d[~d.result.astype(str).str.startswith("取り消し")]
    t = pd.to_datetime(d.closed, utc=True, errors="coerce") + pd.Timedelta(hours=9)
    d["day"] = t.dt.strftime("%Y-%m-%d")
    d["time"] = t.dt.strftime("%H:%M")
    rp = pd.to_numeric(d.risk_pips, errors="coerce")
    d["R"] = np.where(rp > 0, d.pips / rp, np.nan)
    d["group"] = np.where(d.key == "U", "you", np.where(d.key.isin(NOTIFY), "system", "paper"))
    d["paper"] = d.result.astype(str).str.contains("紙の上")
    rows = [{"id": r.id, "day": r.day, "time": r.time, "key": r.key, "name": NAMES.get(r.key, r.key), "group": r.group,
             "side": int(r.side), "entry": float(r.entry), "exit": float(r.exit), "pips": round(float(r.pips), 1),
             "R": None if pd.isna(r.R) else round(float(r.R), 2), "result": str(r.result)} for r in d.dropna(subset=["day"]).itertuples()]
    return {"updated": (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=9)).strftime("%Y-%m-%d %H:%M"), "trades": rows}


if __name__ == "__main__":
    import sys
    js = json.dumps(build(), ensure_ascii=False)
    if len(sys.argv) > 2 and sys.argv[1] == "--html":
        tpl = open(os.path.join(ROOT, "tools", "pnl_calendar_tpl.html")).read()
        open(sys.argv[2], "w").write(tpl.replace("__DATA__", js.replace("</", "<\\/")))
    else:
        print(js)
