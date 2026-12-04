"""結果確定と教訓のメモリー (2026-12-04 利用者の指示: TradingAgents の仕組みを取り入れる)。売買の向きを決めるルールは変えない。
- 合図の取引が決着したら (journal/closed.csv)、結果の R と『なぜそうなったか』を AI (Groq・軽い処理) に2〜4文で書かせ、journal/lessons.csv に足す
- 指示文に『観察期間が短く判断できない場合は、そう明記すること』を入れる
- 次の合図を出す時、同じ作戦の直近の教訓を最大5件 (config/ai.json council.lessons_n) 読ませる (org/council.py)
- 読めない出力は飛ばさず REVIEW として記録 (status=REVIEW、org/ai_review.py にも残す)
送るのは合図の中身・値動きの数字だけ (金額・個人の情報は送らない)。毎時の分析で、まだ書いていない決着を少しずつ処理する"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
PATH = os.path.join(ROOT, "journal", "lessons.csv")
COLS = ["id", "key", "side", "opened_utc", "closed_utc", "R", "result", "lesson", "undetermined", "model", "status", "written_utc"]
PROMPT = ("FX (ドル円) の取引の振り返り係。次の取引が、なぜこの結果になったかを2〜4文の日本語で書く。"
          "数字に書かれていないこと (ニュースなど) は推測しない。観察期間が短く判断できない場合は、そう明記すること。"
          "最後の1文は、同じ作戦の次の合図で気をつけること。売買の向きの決まりと決済の決まり (2Rで建値・4ATRで追いかけ。23年の検証で、早く降りると平均が下がると確かめ済み) を変える提案はしない。\n\n{facts}\n\n"
          'JSON だけを返す: {{"教訓": "2〜4文", "判断できない": true か false}}')


def _cfg() -> dict:
    return json.load(open(os.path.join(ROOT, "config", "ai.json")))


def _silent_ids() -> set:
    """通知しなかった紙の上の見張り (silent) の取引。教訓は通知した合図だけで作る"""
    p = os.path.join(ROOT, "journal", "positions_log.csv")
    if not os.path.exists(p):
        return set()
    d = pd.read_csv(p, dtype=str)
    d = d[d.event == "register"]
    return {r.id for r in d.itertuples() if '"silent": true' in str(r.data)}


def _label(key: str) -> str:
    try:
        from .. import scan
        return scan.LABEL.get(key, key)
    except Exception:
        return key


def facts(row, bars: pd.DataFrame | None) -> tuple[str, float]:
    """1つの取引の事実 (プロンプトに渡す)。戻り値: (文, R)"""
    s, e, x = int(row.side), float(row.entry), float(row.exit)
    risk = float(row.risk_pips) if str(row.risk_pips) not in ("", "nan") else None
    pips = float(row.pips)
    R = pips / risk if risk else float("nan")
    t0, t1 = pd.Timestamp(row.opened, tz="UTC"), pd.Timestamp(row.closed, tz="UTC")
    hrs = (t1 - t0).total_seconds() / 3600
    key = str(row.id).split("-")[0]
    L = [f"作戦: {_label(key)} ({key})", f"向き: {'買い' if s == 1 else '売り'}  入値 {e:.3f} → 決済 {x:.3f}  ({pips:+.1f}pips)",
         f"結果: {R:+.2f}R ({row.result})  損切り幅 {risk or 0:.1f}pips  持った時間 {hrs:.1f}時間",
         f"入った時刻 (日本時間) {(t0 + pd.Timedelta(hours=9)):%m/%d %H:%M}"]
    if bars is not None and risk:
        w = bars[(bars.index >= t0.ceil("15min")) & (bars.index <= t1)]      # 入る前の値動きを含めない (入った後に始まる足から)
        if len(w):
            r = risk / 100
            mfe = (s * (w.High.max() - e) if s == 1 else s * (w.Low.min() - e)) / r
            mae = (s * (w.Low.min() - e) if s == 1 else s * (w.High.max() - e)) / r
            tbest = (w.High.idxmax() if s == 1 else w.Low.idxmin()) - t0
            L.append(f"途中で最も伸びた {mfe:+.1f}R (入って {tbest.total_seconds() / 3600:.1f}時間後)・最も逆行 {mae:+.1f}R")
            hourly = w.Close.resample("1h").last().dropna()
            L.append("1時間ごとの終値: " + " → ".join(f"{v:.2f}" for v in hourly.values[:24]))
        try:
            from .. import flowtiming as ft
            b = bars[bars.index < t0]
            if len(b) > 400:
                up, up4 = ft.flows(b)
                L.append(f"入った時の流れ: 3日 {'上' if up[-1] else '下'}・半日 {'上' if up4[-1] else '下'}")
            b2 = bars[bars.index < t1]
            if len(b2) > 400:
                up, up4 = ft.flows(b2)
                L.append(f"決済の時の流れ: 3日 {'上' if up[-1] else '下'}・半日 {'上' if up4[-1] else '下'}")
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("lessons:flow", _qe)
    if hrs < 1:
        L.append("注: 持った時間が1時間未満")
    return "\n".join(L), R


def process(now: pd.Timestamp | None = None, dry: bool = False) -> int:
    """まだ教訓を書いていない決着を処理する。戻り値: 書いた数"""
    cfg = _cfg()["lessons"]
    if not cfg.get("enabled", True):
        return 0
    now = now or pd.Timestamp.now(tz="UTC")
    cp = os.path.join(ROOT, "journal", "closed.csv")
    if not os.path.exists(cp):
        return 0
    cl = pd.read_csv(cp, dtype=str)
    cl = cl[cl.closed.notna() & (cl.closed != "")]
    cl = cl[pd.to_datetime(cl.closed, utc=True) >= now - pd.Timedelta(days=int(cfg["days_back"]))]
    live = set(json.load(open(os.path.join(ROOT, "config", "live.json"))).get("notify", []))
    cl = cl[cl.id.str.split("-").str[0].isin(live)]
    done = set(pd.read_csv(PATH, dtype=str).id) if os.path.exists(PATH) else set()
    sil = _silent_ids()
    todo = cl[~cl.id.isin(done) & ~cl.id.isin(sil)].drop_duplicates("id").head(int(cfg["max_per_run"]))
    if todo.empty:
        return 0
    try:
        from .. import live_tl
        bars = live_tl._bars15()
    except Exception:
        bars = None
    from . import groq
    from .ai_review import log as _rv
    n = 0
    for row in todo.itertuples():
        f, R = facts(row, bars)
        if dry:
            print(PROMPT.format(facts=f)[-700:])
            n += 1
            continue
        if n:
            __import__("time").sleep(4)     # 続けて呼ぶと1分あたりの上限 (429) に当たりやすい
        r = groq.call("教訓", PROMPT.format(facts=f))
        lesson, und, status = "", "", "REVIEW"
        if isinstance(r, dict) and isinstance(r.get("教訓"), str) and 10 <= len(r["教訓"].strip()) <= 600:
            lesson, und, status = r["教訓"].strip(), bool(r.get("判断できない")), "ok"
        elif r is not None:
            _rv("教訓", "groq", r, kind="形が違う出力")
        else:
            continue          # 呼べなかった (上限など) → 次の回にもう一度
        row_out = {"id": row.id, "key": str(row.id).split("-")[0], "side": row.side, "opened_utc": row.opened, "closed_utc": row.closed,
                   "R": None if np.isnan(R) else round(R, 2), "result": row.result, "lesson": lesson, "undetermined": und,
                   "model": "groq", "status": status, "written_utc": f"{now:%Y-%m-%d %H:%M}"}
        print(f"(教訓) {row.id} {row_out['R']}R: {lesson[:80]}")
        if not dry:
            pd.DataFrame([row_out], columns=COLS).to_csv(PATH, mode="a", header=not os.path.exists(PATH), index=False)
        n += 1
    return n


def recent(key: str, n: int | None = None) -> list[str]:
    """同じ作戦の直近の教訓 (新しい順、最大 n 件)"""
    if not os.path.exists(PATH):
        return []
    n = n or int(_cfg()["council"]["lessons_n"])
    d = pd.read_csv(PATH, dtype=str)
    d = d[(d.key == key) & (d.status == "ok")].tail(n).iloc[::-1]
    return [f"{(pd.Timestamp(r.closed_utc, tz='UTC') + pd.Timedelta(hours=9)):%m/%d} {('+' if float(r.R) >= 0 else '') + r.R if r.R not in ('', 'nan') else '?'}R"
            f"{' (判断できない)' if r.undetermined == 'True' else ''}: {r.lesson}" for r in d.itertuples()]


if __name__ == "__main__":
    import sys
    print(process(dry="--dry" in sys.argv), "件")
