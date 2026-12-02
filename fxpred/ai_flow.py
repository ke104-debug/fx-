"""AI の流れの見立ての記録と採点 (2026-12-01 利用者の指示: Groq の枠をできる限り使う / 予想AIの精度を上げる)。
5分監視が15分ごと (市場が開いている間) に、既に集めた情報 (流れの向き・ボリンジャーの状態・直近の値動き・速報の読み・指標の予定) を
Groq に渡し、『この先4時間、今の流れは続くか・変わるか』を見立てさせて journal/ai_flow.csv に残す。
売買の合図・通知には使わない (記録だけ)。夜の検証部屋が4時間後の実際と比べて採点し、週次の見直しで報告する。
『上か下か』ではなく『流れが続くか』を問う (テクニカルは流れの確認に使う、という利用者の考え方)。採点が基準を超えるまでは判断材料にしない"""
import json
import os

import numpy as np
import pandas as pd
from fxpred import jlog as _jlog   # 記録は最後に足すだけ (前の行に触らない)

ROOT = os.path.join(os.path.dirname(__file__), "..")
LOG = os.path.join(ROOT, "journal", "ai_flow.csv")
JST = pd.Timedelta(hours=9)


def record(st: dict, d: pd.DataFrame, now: pd.Timestamp, dry=False) -> None:
    """15分足の確定ごとに1回 (live_tl から、同じ足で呼ぶ)。d は15分足 (atr 付き)"""
    slot = f"{now.floor('15min'):%Y-%m-%d %H:%M}"
    if st.get("ai_flow_slot") == slot or dry:
        return
    st["ai_flow_slot"] = slot
    from . import flowtiming as ft
    f = ft.flow_state(d)
    c = d.Close
    good = bool(ft.good_state(d, ft.trendline_signal(d))[-1])
    path = " ".join(f"{x:.3f}" for x in c.iloc[-16::2])          # 直近4時間 (30分おき)
    hi, lo = d.High.iloc[-96 * 5:].max(), d.Low.iloc[-96 * 5:].min()
    news = ""
    try:
        na = pd.read_csv(os.path.join(ROOT, "journal", "news_alerts.csv")).tail(5)
        news = " / ".join(f"{r.title[:40]}(重要度{r.importance}・影響{r.effect})" for r in na.itertuples())
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("ai_flow:34", _qe)
        pass
    prompt = ("あなたはドル円の流れを見る係。次の材料だけで、この先4時間に『今の流れ』が続くか変わるかを見立てる。上か下かの当てっこではない。\n"
              f"今の値段 {c.iat[-1]:.3f} / 流れ: {ft.words(f)} / ボリンジャー・移動平均線の状態: {'良い (スクイーズ・バンドウォーク・パーフェクトオーダー)' if good else 'それ以外'}\n"
              f"直近4時間の値段 (30分おき): {path} / 5日の高値 {hi:.3f}・安値 {lo:.3f} / 15分足の平均の値幅 {d.atr.iat[-1] * 100:.1f}pips\n"
              f"最近の速報: {news or 'なし'}\n"
              '材料に無いことは使わない。JSON だけ: {"見立て": "続く|変わる|わからない", "確信": 0〜100, "理由": "40字以内"}')
    from .org import groq
    r = groq.call("流れの見立て", prompt)
    if not isinstance(r, dict):
        return
    row = {"time_utc": slot, "price": round(float(c.iat[-1]), 3), "big": f["big"], "mid": f["mid"], "aligned": f["aligned"],
           "view": str(r.get("見立て", ""))[:6], "conf": r.get("確信", ""), "reason": str(r.get("理由", ""))[:60].replace(",", " "), "result": ""}
    old = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame()
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    _jlog.append(LOG, pd.DataFrame([row]))


def score(d: pd.DataFrame | None = None) -> list[str]:
    """4時間後に流れ (3日+半日がそろう向き) が同じか。『続く』『変わる』の当たりと、何も考えない予想 (いつも『続く』) との比較"""
    if not os.path.exists(LOG):
        return ["AI の流れの見立て: まだ記録なし"]
    from . import flowtiming as ft, live_tl, explore as ex
    a = pd.read_csv(LOG)
    if d is None:
        raw = live_tl._bars15()
        if raw is None:
            return ["AI の流れの見立て: 値段を取れず採点できない"]
        d = ex.bars(tf=None, src=raw.copy()); d = d[d.atr > 0]
    tr = pd.Series(ft.trend(d), index=d.index)
    rows = []
    for r in a.itertuples():
        t = pd.Timestamp(r.time_utc, tz="UTC")
        if t + pd.Timedelta(hours=4) > d.index[-1] or t < d.index[0]:
            continue
        now_tr, later = tr.asof(t), tr.asof(t + pd.Timedelta(hours=4))
        kept = (now_tr == later) and now_tr != 0
        rows.append((r.view, kept))
    if not rows:
        return [f"AI の流れの見立て: 記録 {len(a)}件 (答え合わせはまだ)"]
    s = pd.DataFrame(rows, columns=["view", "kept"])
    base = s.kept.mean()
    c = s[s.view == "続く"]; ch = s[s.view == "変わる"]
    hit = pd.concat([c.kept, ~ch.kept]).mean() if len(c) + len(ch) else np.nan
    return [f"AI の流れの見立て: 採点 {len(s)}件、『続く』『変わる』の当たり {hit:.0%} (いつも『続く』と言った場合 {base:.0%})、"
            f"『続く』{len(c)}回・『変わる』{len(ch)}回・『わからない』{int((s.view == 'わからない').sum())}回"]
