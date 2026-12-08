"""資金管理部隊: どれだけ張るか、どこで止めるか。
- 1回の損失の上限: 資金の RISK_PCT % (検証の推奨は1〜3%。最大下落20%までに収めるなら1%前後)。損切り幅から数量を計算できる
- 1日・1週間の損失の上限: 送った合図の実際の結果 (損切り1回分 = 1R) で数え、日 -DAY_R R・週 -WEEK_R R に達したら新しく入らない
- 信頼度に応じた調整: 信頼度が低い合図 (65%未満で送る損小利大の形など) は量を半分
※ 利用者の指示で、通知には数量を載せない。ここでは止める判断にだけ使い、数量は聞かれた時に出す
※ size() の RISK_PCT 1% は参考の計算だけ。利用者は『予想と違う動きならすぐ手で損切り・許容は入れた証拠金の10〜20%』で運用しており、1%で数量を勧めない (2026-12-03)"""
import os

import numpy as np
import pandas as pd

RISK_PCT = 1.0
USER_RISK = (2.0, 3.0)   # 利用者の設定 (2026-12-03): 1回の損切り = 資金の2〜3%。目標 (1日 資金の1%) の達成度の換算だけに使う。通知に数量は載せない
GOAL_DAY_PCT = 1.0       # 小目標: 1日で資金の1% (CLAUDE.md)
DAY_R, WEEK_R, MONTH_R = 3.0, 4.0, 8.0   # 2026-12-03 日 -2R → -3R (利用者の承認。23年: -2R で止めると 組織A・B +0.34R/日 → +0.31R/日 と少し悪く、-3R は +0.33R/日)   # 何週間も続く連敗の目減りも区切るため、月の上限も置く


def size(capital_yen: float, entry: float, stop: float, conf: int, risk_pct=RISK_PCT) -> dict:
    """数量の計算 (1万通貨単位)。信頼度65%未満は半分"""
    risk_yen = capital_yen * risk_pct / 100 * (0.5 if conf < 65 else 1.0)
    per_unit = abs(entry - stop) * 10000          # 1万通貨で損切りまでに失う円
    lots = np.floor(risk_yen / per_unit * 10) / 10 if per_unit > 0 else 0
    lev = lots * 10000 * entry / capital_yen
    return {"lots_10k": float(lots), "risk_yen": round(risk_yen), "leverage": round(lev, 1), "capped": lev > 25}


def results(h: pd.DataFrame) -> pd.DataFrame:
    """送った合図の結果を R (損切り幅=1) で"""
    from ..periodic import evaluate_signals
    ev = evaluate_signals(h)
    if ev.empty:
        return ev
    ev = ev[(ev.sent.astype(str) == "True") & ev.pips.notna()].copy()
    risk = (ev.entry.astype(float) - ev.stop.astype(float)).abs() * 100
    ev["R"] = ev.pips / risk.replace(0, np.nan)
    ev["t"] = pd.to_datetime(ev.time_utc, utc=True)
    # 同じ時刻・同じ向き・同じ値段の合図 (組織A・B が同時に出し、1通にまとめて送ったもの) は1回の取引として数える
    # (2026-12-02 M028: 1回の損切りを -2R と数え、1日の上限で一日中合図を止めていた)
    ev = ev.drop_duplicates(subset=["time_utc", "side", "entry"])
    return ev


def limits(h: pd.DataFrame, now=None) -> dict:
    now = now or pd.Timestamp.now(tz="UTC")
    try:
        ev = results(h)
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.money:41", _qe)
        return {"stop": False, "text": "結果を数えられず"}
    if ev.empty:
        return {"stop": False, "text": "送った合図の結果なし"}
    jst = now + pd.Timedelta(hours=9)
    day0 = (jst.normalize() - pd.Timedelta(hours=9))
    week0 = day0 - pd.Timedelta(days=jst.weekday())
    month0 = (jst.normalize() - pd.Timedelta(days=jst.day - 1)) - pd.Timedelta(hours=9)
    d, w, m = ev.R[ev.t >= day0].sum(), ev.R[ev.t >= week0].sum(), ev.R[ev.t >= month0].sum()
    stop = d <= -DAY_R or w <= -WEEK_R or m <= -MONTH_R
    txt = f"今日 {d:+.1f}R / 今週 {w:+.1f}R / 今月 {m:+.1f}R (上限 日-{DAY_R:.0f}R・週-{WEEK_R:.0f}R・月-{MONTH_R:.0f}R)"
    return {"stop": bool(stop), "text": ("損失の上限に達したため新しく入らない: " if stop else "") + txt}


def goal_lines(h: pd.DataFrame, now=None) -> list[str]:
    """朝の報告用: 昨日の送った合図の結果と、小目標 (1日 資金の1%) の達成度。1回の損切り = 資金の2〜3% で換算。
    実力は20営業日の平均で見る (1日ごとの達成は2割前後が普通なので、日々の結果で作戦を変えない)"""
    now = now or pd.Timestamp.now(tz="UTC")
    try:
        ev = results(h)
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.money:goal", _qe)
        return []
    lo, hi = USER_RISK
    jst = now + pd.Timedelta(hours=9)
    y0 = (jst.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=10)) - pd.Timedelta(hours=9)   # 昨日の10時〜今日1時 (日本時間)
    if ev.empty:
        dR, n = 0.0, 0
        r20 = None
    else:
        y = ev[(ev.t >= y0) & (ev.t < y0 + pd.Timedelta(hours=15))]
        dR, n = float(y.R.sum()), len(y)
        day = (ev.t - pd.Timedelta(hours=1)).dt.normalize()
        per = ev.groupby(day).R.sum()
        bdays = pd.bdate_range(end=(now - pd.Timedelta(hours=16)).normalize().tz_localize(None), periods=20, tz="UTC")
        r20 = float(per.reindex(bdays, fill_value=0).mean())
    ok = dR * lo >= GOAL_DAY_PCT
    L = [f"🎯 **昨日の合図の結果 {dR:+.1f}R**（{n}回・資金で約 {dR * lo:+.1f}〜{dR * hi:+.1f}%）　目標 1日 {GOAL_DAY_PCT:.0f}% {'✅ 達成' if ok else '未達'}"]
    need = GOAL_DAY_PCT / lo                       # 達成とみなす R (資金の2%換算で1% = +0.5R。控えめな方で数える)
    if not ev.empty:
        m0 = (jst.normalize() - pd.Timedelta(days=jst.day - 1)).tz_localize(None)
        mdays = pd.bdate_range(m0, (now - pd.Timedelta(hours=16)).normalize().tz_localize(None), tz="UTC")   # 終わった取引日 (日本時間 翌1時まで) だけ
        if len(mdays):
            pm = per.reindex(mdays, fill_value=0)
            hit = int((pm >= need).sum())
            L.append(f"　**ノルマ達成率 今月 {hit}/{len(mdays)}日 ({hit / len(mdays):.0%})**・今月の合計 {pm.sum():+.1f}R（資金で約 {pm.sum() * lo:+.1f}〜{pm.sum() * hi:+.1f}% / 中目標 22%）")
        if r20 is not None:
            b20 = per.reindex(bdays, fill_value=0)
            L.append(f"　直近20営業日: 達成 {int((b20 >= need).sum())}/20日・平均 {r20:+.2f}R/日（資金で約 {r20 * lo:+.1f}〜{r20 * hi:+.1f}%/日）")
    L.append("[[GOAL_YEN]]")      # 送る直前に金額へ (口座の金額は Secret から。fxpred/sizing.py)
    L.append(f"　※達成 = その日の合図の結果が +{need:.1f}R 以上 (1回の損切り=資金の{lo:.0f}%で1%)")
    return L


_DAY = {}
_TR = {}


def today_R(now=None) -> float | None:
    """日本時間の今日、送った合図の決済済みの結果 (R)。5分ごとに数え直す。数えられない時は None"""
    now = now or pd.Timestamp.now(tz="UTC")
    if _TR.get("t") is not None and (now - _TR["t"]).total_seconds() < 300:
        return _TR["v"]
    v = None
    try:
        from .. import scan
        ev = results(scan.load_recent())
        jst = now + pd.Timedelta(hours=9)
        day0 = jst.normalize() - pd.Timedelta(hours=9)
        v = 0.0 if ev.empty else float(ev.R[ev.t >= day0].sum())
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.money:today_R", _qe)
    _TR.update(t=now, v=v)
    return v


def open_risk_R() -> float:
    """見張り中の通知した取引 (記録だけ・流れ買い TF・あなたの取引 U を除く) が、今の損切りに届いた時に失う大きさの合計 (R)。
    損切りを建値より先へ上げた取引は 0。2026-12-08 組織の問題④: 今日の残り (-DAY_R R まで) を、決済済みだけでなく見張り中の損も引いて数える"""
    try:
        from .. import positions
        uc = positions._user_closed()
        tot = 0.0
        for p in positions.load():
            if p.get("silent") or p.get("key") in ("TF", "U") or p["id"] in uc:
                continue
            r0 = p.get("risk0") or p.get("risk") or abs(p["entry"] - p["stop"])
            if r0 > 0:
                tot += max(0.0, p["side"] * (p["entry"] - p["stop"])) / r0
        return tot
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.money:open_risk_R", _qe)
        return 0.0


def day_stop(now=None) -> str | None:
    """1日の損失の上限 (2026-12-04 利用者の指示『一定以上の損失が出たら、その日は停止』)。日本時間の今日、送った合図の決済済みの結果が
    -DAY_R 以下なら、その日の新しいチャンス通知をすべて止める (作戦の例外なし)。20年: 組織A・B・C で -3R で止めても +0.41R/日 のまま"""
    now = now or pd.Timestamp.now(tz="UTC")
    if _DAY.get("t") and (now - _DAY["t"]).total_seconds() < 300:
        return _DAY["msg"]
    msg = None
    d = today_R(now)
    if d is not None and d <= -DAY_R:
        msg = f"今日の損失が上限に達した ({d:+.1f}R、上限 -{DAY_R:.0f}R)。今日は新しいチャンス通知を止める (持っている取引の決済の通知は続ける)"
    _DAY.update(t=now, msg=msg)
    return msg
