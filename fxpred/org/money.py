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
USER_RISK = (2.0, 3.0)   # 旧: 利用者の設定 (2026-12-03)。2026-12-09 から張りはシステムが決める (org/riskauto.py)。ここは riskauto が使えない時の換算の予備だけ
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
    ev = evaluate_signals(h, sent_only=True)
    if ev.empty:
        return ev
    ev = ev[(ev.sent.astype(str) == "True") & ev.pips.notna()].copy()
    risk = (ev.entry.astype(float) - ev.stop.astype(float)).abs() * 100
    ev["R"] = ev.pips / risk.replace(0, np.nan)
    ev["t"] = pd.to_datetime(ev.time_utc, utc=True)              # 合図の時刻
    ev["tc"] = pd.to_datetime(ev.closed_utc, utc=True)           # 決済の時刻 (口座の下落の順番に使う)
    # 損失の上限は合図の時刻 (t) で区切ったまま: 決済の時刻で区切る案は23年で 1日 +0.197R → +0.172R・最大下落 -172R → -239R と悪い (2026-12-24)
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
    # 2026-12-09: 日付・週・月の区切りをやめ、直近24時間・7日・30日で数える (区切りの直後に損の枠が戻る穴をふさぐ。自動売買でも同じ決まりを使う)
    d, w, m = (ev.R[ev.t >= now - pd.Timedelta(days=n)].sum() for n in (1, 7, 30))
    stop = d <= -DAY_R or w <= -WEEK_R or m <= -MONTH_R
    txt = f"直近24時間 {d:+.1f}R / 7日 {w:+.1f}R / 30日 {m:+.1f}R (上限 -{DAY_R:.0f}R・-{WEEK_R:.0f}R・-{MONTH_R:.0f}R)"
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
    try:   # 2026-12-09: 換算は利用者の2〜3%ではなく、システムが決めた今の張りで行う
        from . import riskauto as _ra
        _lv = _ra.level()
        lo, hi = sorted((_ra.pct('MC', lv=_lv), _ra.pct('TL', lv=_lv)))
        lo = max(lo, 1e-6)
    except Exception:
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
    L = [f"🎯 **昨日の合図の結果 {dR:+.1f}R**（{n}回・資金で約 {dR * lo:+.2f}〜{dR * hi:+.2f}%）　目標 1日 {GOAL_DAY_PCT:.0f}% {'✅ 達成' if ok else '未達'}"]
    need = GOAL_DAY_PCT / hi                       # 達成とみなす R (今の張りの大きい方で換算。2026-12-09)
    if not ev.empty:
        m0 = (jst.normalize() - pd.Timedelta(days=jst.day - 1)).tz_localize(None)
        mdays = pd.bdate_range(m0, (now - pd.Timedelta(hours=16)).normalize().tz_localize(None), tz="UTC")   # 終わった取引日 (日本時間 翌1時まで) だけ
        if len(mdays):
            pm = per.reindex(mdays, fill_value=0)
            hit = int((pm >= need).sum())
            L.append(f"　**ノルマ達成率 今月 {hit}/{len(mdays)}日 ({hit / len(mdays):.0%})**・今月の合計 {pm.sum():+.1f}R（資金で約 {pm.sum() * lo:+.2f}〜{pm.sum() * hi:+.2f}% / 中目標 22%）")
        if r20 is not None:
            b20 = per.reindex(bdays, fill_value=0)
            L.append(f"　直近20営業日: 達成 {int((b20 >= need).sum())}/20日・平均 {r20:+.2f}R/日（資金で約 {r20 * lo:+.2f}〜{r20 * hi:+.2f}%/日）")
    L.append("[[GOAL_YEN]]")      # 送る直前に金額へ (口座の金額は Secret から。fxpred/sizing.py)
    L.append(f"　※達成 = その日の合図の結果が +{need:.1f}R 以上 (1回の損切り=資金の{hi:.2f}%で1%)")
    return L


_DAY = {}
_TR = {}


def _w(key) -> float:
    from . import allocator, riskauto
    return allocator.in_R(key if isinstance(key, str) else None, riskauto.base_pct(key if isinstance(key, str) else None))


def today_R(now=None) -> float | None:
    """直近24時間に送った合図の決済済みの結果 (R)。名前は互換のため today_R のまま。5分ごとに数え直す。数えられない時は None"""
    now = now or pd.Timestamp.now(tz="UTC")
    if _TR.get("t") is not None and (now - _TR["t"]).total_seconds() < 300:
        return _TR["v"]
    v = None
    try:
        from .. import scan
        ev = results(scan.load_recent())
        ev = ev[ev.t >= now - pd.Timedelta(hours=24)] if len(ev) else ev
        # 2026-12-30: 作戦ごとに張りが違うので、資金の 0.5% を 1R として重みを付けて足す (それまでは小さい張りの -1R も大きい張りの -1R も同じに数え、資金では -7R の日があった)
        v = 0.0 if ev.empty else float(sum(r * _w(k) for r, k in zip(ev.R.astype(float), ev["key"] if "key" in ev else [None] * len(ev))))   # 2026-12-09: 直近24時間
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
                tot += max(0.0, p["side"] * (p["entry"] - p["stop"])) / r0 * _w(p.get("key"))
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
        msg = f"直近24時間の損失が上限に達した ({d:+.1f}R、上限 -{DAY_R:.0f}R)。新しいチャンス通知を止める (持っている取引の決済の通知は続ける)"
    # 7日・30日の上限は今までどおりリスク統括の『警戒』として扱い、ここでは止めない (23年で止めた方が良いと確かめていないため。CLAUDE.md の方針)
    if msg is None:   # 本番の下落による全停止 (2026-12-09 停止の状態は 通常/新規停止/全停止 の3つ)
        try:
            from . import riskauto
            msg = riskauto.stop_message()
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("org.money:day_stop_riskauto", _qe)
    _DAY.update(t=now, msg=msg)
    return msg
