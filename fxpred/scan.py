"""毎時の監視: 相場の状態を判定し、その状態で使う作戦のシグナルが出た時だけ Discord に通知する。
python -m fxpred scan  (GitHub Actions から毎時実行。状態は state/scan.json に保存して重複通知を防ぐ)

運用ルール (RULES) は 2024-2026 年の検証で決めたもの。20年データでの確認後に見直す。
"""
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

from . import edge, fmt, notify, specialists as sp
from . import portfolio as pf
from . import regime as rg

CAPITAL = float(os.getenv("FX_CAPITAL", "1000000"))
STATE = os.getenv("FX_SCAN_STATE", "state/scan.json")
SIGNALS = os.path.join(os.path.dirname(__file__), "..", "journal", "signals.csv")
JST = "Asia/Tokyo"

# (作戦, 相場状態) -> 1回のリスク (資金に対する損失上限)。最大下落20%以内を目安に抑えた設定
RULES = {("S", "荒れ"): 0.04, ("H4", "通常"): 0.015, ("H5", "通常"): 0.01, ("H3", "通常"): 0.01, ("H3", "トレンド"): 0.015}
LABEL = {"OP": "市場の始まり (5分足・ロンドン/NY・記録のみ)", "GT": "組織F 五十日の仲値の後の売り", "GTB": "組織F 五十日の仲値に向けた買い", "S": "急変の反動 (流れの方向)", "H3": "東京レンジのロンドン抜け", "H4": "レンジ逆張り (流れの方向)", "H5": "指標発表直後の順張り",
         "SF": "急変に付いていく (流れの方向)", "TF": "流れ買い・長期", "S5": "急変の反動 (5分版・未検証)",
         "TL": "流れ×タイミング (トレンド転換ライン)", "TLB": "組織B 流れ×タイミング (5日+1日)",
         "MC": "組織C 勢いの変わり目 (MACD×流れ)", "MC4": "組織C 勢いの変わり目 (MACD×4時間足の一目)", "D1": "組織D もみ合い放れ (ADX弱 × 上の足の向き × 15分足の放れ)"}


def notify_keys() -> set:
    """通知する作戦 (config/live.json)。読めなければ一番根拠のある2つだけ"""
    try:
        return set(json.load(open(os.path.join(os.path.dirname(__file__), "..", "config", "live.json")))["notify"])
    except Exception:
        return {"SF", "S"}
RR_KEYS, RR_SEND = ("H4",), 3.0   # 損小利大の形 (利確が損切りの3倍以上) のレンジ逆張り
# 2026-11-25 外部レビューと遅れの再検証で根拠が崩れた (23年 +0.07R は偶然の範囲、1分足のある取引では -0.06R) → 通知はやめて記録だけ
RR_NOTIFY = False


def rr_guard(h: pd.DataFrame, last=40, need=10) -> tuple[bool, str]:
    """「損小利大」で送った合図の直近 last 回を、実際の値動きで答え合わせする (損切りと利確のどちらに先に触れたか、48時間まで)。
    need 回以上たまって合計がマイナスなら止める"""
    try:
        sg = pd.read_csv(SIGNALS)
    except Exception:
        return True, ""
    sg = sg[sg.conditions.astype(str).str.contains("損小利大") & (sg.sent.astype(str) == "True")].tail(last)
    rs = []
    for r in sg.itertuples():
        t0 = pd.Timestamp(r.time_utc, tz="UTC")
        w = h[h.index > t0].iloc[:48]
        if not len(w):
            continue
        risk = abs(r.entry - r.stop)
        res = None
        for hi, lo in zip(w.High, w.Low):
            if (r.side == 1 and lo <= r.stop) or (r.side == -1 and hi >= r.stop):
                res = -1.0; break
            if (r.side == 1 and hi >= r.target) or (r.side == -1 and lo <= r.target):
                res = abs(r.target - r.entry) / risk; break
        if res is None and len(w) >= 48:
            res = r.side * (w.Close.iat[-1] - r.entry) / risk
        if res is not None:
            rs.append(res)
    if len(rs) < need:
        return True, f"(この形の通知の実績 {len(rs)}回)"
    tot = sum(rs)
    return tot >= 0, f"(この形の直近{len(rs)}回の合計 {tot:+.1f}R)"
EXIT_TEXT = {"eod": "届かなければ当日 日本時間朝5時に手仕舞い", "24h": "届かなければ24時間後に手仕舞い", None: "損切りか利確まで保有 (最長48時間)"}
EXIT_VALID = {"H3": "当日 朝5時まで", "H4": "最長48時間", "H5": "24時間", "S": "最長72時間", "SF": "24時間", "TF": "流れが変わるまで (数日〜数週間)"}
RULE_FN = {"H3": pf.h_tokyo_break, "H4": pf.h_range_trend, "H5": pf.h_event_momo}


CONFIG = os.path.join(os.path.dirname(__file__), "..", "config", "notify.json")
URGENT = {"S"}   # 時間外でも送る作戦 (急変の反動)


def filters() -> dict:
    path = os.path.join(os.path.dirname(__file__), "..", "config", "filters.json")
    return json.load(open(path)) if os.path.exists(path) else {}


def awake(now_utc: pd.Timestamp, events=None) -> bool:
    """利用者が起きている時間か (config/notify.json)。指標発表の前後と、日付ごとの追加時間も含める"""
    cfg = json.load(open(CONFIG)) if os.path.exists(CONFIG) else {"start": "10:00", "end": "25:00"}
    jst = now_utc.tz_convert(JST)
    def minutes(hhmm): h, m = map(int, hhmm.split(":")); return h * 60 + m
    # 0〜1時台は「前日の24〜25時」として扱う
    day = (jst - pd.Timedelta(hours=1)).normalize() if jst.hour < 1 else jst.normalize()
    cur = (jst - day).total_seconds() / 60
    start = minutes(cfg.get("start", "10:00"))
    for ex in cfg.get("extra", []):
        if ex.get("date") == f"{day:%Y-%m-%d}":
            start = minutes(ex.get("start", cfg["start"]))
    if start <= cur < minutes(cfg.get("end", "25:00")):
        return True
    try:   # Forex Factory の 🔴 重要指標の前後も起きている扱い
        from . import calendar as cal
        hi_ev = pd.DatetimeIndex([e["time"] for e in cal.events(("High",))])
        events = hi_ev if events is None else events.append(hi_ev)
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("scan:102", _qe)
        pass
    if events is not None and len(events):
        lo, hi = cfg.get("event_window_hours", [-1, 3])
        dt = (now_utc - events).total_seconds() / 3600
        if ((dt >= lo) & (dt <= hi)).any():
            return True
    return False


def load_recent() -> pd.DataFrame:
    d = yf.download("USDJPY=X", period="120d", interval="1h", progress=False, auto_adjust=False)
    d.columns = d.columns.get_level_values(0)
    d = d[["Open", "High", "Low", "Close"]].dropna()
    d.index = pd.to_datetime(d.index, utc=True)
    now = pd.Timestamp.now(tz="UTC")
    return d[d.index + pd.Timedelta(hours=1) <= now]  # 確定した足だけ


def context(h: pd.DataFrame) -> dict:
    """通知に使う判断材料: 時間足の方向、AIモデルの上昇確率 (4時間後)、VIX の4時間変化"""
    from . import diagnose, model, features as ft
    raw = h[["Open", "High", "Low", "Close"]]
    tech = diagnose.technical(raw)
    tf = {k: tech[k]["trend"] for k in ("15分足", "1時間足", "4時間足")}
    try:
        f = ft.build(raw, "USDJPY=X", np.log(raw.Close).diff(), horizon=4)
        m = model.train(f)
        p_up = float(model.predict_proba(m, f.tail(1)).iloc[0])
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("scan:131", _qe)
        p_up = 0.5
    try:
        v = yf.download("^VIX", period="5d", interval="1h", progress=False)["Close"].squeeze().dropna()
        vix_chg = float(v.iat[-1] - v.iat[-5])
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("scan:136", _qe)
        vix_chg = None
    return {"tf": tf, "p_up": p_up, "vix_chg": vix_chg, "tech": tech}


def shock_signal(h: pd.DataFrame, drop=2.0, lookback=24, wait=12, retrace=0.4, buffer=0.2):
    """最新の確定足が「急変後の下げ止まり (上げ止まり)」の初回なら、次の足で入るシグナルを返す"""
    n = len(h) - 1
    up = bool(h.trend_up.iat[n])
    side = 1 if up else -1   # 流れの方向に戻る反動だけ
    H, L, C, O = h.High.values, h.Low.values, h.Close.values, h.Open.values
    for i in range(n - wait, n):          # 直近 wait 時間以内に急変を検知したか
        top = H[i - lookback:i + 1].max() if side == 1 else L[i - lookback:i + 1].min()
        mv = (top - C[i]) if side == 1 else (C[i] - top)
        if mv < drop:
            continue
        ext = L[i] if side == 1 else H[i]
        for k in range(i + 1, n + 1):
            ext = min(ext, L[k]) if side == 1 else max(ext, H[k])
            turned = (C[k] > O[k] and L[k] > L[k - 1]) if side == 1 else (C[k] < O[k] and H[k] < H[k - 1])
            if turned:
                if k != n:
                    return None   # もっと前に下げ止まり済み (すでに通知対象)
                size = abs(top - ext)
                return dict(side=side, entry=C[n], stop=ext - side * buffer, target=ext + side * retrace * size,
                            note=f"24時間で{size:.2f}円の{'急落' if side == 1 else '急騰'}後、{'下げ' if side == 1 else '上げ'}止まりを確認")
        return None
    return None


def shock_alert(h: pd.DataFrame, drop=2.0):
    """下げ止まり前の予告: 急変を検知した時点で知らせる"""
    n = len(h) - 1
    hi, lo = h.High.iloc[n - 24:n + 1].max(), h.Low.iloc[n - 24:n + 1].min()
    c = h.Close.iat[n]
    if hi - c >= drop: return f"24時間で{hi - c:.2f}円の急落 (高値{hi:.2f}→{c:.2f})"
    if c - lo >= drop: return f"24時間で{c - lo:.2f}円の急騰 (安値{lo:.2f}→{c:.2f})"
    return None


def log_signal(t, key, s, conf, verdict, sent=True, conditions=""):
    """シグナルを journal/signals.csv に記録 (送らなかったものも。週次・月次の見直しで「見送りが正しかったか」も確かめる)"""
    path = os.path.join(os.path.dirname(__file__), "..", "journal", "signals.csv")
    row = {"time_utc": f"{t:%Y-%m-%d %H:%M}", "strategy": LABEL[key], "side": s["side"], "entry": round(s["entry"], 3),
           "stop": round(s["stop"], 3), "target": round(s["target"], 3) if s.get("target") else "", "confidence": conf, "verdict": verdict,
           "key": key, "sent": sent, "conditions": conditions}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def near_level(h: pd.DataFrame, side: int) -> str | None:
    """買いなら直近の安値 (下値)、売りなら直近の高値 (上値) の近く (0.25円以内) にいるか"""
    c = h.Close.iat[-1]
    for hours, name in ((24, "24時間"), (120, "5日")):
        lv = h.Low.iloc[-hours:].min() if side == 1 else h.High.iloc[-hours:].max()
        if abs(c - lv) <= 0.25:
            return f"{name}の{'安値' if side == 1 else '高値'} {lv:.2f} の近く"
    return None


def size(entry, stop, risk):
    loss_yen = CAPITAL * risk
    units = min(loss_yen / abs(entry - stop), pf.MAX_LEV * CAPITAL / entry)
    return units, loss_yen


def quick_chance(trigger, price):
    """簡易監視がチャンス候補を見つけた時の詳しい分析。信頼度が基準以上なら (タイトル, 本文, 色) を返す"""
    from .dailyplan import load_learning
    kind, level = trigger
    h = rg.prepare(load_recent())
    n = len(h) - 1
    now = pd.Timestamp.now(tz="UTC")
    state_now = rg.NAMES[h.regime.iat[n]]
    rv = sp.range_view(h, h.rsi.iat[n])
    if kind in ("near_support", "near_resistance"):
        # レンジ逆張り (H4) は「大きな流れの向き」だけ取る (検証済みの H4 と同じ)。
        # 2026-11-27 まで5分監視のこの道だけ流れの確認が抜けていて、上昇の流れの中で上値の売りを出していた。
        # 23年: 流れと逆の逆張りは 確かめ16- -0.19R / 2022- -0.16R (流れと同じ向きは 22- +0.08R)
        if (kind == "near_support") != bool(h.trend_up.iat[n]):
            print(f"(5分監視) {kind}: 大きな流れと逆向きなので見送り")
            return None
    if kind == "near_support":
        side, stop, tgt, why = 1, rv["support"] - 0.20, rv["resistance"] - 0.10, f"下値 {rv['support']:.2f} に接近"
    elif kind == "near_resistance":
        side, stop, tgt, why = -1, rv["resistance"] + 0.20, rv["support"] + 0.10, f"上値 {rv['resistance']:.2f} に接近"
    else:
        up = bool(h.trend_up.iat[n])
        side = 1 if price > level else -1
        if (side == 1) != up:
            return None   # 大きな流れと逆方向の反動は取らない (検証で成績が悪い)
        size = abs(h.Close.iloc[-24:].max() - h.Close.iloc[-24:].min())
        stop, tgt, why = level - side * 0.20, level + side * 0.4 * size, "急変後の下げ止まり (上げ止まり) を確認"
    if (tgt - price) * side <= 0.05 or (price - stop) * side <= 0.05:
        return None
    if kind != "rebound" and not awake(now, rg.st.events(h.index[-200:])):
        return None
    ctx = context(h)
    anom = edge.anomaly(h)
    n_ok, ok, ng = edge.confluence(side, ctx["tf"], f"{why}", ctx["p_up"], ctx["vix_chg"], state_now, False)
    learn = load_learning()
    views = {"急変担当": sp.shock_view(h, anom, sp.headlines(hours=6)), "レンジ担当": rv, "トレンド担当": sp.trend_view(h)}
    coord = sp.coordinate(state_now, views, learn)
    agree = 1 if coord["verdict"] == ("買い寄り" if side == 1 else "売り寄り") else \
        -1 if coord["verdict"] == ("売り寄り" if side == 1 else "買い寄り") else 0
    stop_why = edge.no_trade(h, now, state_now, ctx["tf"], anom) if kind != "rebound" else []
    serious = [w for w in stop_why if w.startswith(("重要指標", "急変の最中", "週末"))]
    score = edge.confidence(ok, agree, len(stop_why), learn.get("cond_weights"))
    send_at = learn.get("send_at_quick", edge.SEND_AT_QUICK)
    key = "S5" if kind == "rebound" else "H4"   # 5分版の反動は検証済みの S (毎時版) と別の定義なので別の名前・記録だけ (2026-11-27 監査 A2)
    if key not in notify_keys():   # 根拠の弱い作戦は記録だけ
        log_signal(now.floor("min"), key, {"side": side, "entry": price, "stop": stop, "target": tgt}, 0, "記録のみ",
                   sent=False, conditions="記録のみ")
        print(f"(記録のみ) {LABEL[key]} {'買い' if side == 1 else '売り'} {price:.3f}")
        return None
    from . import signal_audit
    _ok, _why = signal_audit.rule_ok(key, side, h)
    if not _ok:
        print(f"(合図の点検で止めた) {_why}")
        return None
    log_signal(now.floor("min"), key, {"side": side, "entry": price, "stop": stop, "target": tgt}, score,
               "見送り" if serious else "買い" if side == 1 else "売り", sent=score >= send_at,
               conditions="|".join(x.split(" ")[0] for x in ok))
    if score < send_at:
        print(f"(簡易監視の候補 {why}: 信頼度{score}で見送り)")
        return None
    from . import positions
    rel = positions.conflict(side)
    if rel == "same":
        print(f"(同じ向きを保有中のため重複して出さない) {why}")
        return None
    if rel == "opposite":
        ng = ["保有中の取引と逆向き。先に保有中を決済するか検討"] + list(ng)
    try:   # 5分監視の AI の読みが逆向きなら、注意として必ず書く (11/27 は AI が「上昇圧力強め」なのに売りを送った)
        _q = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "journal", "quick_ai.csv")).iloc[-1]
        if pd.Timestamp(_q.time_utc, tz="UTC") > now - pd.Timedelta(minutes=15) and float(_q.view30) * side <= -0.3:
            ng = [f"5分監視のAIは逆向きの見方 ({float(_q.view30):+.1f}: {_q.state})"] + list(ng)
    except Exception as e:
        print("5分監視のAIの読みを確かめられませんでした:", e)
    reasons = [why] + [x for x in ok if not x.startswith(("相場状態", "価格帯"))]
    _blk, _notes = signal_audit.gate(side, entry=price, stop=stop, target=tgt)
    _cb, _ct = signal_audit.cost_gate(price, stop)
    _notes = [_ct] + _notes
    if _cb:
        _blk, _notes = True, [_ct]
    if _blk:
        print("(最終関門で止めた) " + " / ".join(_notes))
        return None
    title, body = fmt.signal(side, price, stop, tgt, score, reasons, [x for x in ng] + stop_why + _notes[:3],
                             f"{now.tz_convert(JST):%m/%d %H:%M} から最長48時間", serious)
    if not serious and not __import__("fxpred.org.mode", fromlist=["x"]).paused("統括補佐"):   # 統括補佐AI (Gemini・検証中)
        from .org import aide
        _ad = aide.check(side, price, stop, tgt, LABEL[key], reasons, list(ng) + stop_why, h)
        if _ad:
            body = body.replace("※AIの分析であり", _ad + "\n※AIの分析であり", 1)
    pos = None if serious else (side, price, stop, tgt, key)
    return title, body, (16776960 if serious else 5763719), pos


def _ai_cause(anom: dict, h) -> str:
    """急変の原因を Gemini (無料枠) に見出しから推定させる。呼べなければ空"""
    try:
        from .org import gem
        heads = sp.headlines(hours=3)[:25]
        if not heads:
            return ""
        lines = "\n".join(f"- {(x['time'] + pd.Timedelta(hours=9)):%H:%M} {x['title']}" for x in heads)
        r = gem.call("急変の原因", f"ドル円が急に{'上がった' if anom.get('move', 0) > 0 else '下がった'} (今 {h.Close.iat[-1]:.2f})。"
                     f"直近3時間の見出し:\n{lines}\n見出しだけから原因を推定する。JSON だけ: "
                     '{"cause": "原因30字以内 (分からなければ不明)", "intervention": 0〜1 (為替介入の可能性), '
                     '"follow": "続きやすい/戻りやすい/不明", "why": "30字以内"}')
        if not isinstance(r, dict):
            return ""
        return (f"【AIの推定 (Gemini)】原因: {r.get('cause', '不明')} / 介入の可能性 {float(r.get('intervention', 0)):.0%} / "
                f"{r.get('follow', '不明')} ({r.get('why', '')})\n\n")
    except Exception as e:
        print("急変の原因の推定のエラー:", e)
        return ""


def run(dry=False):
    h = rg.prepare(load_recent())
    n = len(h) - 1
    t = h.index[n]
    state_now = rg.NAMES[h.regime.iat[n]]
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    msgs = []
    try:   # 見張り中の合図の点検: 作戦の条件と食い違っていたら、時間外でも取り消しを知らせる
        from . import signal_audit
        msgs += signal_audit.review_open(h, dry=dry)
    except Exception as e:
        print("見張り中の合図の点検のエラー:", e)
    try:   # 通知する作戦「流れ買い・長期」(研究の関数 quest.fam_trend をそのまま使う)
        if "TF" in notify_keys():
            from . import live_flow
            msgs += live_flow.check(st, dry=dry)
    except Exception as e:
        print("流れ買いのエラー:", e)
    try:   # 点検部隊 (毎時): 決めたとおりに動いているか。新しい問題は1日1回知らせる
        from . import inspector
        msgs += inspector.run(h, deep=False, dry=dry)
    except Exception as e:
        print("点検部隊のエラー:", e)
    # 相場状態の変化
    if st.get("regime") != state_now and (state_now == "荒れ" or awake(pd.Timestamp.now(tz="UTC"))):
        MEAN = {"通常": "レンジになりやすい。下値・上値の近くを待つ", "トレンド": "一方向に動きやすい。押し目・戻りを待つ",
                "荒れ": "急な動き。下げ止まり・上げ止まりを確認してから"}
        msgs.append(("info", f"相場の状態: {st.get('regime', '-')} → {state_now}",
                     f"USD/JPY {h.Close.iat[n]:.2f}　{MEAN[state_now]}"))
        st["regime"] = state_now
    # 急変の予告
    anom = edge.anomaly(h)
    if anom.get("level") and st.get("alert_key") != f"{anom['level']}-{t:%Y-%m-%d}" and (anom["level"] == "急変" or awake(pd.Timestamp.now(tz="UTC"))):
        msgs.append(("wait", f"⚠️ {'急騰' if anom['move'] > 0 else '急落'} USD/JPY {h.Close.iat[n]:.2f} ({anom['level']})",
                     f"USD/JPY {h.Close.iat[n]:.2f}円。{anom['text']}。\n\n【急変担当の見立て】\n" +
                     "\n".join("・" + x for x in sp.shock_view(h, anom, sp.headlines(hours=6))["lines"]) + "\n\n"
                     + _ai_cause(anom, h) +
                     "まだ入らないでください。原因 (介入・指標・要人発言・リスク回避) の確認をおすすめします。\n"
                     "流れの方向へ戻る下げ止まり (上げ止まり) を確認したら、反動狙いのシグナルを送ります。"))
        st["alert_key"] = f"{anom['level']}-{t:%Y-%m-%d}"
    # 売買シグナル
    is_awake = awake(pd.Timestamp.now(tz="UTC"), rg.st.events(h.index[-200:]))
    sigs = []
    if ("S", state_now) in RULES:
        s = shock_signal(h)
        if s: sigs.append(("S", s))
    for key, fn in RULE_FN.items():
        if (key, state_now) not in RULES:
            continue
        r = fn(h, n)
        if r:
            side, stop, tgt, trail = r
            sigs.append((key, dict(side=side, entry=h.Close.iat[n], stop=stop, target=tgt, note=EXIT_TEXT.get(trail, "損切りか利確まで保有"))))
    is_awake = awake(pd.Timestamp.now(tz="UTC"), rg.st.events(h.index[-200:]))
    now = pd.Timestamp.now(tz="UTC")
    # データ監視部隊・資金管理部隊: データの異常や損失の上限なら、新しく入る合図は送らない (1日1回だけ知らせる)
    try:
        from .org import health as _hl, money as _mn
        hc, lm = _hl.check(h, now), _mn.limits(h, now)
        block = (not hc["ok"]) or lm["stop"]
        if block and sigs:
            why = hc["problems"] + ([lm["text"]] if lm["stop"] else [])
            print("(新しく入らない) " + " / ".join(why))
            k = f"block-{(now + pd.Timedelta(hours=9)):%Y%m%d}"
            if st.get("block_key") != k:
                msgs.append(("wait", "⛔ 新しく入らない (データ監視・資金管理)", "\n".join("・" + x for x in why) +
                             "\n合図は出ていますが送りません。保有中の決済の通知は続けます。"))
                st["block_key"] = k
            for key, s_ in sigs:
                log_signal(t, key, s_, 0, "見送り(停止中)", sent=False, conditions="停止中")
            sigs = []
    except Exception as e:
        print("データ監視・資金管理のエラー:", e)
    ctx = context(h) if (sigs or anom.get("level")) else None
    for key, s in sigs:
        sig_id = f"{key}-{t:%Y%m%d%H}"
        if sig_id in st.get("sent", []):
            continue
        if key not in notify_keys():   # 根拠の弱い作戦は記録だけ (2026-11-27 利用者の承認)
            log_signal(t, key, s, 0, "記録のみ", sent=False, conditions="記録のみ")
            st.setdefault("sent", []).append(sig_id)
            print(f"(記録のみ) {LABEL[key]} {'買い' if s['side'] == 1 else '売り'} {s['entry']:.3f}")
            continue
        if not is_awake and key not in URGENT:
            print(f"(時間外のため送らない) {LABEL[key]}")
            st.setdefault("sent", []).append(sig_id)
            continue
        level = near_level(h, s["side"])
        n_ok, ok, ng = edge.confluence(s["side"], ctx["tf"], level, ctx["p_up"], ctx["vix_chg"], state_now, True)
        stop_why = edge.no_trade(h, now, state_now, ctx["tf"], anom) if key not in URGENT else []
        flt = filters()
        serious = [w for w in stop_why if w.startswith(("重要指標", "急変の最中", "週末"))] if flt.get("ノートレード判定", True) else []
        if not flt.get("警戒事項の減点", True):
            stop_why_pen = []
        else:
            stop_why_pen = stop_why
        views = {"急変担当": sp.shock_view(h, anom, sp.headlines(hours=12)), "レンジ担当": sp.range_view(h, h.rsi.iat[n]),
                 "トレンド担当": sp.trend_view(h)}
        from .dailyplan import load_learning
        learn = load_learning()
        coord = sp.coordinate(state_now, views, learn)
        lead = coord["lead"]
        agree = 1 if coord["verdict"] == ("買い寄り" if s["side"] == 1 else "売り寄り") else \
            -1 if coord["verdict"] == ("売り寄り" if s["side"] == 1 else "買い寄り") else 0
        score = edge.confidence(ok, agree, len(stop_why_pen), learn.get("cond_weights"))
        verdict = "ノートレード推奨" if serious else f"{'買い' if s['side'] == 1 else '売り'}"
        # 理由: そろった条件を、利用者に意味のある言葉に (作戦名は出さない)
        reasons = [x for x in ok if not x.startswith(("作戦シグナル", "相場状態"))]
        reasons = [x.replace("AIモデル (", "AIモデル (").split("、ただし")[0].rstrip(")") + (")" if "(" in x else "") for x in reasons]
        if any(x.startswith("作戦シグナル") for x in ok):
            reasons.append("過去の検証で成績の良かった値動きのパターンが発生")
        lv = views[lead]["lines"][0] if lead == "レンジ担当" else None
        if lv: reasons.append(lv.split(" / レンジ内")[0])
        # 介入警戒: 円安けん制が段階3以上 (断固たる措置・あらゆる手段) の時のドル円の買い。2026-12-03 検証 (けん制の時期 2022・2023・2024・2026夏の買いの合図):
        #  流れ買い (TF) 7回 -0.40R (ふだん +0.82R、4期のうち3期マイナス) → 止める。急変に付いていく (SF) 15回 +0.65R (ふだん +0.08R)・
        #  急変の反動 (S) 12回 -0.02R (ふだん -0.13R) → 止める根拠が無いので送り、注意を書く (利用者の方針: 検証で不利な時だけ止める)
        iv_note = None
        if s["side"] == 1:
            try:
                from .org import analysts as _an
                _iv = _an.intervention_now(sp.headlines(query="為替介入 OR 財務官 OR 財務相", hours=48) + sp.headlines(hours=24))
                if _iv["stage"] >= 3 and key != "TF":
                    iv_note = f"🇯🇵 介入警戒中 (段階{_iv['stage']}): 実弾介入では数十pips 一気に下がり、損切りが滑ることがある。損切り注文は必ず入れる"
                elif _iv["stage"] >= 3:
                    print(f"(介入警戒のため買いの合図は送らない: 段階{_iv['stage']} {_iv['reason'][:40]})")
                    log_signal(t, key, s, 0, "見送り(介入警戒)", sent=False, conditions="介入警戒")
                    st.setdefault("sent", []).append(sig_id)
                    continue
            except Exception as e:
                print("介入警戒の確認のエラー:", e)
        strength_against = False
        if key == "S":   # 急変の反動: ドルか円の強さが逆向きなら注意 (急変の研究からの注意。S そのものでは未検証なので注意書きのみ)
            try:
                from .org import strength as _stg
                strength_against = _stg.against(s["side"], _stg.now(h.Close))
            except Exception as _qe:
                __import__("fxpred.quiet", fromlist=["note"]).note("scan:446", _qe)
                pass
        from . import positions as _pp
        if key in _pp.TRAIL:
            reasons.append("出口: 利確の値は目安。伸ばす取引なので、1R進んだら損切りを引き上げ続ける (その都度通知)")
        cautions = [x for x in ng if not x.startswith("作戦シグナル")] + stop_why
        if iv_note:
            cautions = [iv_note] + cautions
        if strength_against:
            cautions = ["ドルか円の強さが逆向き (過去はこの形の成績が悪い)"] + cautions
        exit_h = {"eod": "本日 朝5時まで", "24h": "24時間", None: "48時間"}
        valid = EXIT_VALID.get(key, "48時間")
        from . import positions as _pos
        rel = _pos.conflict(s["side"])
        # 通知管理: 3時間以内に同じ向きの合図を送っていれば、まとめて1回にする (別の作戦でも)
        try:
            _sg = pd.read_csv(SIGNALS)
            _sg = _sg[(_sg.sent.astype(str) == "True") & (_sg.side == s["side"]) &
                      (pd.to_datetime(_sg.time_utc, utc=True) >= t - pd.Timedelta(hours=3))]
            if len(_sg) and not rel:
                rel = "same"
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("scan:465", _qe)
            pass
        if rel == "same":
            print(f"(同じ向きを保有中か、3時間以内に送ったため重複して出さない) {LABEL[key]}")
            st.setdefault("sent", []).append(sig_id)
            continue
        if rel == "opposite":
            cautions = ["保有中の取引と逆向き。先に保有中を決済するか検討"] + cautions
        title, body = fmt.signal(s["side"], s["entry"], s["stop"], s.get("target"), score, reasons, cautions,
                                 f"{t.tz_convert(JST):%m/%d %H:%M} から{valid}", serious, key=key if key in notify_keys() else None)
        try:   # 信頼度の数字だけでは強く見えすぎるので、この作戦の過去の実績 (23年) を正直に添える
            _ss = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config", "strategy_stats.json")))["stats"].get(key)
            if _ss:
                body = body.replace("━━━━━━━━━━", f"過去の実績: この作戦は23年で{_ss['n']}回・勝率{_ss['win']:.0%}・1回平均{_ss['R']:+.2f}R"
                                    f" (2016年以降 {_ss['R16']:+.2f}R)\n━━━━━━━━━━", 1)
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("scan:480", _qe)
            pass
        if key == "S":   # 遅れの検証 (2026-11-27、1分足・S の定義そのもの): 0分 +0.12R / 15分 +0.06R / 30分 +0.07R / 60分 +0.02R → 15分で見送り
            body = body.replace("通知から60分を過ぎたら見送り", "通知から15分を過ぎたら見送り")
        send_at = learn.get("send_at", edge.SEND_AT)
        skip = score < send_at and key not in URGENT
        # 損小利大の形 (利確が損切りの RR_SEND 倍以上) のレンジ逆張りは、信頼度が低くても送る
        # (23年で平均+0.07R・2022年以降+0.5R)。直近の成績がマイナスなら自動で止める
        rr = abs(s["target"] - s["entry"]) / max(abs(s["entry"] - s["stop"]), 1e-9) if s.get("target") else 0
        big_rr = key in RR_KEYS and rr >= RR_SEND and not serious
        if skip and big_rr and RR_NOTIFY:
            g_ok, g_txt = rr_guard(h)
            if g_ok:
                skip = False
                title, body = fmt.signal(s["side"], s["entry"], s["stop"], s.get("target"), score,
                                         reasons + [f"損小利大の形: 利益の幅が損切りの{rr:.1f}倍。過去23年の同じ形は勝率約3割でも平均プラス"
                                                    f" (2022年以降は特に良い)。{g_txt}"], cautions,
                                         f"{t.tz_convert(JST):%m/%d %H:%M} から{valid}", serious)
            else:
                print(f"(損小利大の形だが直近の成績がマイナスのため送らない: {g_txt})")
        try:   # 合図の点検: 作戦の名前どおりの条件を満たしていなければ送らない
            from . import signal_audit
            _ok, _why = signal_audit.rule_ok(key, s["side"], h)
            if not _ok:
                print(f"(合図の点検で止めた) {_why}")
                skip = True
        except Exception as e:
            print("合図の点検のエラー:", e)
        tags = "|".join(x.split(" ")[0] for x in ok) + ("|損小利大" if big_rr else "") + ("|強さ逆" if strength_against else "")
        log_signal(t, key, s, score, verdict, sent=not skip, conditions=tags)
        if skip:
            print(f"(チャンスと判断しないため送らない: 信頼度{score}{'、担当AIと逆向き' if agree < 0 else ''}) {LABEL[key]}")
            st.setdefault("sent", []).append(sig_id)
            continue
        try:   # 最終関門: 点検部隊の問題があれば止める。監査AIの指摘は注意に必ず書く
            from . import signal_audit as _sa
            _blk, _notes = _sa.gate(s["side"], key=key, entry=s["entry"], stop=s["stop"], target=s.get("target"))
            _cb, _ct = _sa.cost_gate(s["entry"], s["stop"])
            _notes = [_ct] + _notes
            if _cb:
                _blk, _notes = True, [_ct]
            if _blk:
                print("(最終関門で止めた) " + " / ".join(_notes))
                log_signal(t, key, s, score, "見送り(点検)", sent=False, conditions="点検")
                st.setdefault("sent", []).append(sig_id)
                continue
            if _notes:
                body = body.replace("━━━━━━━━━━", "━━━━━━━━━━\n" + "\n".join("⚠️ " + x for x in _notes[:3]), 1)
        except Exception as e:
            print("最終関門のエラー:", e)
        if not serious and not __import__("fxpred.org.mode", fromlist=["x"]).paused("統括補佐"):   # 統括補佐AI (Gemini・検証中) の最終確認を1行添える。合図は止めない
            from .org import aide
            _ad = aide.check(s["side"], s["entry"], s["stop"], s.get("target") or s["entry"] + s["side"] * 2 * abs(s["entry"] - s["stop"]),
                             LABEL[key], reasons, cautions, h)
            if _ad:
                body = body.replace("※AIの分析であり", _ad + "\n※AIの分析であり", 1)
        msgs.append(("wait" if serious else "ready", title, body))
        if not serious and not dry:
            from . import positions
            tg = s["target"] if s.get("target") else s["entry"] + s["side"] * 2 * abs(s["entry"] - s["stop"])
            positions.add(s["side"], s["entry"], s["stop"], tg, key, int(t.timestamp()) + 3600, atr=float(h.atr.iat[n]))
        st.setdefault("sent", []).append(sig_id)
        st["sent"] = st["sent"][-200:]
    try:
        rv = sp.range_view(h, h.rsi.iat[n])
        lv_path = os.path.join(os.path.dirname(STATE) or ".", "levels.json")
        json.dump({"support": rv["support"], "resistance": rv["resistance"], "regime": state_now,
                   "trend_up": bool(h.trend_up.iat[n]), "time": f"{t:%Y-%m-%d %H:%M}"}, open(lv_path, "w"), ensure_ascii=False)
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("scan:548", _qe)
        pass
    try:   # 影の運用 (通知しない新しい作戦の記録)
        from . import shadow
        for x in shadow.check(h):
            print(f"(影の運用) {x['strategy']} {'買い' if x['side'] == 1 else '売り'} {x['entry']}")
    except Exception as e:
        print("影の運用のエラー:", e)
    try:   # 指標のサプライズ度 (発表直後の反応) を記録
        from .org import surprise
        for x in surprise.record():
            print(f"(指標の反応) {x['title']} 15分 {x['move15_pips']:+.1f}pips (普段の{x['surprise_x']}倍)")
    except Exception as e:
        print("指標の反応の記録のエラー:", e)
    try:   # AI の組織 (影の運用: 記録だけ。通知は変えない)
        from .org import meeting
        res = meeting.log(h)
        print(f"(AIの組織) {res['verdict']} {res['overall']:+.2f}")
        try:
            from .org import groq as _gq
            if os.getenv("GROQ_API_KEY") and not _gq._load().get("model"):
                _ms = _gq.models()      # 接続の確認 (モデル一覧は無料枠の回数に入らない)
                print(f"(補助AI) Groq 接続OK: 使えるモデル {len(_ms)}個 (先頭 {_ms[0] if _ms else '-'})")
            print("(補助AI)", _gq.status())
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("scan:572", _qe)
            pass
        try:   # 調査班 (Groq): 相談役の依頼と定番の調べもの。次の会議の中身に入る
            from .org import research as _rs
            _rr = _rs.run()
            if _rr:
                print(f"(調査班) {len(_rr)}件: " + " / ".join(f"{x['query']}→{x['summary'][:25]}" for x in _rr[:3]))
        except Exception as e:
            print("調査班のエラー:", e)
        try:   # ユーロドル・ユーロ円の見張り (軽い・厳しめ・記録だけ。通知しない)
            from .org import eurwatch as _ew
            _on = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config", "pairs.json"))).get("eur", True)
            for _x in (_ew.run(dry=dry) if _on else []):
                print(f"(ユーロの影の運用) {_x['rule']} {_x['side']} {_x['price']}")
        except Exception as e:
            print("ユーロの見張りのエラー:", e)
            __import__("fxpred.heartbeat", fromlist=["beat"]).beat("ユーロの見張り", False, f"{type(e).__name__} {e}")
        try:   # 30〜90分後に重要指標があれば、予想と紙の上で試す作戦を1回だけ知らせる
            from . import eventsim
            fc = eventsim.forecast(h, res)
            if fc and st.get("eventsim_fc") != fc[0]:
                msgs.append(("info", fc[0], fc[1]))
                st["eventsim_fc"] = fc[0]
        except Exception as e:
            print("指標の予想のエラー:", e)
    except Exception as e:
        print("AIの組織のエラー:", e)
    try:   # 相場の状況の定期報告 (日本時間 12・15・18・21・24時): 合図が無くても「見ていて、こう判断している」を伝える
        jn = pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=9)
        slot = f"{jn:%Y-%m-%d}-{jn.hour}"
        now_req = os.getenv("FX_STATUS_NOW") == "1"     # 利用者が「今すぐ相場の分析を送って」と頼んだ時 (fx-auto の status)
        if (now_req or (jn.hour in (12, 15, 18, 21, 0) and jn.weekday() < 5 + (jn.hour == 0) and st.get("status_slot") != slot)) and not dry:
            from .org import meeting as _mt
            res_ = _mt.final(h)
            c_ = h.Close
            ev_ = []
            try:
                sg_ = pd.read_csv(SIGNALS)
                sg_ = sg_[pd.to_datetime(sg_.time_utc, utc=True) >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=3)]
                ev_ = [f"{r.strategy} {'買い' if r.side == 1 else '売り'} {'送った' if str(r.sent) == 'True' else '見送り (' + str(r.verdict) + ')'}"
                       for r in sg_.itertuples()]
            except Exception as _qe:
                __import__("fxpred.quiet", fromlist=["note"]).note("scan:612", _qe)
                pass
            # 2026-12-03 利用者『相場の状況も見やすく』: 値動き・流れ・強さ・注意・指標・材料・合図/保有 を1行ずつ。
            # 統括AI・点検・AI の無料枠などシステムの連絡は入れない (システムの連絡の通知先へ)
            import re as _re
            p3, p24 = (c_.iat[-1] - c_.iat[-4]) * 100, (c_.iat[-1] - c_.iat[-25]) * 100
            B = [f"📈 **値動き**　3時間 {p3:+.0f}pips ／ 24時間 {p24:+.0f}pips　(相場: {state_now})"]
            try:
                from . import live_tl as _lt
                _fb = _lt.flow_brief()
                if _fb:
                    B.append(f"🧭 **流れ**　{_fb[0]}")
            except Exception as _qe:
                __import__("fxpred.quiet", fromlist=["note"]).note("scan:status_flow", _qe)
            try:
                from .org import strength as _sg
                _sl = _sg.line()
                _d4 = _re.search(r"ドルの強さ:.*?4時間 ([+-][\d.]+) \(([^)]+)\)", _sl)
                _y4 = _re.search(r"円の強さ:.*?4時間 ([+-][\d.]+) \(([^)]+)\)", _sl)
                _lead = _re.search(r"→ (.+)", _sl)
                if _d4 and _y4:
                    B.append(f"💪 **強さ (4時間)**　ドル {_d4.group(2)}・円 {_y4.group(2)}" + (f" → {_lead.group(1).replace('直近4時間は', '')}" if _lead else ""))
            except Exception as _qe:
                __import__("fxpred.quiet", fromlist=["note"]).note("scan:status_strength", _qe)
            for _w, _y in res_["risk"]["items"][:2]:
                B.append(f"⚠️ **{_w}**　{str(_y)[:50]}")
            try:
                from . import calendar as _cal
                _ev = _cal.upcoming(pd.Timestamp.now(tz="UTC"), 24, ("High",))
                B.append("📅 **次の重要指標**　" + (" / ".join(f"{e['time'].tz_convert('Asia/Tokyo'):%m/%d %H:%M} {'米' if e['country'] == 'USD' else '日'}{e['title']}" for e in _ev[:2]) if _ev else "24時間以内はなし"))
            except Exception as _qe:
                __import__("fxpred.quiet", fromlist=["note"]).note("scan:status_cal", _qe)
            try:
                from .org import research as _rs
                _nw = [x.split(": ", 1)[-1].split(" (確かさ")[0] for x in _rs.recent(hours=6, n=2)]
                if _nw:
                    B.append("📰 **材料**")
                    B += [f"　・{x[:45]}" for x in _nw]
            except Exception as _qe:
                __import__("fxpred.quiet", fromlist=["note"]).note("scan:status_news", _qe)
            _sent = [x for x in ev_ if "送った" in x]
            B += ["━━━━━━━━━━",
                  "🔔 **合図 (3時間)**　" + (" / ".join(x.replace(" 送った", "") for x in _sent) if _sent else "なし") + (f" (見送り {len(ev_) - len(_sent)}件)" if len(ev_) > len(_sent) else ""),
                  "📌 **保有中**　" + __import__("fxpred.positions", fromlist=["x"]).summary()]
            body_ = "\n".join(B)
            msgs.append(("info", f"📋 {jn:%H}時の相場　USD/JPY {c_.iat[-1]:.2f}", body_))
            st["status_slot"] = slot
    except Exception as e:
        print("定期報告のエラー:", e)
    st["last_run"] = datetime.now(timezone.utc).isoformat(timespec="minutes")
    st["last_bar"] = f"{t:%Y-%m-%d %H:%M}"
    st["price"] = round(float(h.Close.iat[n]), 3)
    for kind, title, body in msgs:
        print(f"[{kind}] {title}\n{body}\n")
        if not dry and kind == "ready":   # 通知管理: 足が確定してから送るまでの遅れを記録 (監査AIが見る)
            try:
                lp = os.path.join(os.path.dirname(SIGNALS), "latency.csv")
                delay = (pd.Timestamp.now(tz="UTC") - (t + pd.Timedelta(hours=1))).total_seconds() / 60
                pd.DataFrame([{"time_utc": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}", "title": title[:40],
                               "delay_min": round(delay, 1)}]).to_csv(lp, mode="a", header=not os.path.exists(lp), index=False)
            except Exception as _qe:
                __import__("fxpred.quiet", fromlist=["note"]).note("scan:662", _qe)
                pass
        if not dry:
            color = {"ready": 5763719, "wait": 16776960, "info": 9807270}[kind]
            notify.send(title, body, color=color)
    if not msgs:
        print(f"{t:%Y-%m-%d %H:%M} UTC 状態={state_now} 価格={h.Close.iat[n]:.2f} シグナルなし")
    os.makedirs(os.path.dirname(STATE) or ".", exist_ok=True)
    json.dump(st, open(STATE, "w"), ensure_ascii=False, indent=1)
    return st
