"""1回の張りを システムが自分で決める (2026-12-09 利用者『systemに任せる。利益を出すのはAI』)。

決め方 (人が毎回決めない。数字の根拠はすべて検証の記録):
1. 基準の張り = config/risk.json の cap_pct (作戦ごとの上限) × 縮める係数 k
   - cap_pct で合図を全部取ると 2007年以降の最大下落は約 dd_at_caps_pct % (reports/risk_drawdown.md・2026-12-04 の検証)
   - それを dd_target_pct % に収めるための係数: k = ln(1 - 目標) / ln(1 - 実際)
2. 本番の下落の段階 (通知した合図の結果を R で積み上げ、基準の張りで資金の % に直す):
   - 最高から -halve_at_pct % で 張りを半分 (自動では元に戻さない)
   - 最高から -stop_at_pct % で 全停止 (新しいチャンス通知を止める。持っている取引の見張り・決済の通知は続ける)
   - 半分・全停止の解除は人だけ (config/risk_state.json の reset_utc に解除した時刻を書く)
3. R の基準は固定 (張りを半分にしても、損失の数え方は変えない。2026-12-09 ChatGPT・Gemini の指摘)
"""
import json
import math
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
CFG = os.path.join(ROOT, "config", "risk.json")
STATE = os.path.join(ROOT, "config", "risk_state.json")

DEFAULT_AUTO = {"dd_target_pct": 30.0, "dd_at_caps_pct": 52.0, "halve_at_pct": 15.0, "stop_at_pct": 25.0}


def _cfg() -> dict:
    try:
        return json.load(open(CFG))
    except Exception:
        return {"cap_pct": {"default": 0.5}}


def auto_cfg() -> dict:
    a = dict(DEFAULT_AUTO)
    a.update(_cfg().get("auto", {}))
    return a


def shrink() -> float:
    """作戦ごとの上限 cap_pct に掛ける係数 (最大下落を目標の % に収める)"""
    a = auto_cfg()
    t, d = a["dd_target_pct"] / 100, a["dd_at_caps_pct"] / 100
    if not (0 < t < 1 and 0 < d < 1):
        return 1.0
    return min(1.0, math.log(1 - t) / math.log(1 - d))


def cap(key: str | None) -> float:
    c = _cfg().get("cap_pct", {})
    return float(c.get(key or "", c.get("default", 0.5)))


def base_pct(key: str | None = None, cap_value: float | None = None) -> float:
    """下落の段階を掛ける前の基準の張り (資金の %)"""
    return (cap_value if cap_value is not None else cap(key)) * shrink()


def _state() -> dict:
    try:
        return json.load(open(STATE))
    except Exception:
        return {}


def drawdown(ev: pd.DataFrame | None = None, since=None) -> dict:
    """本番 (通知した合図) の下落。R を固定の基準 (cap の平均 × k) で資金の % に直して数える"""
    if ev is None:
        try:
            from . import money
            from .. import scan
            ev = money.results(scan.load_recent())
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("org.riskauto:drawdown", _qe)
            return {"ok": False, "dd_pct": 0.0, "peak_R": 0.0, "now_R": 0.0}
    if ev is None or ev.empty:
        return {"ok": True, "dd_pct": 0.0, "peak_R": 0.0, "now_R": 0.0}
    ev = ev.sort_values("t")
    if since:
        s = pd.Timestamp(since)
        s = s.tz_localize("UTC") if s.tzinfo is None else s
        ev = ev[ev.t >= s]
    if ev.empty:
        return {"ok": True, "dd_pct": 0.0, "peak_R": 0.0, "now_R": 0.0}
    unit = base_pct("default") / 100           # 1R = 資金のこの割合 (固定)
    eq, peak, path = 1.0, 1.0, []
    for r in ev.R.astype(float):
        eq *= (1 + unit * r)
        peak = max(peak, eq)
        path.append(1 - eq / peak)
    cum = ev.R.astype(float).cumsum()
    return {"ok": True, "dd_pct": round(path[-1] * 100, 2), "max_dd_pct": round(max(path) * 100, 2),
            "peak_R": float(cum.max()), "now_R": float(cum.iloc[-1])}


def level(dd: dict | None = None) -> dict:
    """下落の段階: normal / halved / stopped。人が解除するまで上の段階を保つ"""
    a = auto_cfg()
    st = _state()
    dd = dd if dd is not None else drawdown(since=st.get("reset_utc"))
    worst = max(dd.get("dd_pct", 0.0), dd.get("max_dd_pct", 0.0))
    lv = "normal"
    if worst >= a["halve_at_pct"]:
        lv = "halved"
    if worst >= a["stop_at_pct"]:
        lv = "stopped"
    return {"level": lv, "factor": {"normal": 1.0, "halved": 0.5, "stopped": 0.0}[lv], "dd": dd}


def pct(key: str | None = None, cap_value: float | None = None, lv: dict | None = None) -> float:
    """今の1回の張り (資金の %)。基準 × 下落の段階"""
    lv = lv or level()
    return base_pct(key, cap_value) * lv["factor"]


def stop_message(lv: dict | None = None) -> str | None:
    lv = lv or level()
    if lv["level"] != "stopped":
        return None
    return (f"全停止: 本番の下落が最高から {lv['dd'].get('max_dd_pct', lv['dd'].get('dd_pct', 0)):.1f}% "
            f"(上限 {auto_cfg()['stop_at_pct']:.0f}%)。新しいチャンス通知を止める (持っている取引の見張り・決済の通知は続ける)。"
            "解除は人が config/risk_state.json の reset_utc に時刻を書く")


def describe(lv: dict | None = None) -> str:
    lv = lv or level()
    a = auto_cfg()
    return (f"張りはシステムが自動で決定 (最大下落 {a['dd_target_pct']:.0f}% 目標・係数 {shrink():.2f})。"
            f"本番の下落 {lv['dd'].get('dd_pct', 0):.1f}% (半分 {a['halve_at_pct']:.0f}% / 全停止 {a['stop_at_pct']:.0f}%)・段階 {lv['level']}")
