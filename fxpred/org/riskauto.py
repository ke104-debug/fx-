"""1回の張りを システムが自分で決める (2026-12-09 利用者『systemに任せる。利益を出すのはAI』)。

決め方 (人が毎回決めない。数字の根拠はすべて検証の記録):
1. 基準の張り = config/risk.json の cap_pct (作戦ごとの上限) × 縮める係数 k
   - cap_pct で合図を全部取ると 2007年以降の最大下落は約 dd_at_caps_pct % (reports/risk_drawdown.md・2026-12-04 の検証)
   - それを dd_target_pct % に収めるための係数: k = ln(1 - 目標) / ln(1 - 実際)
2. 本番の下落の段階 (通知した合図の結果を R で積み上げ、基準の張りで資金の % に直す):
   - 最高から -halve_at_pct % で 張りを半分 (自動では元に戻さない)
   - 最高から -stop_at_pct % で 全停止 (新しいチャンス通知を止める。持っている取引の見張り・決済の通知は続ける)
   - 半分・全停止の解除は人だけ (config/risk_state.json の reset_utc に解除した時刻を書く)
3. R の基準は固定 (張りを半分にしても、損失の数え方は変えない。2026-12-09 ChatGPT・Gemini の指摘)。合図は作戦ごとの基準の張りで数える
4. あなたの取引の下落 (2026-12-24 見直し1): 口座の見積もり (sizing.account_drawdown = Secret の金額 + 普段の通貨数で持った登録済みの取引) で数える。
   見積もれない時 (Secret が無い・読めない) は、1回の損切り = 資金の FALLBACK_USER_PCT % と大きめに仮定して数える (小さく見積もって止まらないのを防ぐ)。
   半分・全停止に達したら journal/risk_latch.json に段階だけ残す (金額・% は書かない)。Secret の金額を書き換えても、人が解除するまで段階は下がらない
"""
import json
import math
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
CFG = os.path.join(ROOT, "config", "risk.json")
STATE = os.path.join(ROOT, "config", "risk_state.json")

LATCH = os.path.join(ROOT, "journal", "risk_latch.json")
FALLBACK_USER_PCT = 2.0      # 利用者の以前の設定 2〜3% の小さい方
RANK = {"normal": 0, "halved": 1, "stopped": 2}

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
    from . import allocator                 # 2026-12-30 配分は毎週自動 (A部・B部・五十日)。対象でない作戦は今までの決め方
    r = allocator.size_R(key)
    if r is not None:
        return r * allocator.UNIT_PCT
    return (cap_value if cap_value is not None else cap(key)) * shrink()


def _state() -> dict:
    try:
        return json.load(open(STATE))
    except Exception:
        return {}


def drawdown(ev: pd.DataFrame | None = None, since=None, unit_pct: float | None = None) -> dict:
    """本番 (通知した合図) の下落。R を、作戦ごとの基準の張り (cap × k) で資金の % に直して数える。unit_pct を渡すと全部その張りで数える
    (2026-12-24 見直し1: それまでは全部 0.243% で数え、組織A・B は実際の張りの3分の2しか数えていなかった)"""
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
    tcol = "tc" if "tc" in ev else "t"             # 決済の時刻があれば、その順で数える
    ev = ev.sort_values(tcol)
    if since:
        s = pd.Timestamp(since)
        s = s.tz_localize("UTC") if s.tzinfo is None else s
        ev = ev[ev[tcol] >= s]
    if ev.empty:
        return {"ok": True, "dd_pct": 0.0, "peak_R": 0.0, "now_R": 0.0}
    if unit_pct is not None:                    # 1R = 資金のこの割合 (固定)
        units = [unit_pct / 100] * len(ev)
    else:
        units = [base_pct(k if isinstance(k, str) else None) / 100 for k in (ev["key"] if "key" in ev else [None] * len(ev))]
    eq, peak, path = 1.0, 1.0, []
    for r, unit in zip(ev.R.astype(float), units):
        eq *= max(1 + unit * r, 0.0)
        peak = max(peak, eq)
        path.append(1 - eq / peak)
    cum = ev.R.astype(float).cumsum()
    return {"ok": True, "dd_pct": round(path[-1] * 100, 2), "max_dd_pct": round(max(path) * 100, 2),
            "peak_R": float(cum.max()), "now_R": float(cum.iloc[-1])}


def user_results() -> pd.DataFrame:
    """利用者が実際に入った取引 (key U。登録は約定価格だけ) の結果を R で。R = 動いた pips ÷ 登録時の損切り幅。
    数量・金額は使わない (公開リポジトリに残さない利用者の方針)。取り消し (約定していなかった) は入らない"""
    import os
    p = os.path.join(os.path.dirname(__file__), "..", "..", "journal", "closed.csv")
    if not os.path.exists(p):
        return pd.DataFrame(columns=["t", "R"])
    c = pd.read_csv(p, dtype=str)
    c = c[c.id.str.startswith("U-")]
    pips, risk = pd.to_numeric(c.pips, errors="coerce"), pd.to_numeric(c.risk_pips, errors="coerce")
    out = pd.DataFrame({"t": pd.to_datetime(c.closed, utc=True, errors="coerce"), "R": pips / risk.where(risk > 0)}).dropna()
    return out


def user_drawdown(since=None) -> dict:
    """利用者の口座の下落 (%)。口座の見積もりがあればそれで、無ければ 1R = FALLBACK_USER_PCT % と仮定して数える"""
    try:
        from .. import sizing
        a = sizing.account_drawdown(since)
        if a is not None:
            return dict(a, how="口座の見積もり")
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.riskauto:account_drawdown", _qe)
    return dict(drawdown(user_results(), since=since, unit_pct=FALLBACK_USER_PCT), how=f"口座の見積もりが無いため1回{FALLBACK_USER_PCT:g}%と仮定")


def _latched(since=None) -> str:
    """前に達した段階 (人が解除した時刻より後のものだけ)"""
    try:
        d = json.load(open(LATCH))
        if d.get("level") in RANK and (not since or pd.Timestamp(d["since_utc"]) >= pd.Timestamp(since).tz_localize(None)):
            return d["level"]
    except FileNotFoundError:
        pass
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.riskauto:latch", _qe)
    return "normal"


def _latch(lv: str) -> None:
    try:
        json.dump({"note": "張りの半分・全停止に達した段階だけを残す (金額・% は書かない)。解除は人が config/risk_state.json の reset_utc に時刻を書く",
                   "level": lv, "since_utc": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}"}, open(LATCH, "w"), ensure_ascii=False, indent=1)
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.riskauto:latch_write", _qe)


def level(dd: dict | None = None) -> dict:
    """下落の段階: normal / halved / stopped。人が解除するまで上の段階を保つ。
    2026-12-10 (Gemini との議論): 合図の成績だけでは、利用者が負けの合図ばかり乗った時に実口座だけが沈むのに気づけない。
    → 利用者が実際に入った取引 (登録した約定価格と決済価格) の下落も同じ物差しで数え、悪い方で段階を決める"""
    a = auto_cfg()
    st = _state()
    dd = dd if dd is not None else drawdown(since=st.get("reset_utc"))
    try:
        du = user_drawdown(st.get("reset_utc"))
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.riskauto:user_dd", _qe)
        du = {}
    dd = dict(dd, user_dd_pct=du.get("dd_pct", 0.0), user_max_dd_pct=du.get("max_dd_pct", 0.0), user_how=du.get("how", ""))
    worst = max(dd.get("dd_pct", 0.0), dd.get("max_dd_pct", 0.0), dd["user_dd_pct"], dd["user_max_dd_pct"])
    lv = "normal"
    if worst >= a["halve_at_pct"]:
        lv = "halved"
    if worst >= a["stop_at_pct"]:
        lv = "stopped"
    old = _latched(st.get("reset_utc"))
    if RANK[lv] > RANK[old]:
        _latch(lv)
    elif RANK[old] > RANK[lv]:
        lv = old
    return {"level": lv, "factor": {"normal": 1.0, "halved": 0.5, "stopped": 0.0}[lv], "dd": dd}


def pct(key: str | None = None, cap_value: float | None = None, lv: dict | None = None) -> float:
    """今の1回の張り (資金の %)。基準 × 下落の段階"""
    lv = lv or level()
    return base_pct(key, cap_value) * lv["factor"]


def stop_message(lv: dict | None = None) -> str | None:
    lv = lv or level()
    if lv["level"] != "stopped":
        return None
    # この文は公開の実行ログ・記録にも出るので、口座の下落の % は書かない (口座の量を逆算できるため。% は通知の describe だけ)
    sig = max(lv["dd"].get("max_dd_pct", 0), lv["dd"].get("dd_pct", 0))
    cause = f"合図の下落が最高から {sig:.1f}%" if sig >= auto_cfg()["stop_at_pct"] else "あなたの口座の下落 (または前に達した全停止)"
    return (f"全停止: {cause} (上限 {auto_cfg()['stop_at_pct']:.0f}%)。新しいチャンス通知を止める (持っている取引の見張り・決済の通知は続ける)。"
            "解除は人が config/risk_state.json の reset_utc に時刻を書く")


def describe(lv: dict | None = None) -> str:
    lv = lv or level()
    a = auto_cfg()
    from . import allocator
    return (f"{allocator.line()}。下落の歯止め (最大下落 {a['dd_target_pct']:.0f}% 目標・係数 {shrink():.2f})。"
            f"本番の下落 合図 {lv['dd'].get('dd_pct', 0):.1f}%・あなたの口座 {lv['dd'].get('user_dd_pct', 0):.1f}%{'' if lv['dd'].get('user_how', '口座の見積もり') == '口座の見積もり' else ' (' + lv['dd']['user_how'] + ')'} (悪い方で判定。半分 {a['halve_at_pct']:.0f}% / 全停止 {a['stop_at_pct']:.0f}%)・段階 {lv['level']}")
