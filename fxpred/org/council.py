"""合図を送る前の検討 (2026-12-04 利用者の指示: TradingAgents の仕組みを取り入れる)。売買の向きを決めるルールは変えない (通知に添えるだけ)。
1. プレモーテム: 『この取引が損切りになったら、最もありそうな理由は何か』を1〜2文。高重要度 (🔴) の指標の発表の前後は必ず付ける
   (AI が使えない時も、決まった文で必ず書く)
2. ロットのリスク判断: 攻撃型・保守型・中立型の3つの視点で、この合図の1Rを資金の何%にすべきかを短く議論し、最終的な推奨を出す。
   上限は資金管理の検証で決めた値 (config/risk.json cap_pct) を超えない (AI が何と言っても、ここで切る)
3. AI の使い分け (config/ai.json council): 議論 (軽い処理) は Groq、最終チェックは Gemini。読めない出力は REVIEW に残す
同じ作戦の直近の教訓 (org/lessons.py、最大5件) を読ませる。記録: journal/council.csv
送るのは合図の中身・作戦の成績・公開の指標の予定だけ (金額・個人の情報は送らない)"""
import json
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
LOG = os.path.join(ROOT, "journal", "council.csv")


def _json(name):
    return json.load(open(os.path.join(ROOT, "config", name)))


def cap_for(key: str) -> float:
    c = _json("risk.json")["cap_pct"]
    return float(c.get(key, c["default"]))


def _events(now: pd.Timestamp, win_min: int) -> list[dict]:
    try:
        from .. import calendar as cal
        return [e for e in cal.events(impacts=("High", "Medium")) if abs((e["time"] - now).total_seconds()) <= win_min * 60]
    except Exception as e:
        print("(合図の検討) 指標の予定を取れず:", e)
        return []


def _num(x):
    try:
        return float(x)
    except Exception:
        return None


def _facts(key, side, price, stop, reasons, now, evs, cap) -> str:
    st = {}
    try:
        st = _json("strategy_stats.json")["stats"].get(key, {})
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("council:stats", _qe)
    from .lessons import recent, _label
    from . import money
    lo, hi = money.USER_RISK
    rec = []
    try:
        cl = pd.read_csv(os.path.join(ROOT, "journal", "closed.csv"), dtype=str)
        cl = cl[cl.id.str.startswith(key + "-") & cl.risk_pips.notna()]
        r = (cl.pips.astype(float) / cl.risk_pips.astype(float)).tail(10)
        if len(r):
            rec = [f"この作戦の直近{len(r)}回の結果: 合計 {r.sum():+.1f}R ({' '.join(f'{v:+.1f}' for v in r)})"]
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("council:recent", _qe)
    ls = recent(key)
    L = [f"作戦: {_label(key)} ({key})  向き: {'買い' if side == 1 else '売り'}  入値 {price:.3f}  損切り {stop:.3f} ({abs(price - stop) * 100:.1f}pips)",
         f"時刻 (日本時間): {(now + pd.Timedelta(hours=9)):%m/%d %H:%M}",
         "合図の理由: " + " / ".join(str(x) for x in reasons if x)[:600],
         f"23年の成績: 1回平均 {st.get('R', '?')}R・勝ち {st.get('win', '?')}・負けない {st.get('nolose', '?')}・最長連敗 {st.get('max_streak', '?')}回",
         f"資金管理の検証: 合図を全部取ると数十回の連敗があり、1回の損を大きくすると資金が大きく減る。この作戦の1回の上限は資金の {cap}%。利用者の普段の設定は {lo:g}〜{hi:g}%"]
    L += rec
    if evs:
        L.append("前後の指標: " + " / ".join(f"{'🔴' if e['impact'] == 'High' else '🟠'} {(e['time'] + pd.Timedelta(hours=9)):%H:%M} {e['title']}" for e in evs))
    L.append("同じ作戦の直近の教訓: " + (" / ".join(ls) if ls else "まだ無い"))
    return "\n".join(L)


ASK = ("FX (ドル円) の合図を送る前の検討係。売買の向きは決まっているので変えない。事実:\n{facts}\n\n"
       "1. プレモーテム: この取引が損切りになったら、最もありそうな理由を1〜2文 (事実と教訓に基づく。前後に🔴の指標があれば必ず触れる)\n"
       "2. 攻撃型・保守型・中立型の3人が、この合図の1回の損を資金の何%にすべきかを、それぞれ理由30字以内で述べる (上限 {cap}%)\n"
       "3. 3人の意見をまとめた最終的な推奨 (%)\n"
       'JSON だけを返す: {{"プレモーテム": "1〜2文", "攻撃型": {{"pct": 数, "理由": ""}}, "保守型": {{"pct": 数, "理由": ""}}, '
       '"中立型": {{"pct": 数, "理由": ""}}, "推奨": 数, "推奨の理由": "40字以内"}}')
CHECK = ("FX の合図の検討の最終チェック係。別の AI の検討が、事実と矛盾していないか・具体的かを確かめ、必要なら直す。"
         "推奨は上限 {cap}% を超えない。売買の向きは変えない。\n\n事実:\n{facts}\n\n別の AI の検討:\n{draft}\n\n"
         'JSON だけを返す: {{"ok": true か false, "プレモーテム": "直した文 (直す必要が無ければ同じ文)", "推奨": 数, "コメント": "30字以内"}}')


def _valid(r) -> bool:
    if not isinstance(r, dict) or not isinstance(r.get("プレモーテム"), str) or not r["プレモーテム"].strip():
        return False
    return all(isinstance(r.get(k), dict) and _num(r[k].get("pct")) is not None for k in ("攻撃型", "保守型", "中立型")) and _num(r.get("推奨")) is not None


def run(key: str, side: int, price: float, stop: float, reasons: list, now: pd.Timestamp | None = None, dry: bool = False) -> dict:
    """戻り値: {"lines": 通知に足す行, "premortem", "pct", ...}"""
    cfg = _json("ai.json")["council"]
    now = now or pd.Timestamp.now(tz="UTC")
    cap = cap_for(key)
    evs = _events(now, int(cfg["event_window_min"]))
    high = [e for e in evs if e["impact"] == "High"]
    out = {"premortem": "", "pct": None, "views": {}, "checked": "", "by": ""}
    if cfg.get("enabled", True) and not dry:
        from . import groq, gem
        from .ai_review import log as _rv
        f = _facts(key, side, price, stop, reasons, now, evs, cap)
        r = groq.call("合図の検討", ASK.format(facts=f, cap=cap))
        by = "Groq"
        if r is not None and not _valid(r):
            _rv("合図の検討", "groq", r, kind="形が違う出力")
            r = None
        if r is None:        # Groq が使えない・読めない → Gemini に同じ検討をさせる
            r = gem.call("合図の最終確認", ASK.format(facts=f, cap=cap))
            by = "Gemini"
            if r is not None and not _valid(r):
                _rv("合図の最終確認", "gemini", r, kind="形が違う出力")
                r = None
        if r is not None:
            out.update(premortem=r["プレモーテム"].strip()[:200], by=by,
                       views={k: (min(max(_num(r[k]["pct"]), 0.0), cap), str(r[k].get("理由", ""))[:40]) for k in ("攻撃型", "保守型", "中立型")},
                       pct=min(max(_num(r["推奨"]), 0.0), cap), why=str(r.get("推奨の理由", ""))[:60])
            if by == "Groq":       # 最終チェックは Gemini
                c = gem.call("合図の最終確認", CHECK.format(cap=cap, facts=f, draft=json.dumps(r, ensure_ascii=False)[:1500]))
                if isinstance(c, dict) and isinstance(c.get("プレモーテム"), str) and _num(c.get("推奨")) is not None:
                    out.update(premortem=c["プレモーテム"].strip()[:200] or out["premortem"], pct=min(max(_num(c["推奨"]), 0.0), cap),
                               checked=("確認済み" if c.get("ok") else "直した") + (f": {str(c.get('コメント', ''))[:30]}" if c.get("コメント") else ""))
                elif c is not None:
                    _rv("合図の最終確認", "gemini", c, kind="形が違う出力")
    # 🔴 の指標の前後は、AI が使えない時も必ずプレモーテムを付ける。AI の文が指標に触れていなければ足す
    if high:
        ev = " / ".join(f"{(e['time'] + pd.Timedelta(hours=9)):%H:%M} {e['title']}" for e in high[:2])
        must = f"🔴 {ev} の発表で値が飛び、損切りまで一気に動く (滑って -1R より悪くなる) こと"
        if not out["premortem"]:
            out["premortem"] = must
        elif not any(w in out["premortem"] for w in ("指標", "発表", "雇用", "CPI", "FOMC", "統計", e_title(high))):
            out["premortem"] += f" また {must}"
    L = []
    if out["premortem"]:
        L.append(f"🔍 **損切りになるなら**: {out['premortem']}")
    if out["pct"] is not None:
        v = out["views"]
        L.append(f"⚖️ AI の会議の1回の損の推奨 (参考・張りには使わない): 資金の {out['pct']:.2f}%（攻撃型 {v['攻撃型'][0]:.2f}%・中立型 {v['中立型'][0]:.2f}%・保守型 {v['保守型'][0]:.2f}%／上限 {cap:g}%）")
        if out.get("why"):
            L.append(f"　{out['why']}" + (f"（Gemini の確認: {out['checked']}）" if out["checked"] else ""))
    else:
        L.append(f"⚖️ 1回の損の推奨: AI が使えず出せず。上限は資金の {cap:g}% (資金管理の検証)")
    out["lines"] = L
    if not dry:
        try:
            row = {"time_utc": f"{now:%Y-%m-%d %H:%M}", "key": key, "side": side, "entry": round(price, 3), "premortem": out["premortem"],
                   "pct": out["pct"], "cap": cap, "views": json.dumps({k: v[0] for k, v in out["views"].items()}, ensure_ascii=False),
                   "by": out["by"], "checked": out["checked"], "high_event": bool(high)}
            pd.DataFrame([row]).to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)
        except Exception as e:
            print("(合図の検討) 記録に失敗:", e)
    return out


def e_title(evs: list[dict]) -> str:
    return (evs[0].get("title") or "発表")[:6] if evs else "発表"
