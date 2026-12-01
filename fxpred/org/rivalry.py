"""2つの組織の競争 (利用者の構想 2026-11-29): 組織A (流れ 3日+半日) と組織B (流れ 5日+1日) が両方ともチャンスを通知し、成果を様々な面で比べる。
材料は、実際に通知した合図を見張りが決済した記録 (journal/closed.csv: TL- と TLB- の取引) と、通知の時の相場の環境 (journal/rivalry_env.csv)。
評価 (収益性だけで高く評価しない):
 ① 収益性 (合計R・1回平均=期待値・pips) ② 安定性 (週ごとのぶれ・プラスの週の割合・最大連敗) ③ リスク (最大の落ち込み・最悪の1回・損益比率・落ち込み当たりの利益)
 ④ 再現性 (23年の検証との差) ⑤ 効率 (取引あたり・すぐ損切りになった無駄な取引の割合)
 環境別 (トレンド/レンジ・荒れ/静か・状態が良い/それ以外) と得意分野の認定、長期 (全期間) と短期 (直近4週) の順位を分ける。
 回数が少ないうちは順位を決めない (偶然で決めない)。組織の入れ替え・通知の停止はしない (利用者が判断する)"""
import json
import os

import numpy as np
import pandas as pd
from fxpred import jlog as _jlog   # 記録は最後に足すだけ (前の行に触らない)

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
J = lambda *p: os.path.join(ROOT, *p)
ENV = J("journal", "rivalry_env.csv")
NAMES = {"TL": "組織A (流れ 3日+半日)", "TLB": "組織B (流れ 5日+1日)"}
MIN_N = 30          # これより少ない間は順位・認定を出さない


def record_env(key: str, t: pd.Timestamp, d: pd.DataFrame, state: str) -> None:
    """通知した時の相場の環境を残す (live_tl から呼ぶ)。判断は確定した足まで"""
    c = d.Close
    n = 96 * 3
    er = float(abs(c.iat[-1] - c.iat[-n]) / c.diff().abs().iloc[-n:].sum()) if len(c) > n else np.nan   # 3日の効率比 (1に近いほど一方向)
    atr_rank = float(d.atr.rank(pct=True).iat[-1])                                                        # 60日の中での値幅の位置
    row = {"key": key, "opened": f"{t:%Y-%m-%d %H:%M}", "state": state, "er3d": round(er, 3), "atr_rank": round(atr_rank, 2)}
    old = pd.read_csv(ENV) if os.path.exists(ENV) else pd.DataFrame()
    _jlog.append(ENV, pd.DataFrame([row]))


def trades() -> pd.DataFrame:
    p = J("journal", "closed.csv")
    if not os.path.exists(p):
        return pd.DataFrame()
    c = pd.read_csv(p, dtype={"id": str})
    c["key"] = c.id.str.split("-").str[0]
    c = c[c.key.isin(NAMES)].copy()
    if c.empty:
        return c
    c["R"] = pd.to_numeric(c.pips, errors="coerce") / pd.to_numeric(c.get("risk_pips"), errors="coerce").replace(0, np.nan)
    c["t"] = pd.to_datetime(c.opened, utc=True)
    c["dur_h"] = (pd.to_datetime(c.closed, utc=True) - c.t).dt.total_seconds() / 3600
    if os.path.exists(ENV):
        e = pd.read_csv(ENV)
        c = c.merge(e, on=["key", "opened"], how="left")
    return c.dropna(subset=["R"])


def metrics(g: pd.DataFrame) -> dict:
    R = g.R.values
    if len(R) == 0:
        return {"n": 0}
    cum = np.cumsum(R); dd = float((cum - np.maximum.accumulate(np.r_[0, cum])[1:]).min())
    wk = g.set_index("t").R.resample("W").sum()
    streak = mx = 0
    for r in R:
        streak = streak + 1 if r <= 0 else 0; mx = max(mx, streak)
    gain, loss = R[R > 0].sum(), -R[R <= 0].sum()
    stats = json.load(open(J("config", "strategy_stats.json")))["stats"]
    r23 = stats.get(g.key.iat[0], {}).get("R")
    return {"n": len(R), "sumR": R.sum(), "avgR": R.mean(), "pips": g.pips.sum(), "win": (R > 0).mean(),
            "wk_sd": wk.std() if len(wk) > 1 else np.nan, "wk_pos": (wk > 0).mean() if len(wk) else np.nan, "streak": mx,
            "maxdd": dd, "worst": R.min(), "pf": gain / loss if loss else np.inf, "eff": R.sum() / abs(dd) if dd else np.inf,
            "gap23": R.mean() - r23 if r23 is not None else np.nan, "waste": ((R <= -0.9) & (g.dur_h < 1)).mean(),
            "t": R.mean() / (R.std(ddof=1) / np.sqrt(len(R))) if len(R) > 2 and R.std() > 0 else np.nan}


def _envs(c: pd.DataFrame) -> dict:
    if "er3d" not in c:
        return {}
    # 区切りは23年の15分足の分布から (3日の効率比: 上位3割 0.09 以上 / 下位3割 0.033 未満)
    return {"トレンド相場 (3日の効率比 上位3割)": c.er3d >= 0.09, "レンジ相場 (3日の効率比 下位3割)": c.er3d < 0.033,
            "荒れた相場 (値幅 上位3割)": c.atr_rank >= 0.7, "静かな相場 (値幅 下位3割)": c.atr_rank <= 0.3,
            "状態が良い時 (ボリンジャー・移動平均線)": c.state == "good"}


def report() -> list[str]:
    c = trades()
    if c.empty:
        return ["2つの組織の競争: まだ決済した取引がありません (組織A・B とも通知した合図の決済を待っています)"]
    out = []
    m = {k: metrics(c[c.key == k]) for k in NAMES}
    for k, x in m.items():
        if not x["n"]:
            out.append(f"・{NAMES[k]}: まだ0回"); continue
        out.append(f"・{NAMES[k]}: {x['n']}回 合計 {x['sumR']:+.1f}R ({x['pips']:+.0f}pips) 1回平均 {x['avgR']:+.2f}R 勝率 {x['win']:.0%}")
        out.append(f"  安定性: 週ごとのぶれ {x['wk_sd']:.1f}R・プラスの週 {x['wk_pos']:.0%}・最大連敗 {x['streak']}回 / リスク: 最大の落ち込み {x['maxdd']:.1f}R・"
                   f"最悪の1回 {x['worst']:+.1f}R・損益比率 {x['pf']:.2f}・落ち込み当たりの利益 {x['eff']:.2f}")
        out.append(f"  再現性: 23年の検証との差 {x['gap23']:+.2f}R / 効率: すぐ損切りの無駄な取引 {x['waste']:.0%}")
    a, b = m["TL"], m["TLB"]
    if min(a.get("n", 0), b.get("n", 0)) < MIN_N:
        out.append(f"順位: まだ決めない (両方 {MIN_N}回以上になってから。今 A {a.get('n', 0)}回 / B {b.get('n', 0)}回)")
    else:
        ca, cb = c[c.key == "TL"].R, c[c.key == "TLB"].R
        diff = cb.mean() - ca.mean(); se = np.sqrt(ca.var() / len(ca) + cb.var() / len(cb))
        tt = diff / se if se else 0
        lead = "組織B" if diff > 0 else "組織A"
        out.append(f"長期の順位 (全期間): {lead} が1回平均 {abs(diff):.2f}R 上 (t={tt:+.1f}、" + ("偶然では説明しにくい差" if abs(tt) >= 2 else "まだ偶然の範囲") + ")")
        recent = c[c.t >= c.t.max() - pd.Timedelta(days=28)]
        ra, rb = recent[recent.key == "TL"].R, recent[recent.key == "TLB"].R
        if len(ra) >= 5 and len(rb) >= 5:
            out.append(f"短期の順位 (直近4週): {'組織B' if rb.mean() > ra.mean() else '組織A'} (A {ra.mean():+.2f}R {len(ra)}回 / B {rb.mean():+.2f}R {len(rb)}回)。短期の結果で長期の評価は変えない")
        # 総合: 収益性だけにしない (期待値・安定・リスク・効率の勝ち数)
        pts = {"期待値": b["avgR"] > a["avgR"], "安定 (プラスの週)": b["wk_pos"] > a["wk_pos"], "落ち込みの小ささ": b["maxdd"] > a["maxdd"],
               "連敗の少なさ": b["streak"] < a["streak"], "損益比率": b["pf"] > a["pf"], "無駄の少なさ": b["waste"] < a["waste"]}
        out.append("項目ごとの勝ち: " + " / ".join(f"{k} {'B' if v else 'A'}" for k, v in pts.items()))
    # 環境別と得意分野の認定
    envs = _envs(c)
    for name, mask in envs.items():
        g = c[mask.fillna(False)]
        ga, gb = g[g.key == "TL"].R, g[g.key == "TLB"].R
        if len(ga) + len(gb) == 0:
            continue
        line = f"・{name}: A {ga.mean() if len(ga) else 0:+.2f}R ({len(ga)}回) / B {gb.mean() if len(gb) else 0:+.2f}R ({len(gb)}回)"
        if min(len(ga), len(gb)) >= 10:
            line += f" → 得意: {'組織B' if gb.mean() > ga.mean() else '組織A'}"
        else:
            line += " (10回ずつ たまるまで認定しない)"
        out.append(line)
    return out
