"""部署ごとの本番の成績表と、評価の決まり (2026-12-08 組織の問題 ⑤⑥⑦)。

決まり (SYSTEM.md・CLAUDE.md にも書く):
- 部署の良し悪しは、本番 (通知したもの + 記録だけのもの) の回数が MIN_JUDGE 回に届くまで判断しない。
  入れ替え (通知する部署を変える・止める) の提案は MIN_SWAP 回から。少ない回数の結果は偶然の幅が大きい (1回の R の散らばり 約2.8R)
- 23年の検証が無い部署 (AI の判断など、過去に戻して確かめられないもの) は、まず紙の上 (通知しない記録) で MIN_SWAP 回を集める
- 目標 (1日 資金の1%) との差は、作戦の1日の期待値で測って毎週報告する。足りない分を量や損切り幅で埋めない (CLAUDE.md)
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
MIN_JUDGE = 30
MIN_SWAP = 50
DEPTS = {"TL": "組織1・A部", "TLB": "組織1・B部", "MC": "組織1・C部 (MACD)", "MC4": "組織1・C部 (4時間足の一目)",
         "D1": "組織1・D部", "OP": "組織1・E部 (記録だけ)", "GT": "組織1・F部 仲値の後の売り", "GTB": "組織1・F部 仲値に向けた買い",
         "U": "あなたの取引"}
NOTIFY = ("TL", "TLB", "MC", "MC4", "D1")
COMBINED_DAY_R = 0.19     # 組織A・B (同じ向きは1つ) + F の 2004〜2026年の1日の平均。往復 0.5pips・F は 0.4pips・合図の3分後・発表の滑り込み (2026-12-29)
#                           それまでの 0.41 は、通知しない重なりの取引まで数えた古い値


def trades() -> pd.DataFrame:
    p = os.path.join(ROOT, "journal", "closed.csv")
    c = pd.read_csv(p, dtype={"id": str})
    c = c[~c.result.astype(str).str.contains("取り消し")].copy()
    c["key"] = c.id.str.split("-").str[0]
    c["risk_pips"] = pd.to_numeric(c.risk_pips, errors="coerce")
    c = c[c.risk_pips > 0]
    c["R"] = c.pips / c.risk_pips
    c["t"] = pd.to_datetime(c.opened, utc=True, errors="coerce")
    return c


def _stats() -> dict:
    try:
        return json.load(open(os.path.join(ROOT, "config", "strategy_stats.json")))["stats"]
    except Exception:
        return {}


def report() -> list[str]:
    c = trades()
    st = _stats()
    L = [f"決まり: {MIN_JUDGE}回までは良し悪しを判断しない・入れ替えの提案は{MIN_SWAP}回から (少ない回数は偶然の幅が大きい)"]
    for k, name in DEPTS.items():
        x = c[c.key == k]
        if x.empty and k not in NOTIFY:
            continue
        n = len(x)
        s = st.get(k, {})
        past = f"・23年 {s['R']:+.2f}R (作る {s.get('R_build', float('nan')):+.2f} / 確かめ {s.get('R_check', float('nan')):+.2f})" if "R" in s else "・23年の検証なし"
        if n == 0:
            L.append(f"{name}: まだ0回{past}")
            continue
        win = (x.R > 0.05).mean()
        rest = f"判断まで あと{MIN_JUDGE - n}回" if n < MIN_JUDGE else (f"入れ替えの判断まで あと{MIN_SWAP - n}回" if n < MIN_SWAP else "判断できる回数")
        L.append(f"{name}: {n}回 合計 {x.R.sum():+.2f}R・平均 {x.R.mean():+.2f}R・勝率 {win:.0%}{past}・{rest}")
    # A〜F の組み合わせ: 他の部署と同じ向きが1時間以内に重なった取引と、単独の取引
    f = c[c.key.isin(["TL", "TLB", "MC", "MC4", "D1", "OP", "GT", "GTB"])].sort_values("t")
    if len(f) >= 2:
        both = []
        for r in f.itertuples():
            o = f[(f.key != r.key) & (f.side == r.side) & ((f.t - r.t).abs() <= pd.Timedelta(hours=1))]
            both.append(len(o) > 0)
        f = f.assign(both=both)
        a, b = f[f.both], f[~f.both]
        L.append(f"組み合わせ: 他の部署と同じ向きが重なった時 {len(a)}回 {a.R.mean() if len(a) else float('nan'):+.2f}R・単独 {len(b)}回 "
                 f"{b.R.mean() if len(b) else float('nan'):+.2f}R (回数が{MIN_JUDGE}回に届くまで参考)")
    try:   # 組織2〜4・研究室の作戦 (記録だけ。fxpred/org2plus.py)
        from .. import org2plus
        sc = org2plus.score()
        for r in sc.itertuples():
            n = int(r.回数)
            rest = f"判断まで あと{MIN_JUDGE - n}回" if n < MIN_JUDGE else (f"相談まで あと{MIN_SWAP - n}回" if n < MIN_SWAP else "判断できる回数")
            label = "研究室の作戦 (旧組織2)" if r.org == "組織2" else r.name
            L.append(f"{label} (記録だけ): {n}回 合計 {r.合計R:+.2f}R・平均 {r.平均R:+.2f}R・{rest}")
        from . import allround
        L += allround.report()
    except Exception as e:
        L.append(f"組織2〜4: 成績を作れず ({str(e)[:40]})")
    try:
        L += replay_gap()
    except Exception as e:
        L.append(f"本番と再現の差: 作れず ({str(e)[:40]})")
    L += goal_gap()
    return L


def replay_gap(days: int = 7) -> list[str]:
    """本番と、同じ期間・同じ15分足で作戦をそのまま再現した成績の差 (2026-12-08 利用者『最近成果あげれてないの謎』)。
    11/30〜12/02 は再現 +14R・本番 -0.4R で、差は決済の決まりの違い (古い追いかけ 2ATR・見張りから消えた不具合・動いた後の見送り) だった。
    差が大きい時は、合図ではなく決済・見送り・見張りの違いを疑う"""
    from .. import breakout_live, explore as ex, flowtiming as ft, live_tl, macd_live, million as mi
    raw = live_tl._bars15()
    if raw is None:
        return ["本番と再現の差: 15分足を取れず"]
    d = ex.bars(tf=None, src=raw.copy())
    d = d[d.atr > 0]
    jh = d.jst_h.values
    act = (jh >= 10) | (jh < 1)
    mc = macd_live.signals(d)
    sig = {"TL": ft.trendline_signal(d, big=3.0, mid=.5), "TLB": ft.trendline_signal(d, big=5.0, mid=1.0),
           "MC": mc["MC"], "MC4": mc["MC4"], "D1": breakout_live.signals(d)["D1"]}
    t0 = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    c = trades()
    L = []
    for k, sg in sig.items():
        sg = np.asarray(sg).copy()
        sg[:2500] = 0
        t = mi.trades(d, sg, k, sl=1.0, tp=0.0, trail=4.0, be=2.0, hold=96, act=act)
        t = t[(t.time >= t0) & (t.exit_time <= d.index[-1])]
        live = c[(c.key == k) & (c.t >= t0)]
        gap = live.R.sum() - t.R.sum()
        L.append(f"{DEPTS[k]}: 再現 {len(t)}回 {t.R.sum():+.1f}R / 本番 {len(live)}回 {live.R.sum():+.1f}R"
                 + (f" → 差 {gap:+.1f}R。決済・見送り・見張りの違いを調べる" if abs(gap) >= 2 else ""))
    return [f"本番と再現の差 (直近{days:.0f}日・同じ15分足・同じ決まり): " + " / ".join(L)]


def goal_gap() -> list[str]:
    """目標 (1日 資金の1%) と作戦の力の差 (⑦)。差は作戦の力で埋め、量・損切り幅では埋めない"""
    from . import money
    lo, hi = money.USER_RISK
    need_lo, need_hi = 1.0 / hi, 1.0 / lo
    cap = json.load(open(os.path.join(ROOT, "config", "risk.json")))["cap_pct"]
    return [f"目標との差: 1日 資金の1% には、1回の損を資金の{lo:g}〜{hi:g}% (あなたの設定) とすると 1日 +{need_lo:.2f}〜{need_hi:.2f}R が必要。"
            f"今の作戦の重ねた力は 23年で 1日 約 +{COMBINED_DAY_R:.2f}R (組織A・B・F、同じ向きは1つ・費用込み)。"
            f"検証の上限 (A・B {cap['TL']:g}%) で張ると 1日 約 {COMBINED_DAY_R * cap['TL']:.2f}% で、目標の約{COMBINED_DAY_R * cap['TL']:.0%}",
            "差は作戦の力 (1日の期待値) を上げて埋める。量や損切り幅を広げては埋めない (利用者の方針)"]


if __name__ == "__main__":
    print("\n".join(report()))
