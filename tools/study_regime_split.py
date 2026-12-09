"""次の段階 3 (2026-12-10): 本番の作戦 (組織A=TL・組織C=MC・MC4) が、相場の状態 (regime.py の 荒れ/トレンド/通常) ごとにどれだけ稼ぐかを23年で測る。
状態は合図の時点で確定していた1時間足のもの (合図の時刻の1つ前の足・後知恵なし。週次の gateaudit.by_regime と同じそろえ方)。
状態ごとに『その状態では止める』を作る期間 (〜2015) と確かめる期間 (2016〜) の両方で比べる。止める決まりは両方で良くなる時だけ候補にする (CLAUDE.md)。
出口は本番と同じ: 損切り 1ATR (15分足。MC は最低5pips)・2R で建値・最も伸びた値から 4ATR 後ろで追いかけ・最長24時間 (MC は日本時間0時の早い方)。往復の費用 0.4pips。
使い方: python tools/study_regime_split.py [data/m1 のある所。既定は ./data/m1]   結果は reports/regime_split.md"""
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, ".")
from fxpred import explore as ex, flowtiming as ft, m1data, macd_live, regime as rg  # noqa: E402

NS = 60_000_000_000
COST = 0.004


@njit(cache=True)
def walk(O, H, L, C, TM, i0, s, e, r, trail, be, hold_ns):
    stop = e - s * r; best = e; tend = TM[i0] + hold_ns; n = len(O)
    for i in range(i0, n):
        if TM[i] >= tend:
            return O[i]
        if s == 1:
            if L[i] <= stop:
                return min(O[i], stop) if i > i0 else stop
            if H[i] > best:
                best = H[i]
            if best - e >= be * r and stop < e:
                stop = e
            if best - trail > stop:
                stop = best - trail
        else:
            if H[i] >= stop:
                return max(O[i], stop) if i > i0 else stop
            if L[i] < best:
                best = L[i]
            if e - best >= be * r and stop > e:
                stop = e
            if best + trail < stop:
                stop = best + trail
    return C[n - 1]


def main():
    m = m1data.load(pair="USDJPY")
    m.index = m.index.as_unit("ns")
    O, H, L, C = (m[k].values.astype(np.float64) for k in ("Open", "High", "Low", "Close"))
    TM = m.index.asi8
    d = ex.bars(tf="15min", src=m.copy())
    ft.PER_DAY = 96
    sigs = {"TL": ft.trendline_signal(d, big=3.0, mid=0.5), "TLB": ft.trendline_signal(d, big=5.0, mid=1.0)}
    sigs.update(macd_live.signals(d))
    h1 = ex.bars(tf="1h", src=m.copy())
    reg = rg.label(h1)
    jh = ((d.index + pd.Timedelta(hours=9)).hour).values
    win = {"TL": (jh >= 8) | (jh < 1), "TLB": (jh >= 10) | (jh < 1), "MC": (jh >= 10) | (jh < 1), "MC4": (jh >= 10) | (jh < 1)}
    atr = d.atr.values
    rows = []
    for key, sg in sigs.items():
        for i in np.where((sg != 0) & win[key] & (atr > 0))[0]:
            T = d.index.asi8[i] + 15 * NS
            i0 = int(np.searchsorted(TM, T, "left"))
            if i0 >= len(O) or TM[i0] - T > 30 * NS:
                continue
            s, e, A = int(sg[i]), O[i0], atr[i]
            t = pd.Timestamp(T, tz="UTC")
            if key == "MC":     # 本番どおり: 損切り幅は最低5pips (live_tl.MIN_ATR)・日本時間0時か24時間の早い方で手じまう (positions.MIDNIGHT)
                A = max(A, 0.05)
                jst = t + pd.Timedelta(hours=9)
                mid = (jst.normalize() + pd.Timedelta(days=1) - pd.Timedelta(hours=9))
                hold = min(24 * 60 * NS, int((mid - t).value))
            else:
                hold = 24 * 60 * NS
            x = walk(O, H, L, C, TM, i0, s, e, A, 4 * A, 2.0, hold)
            rows.append({"key": key, "time": t, "R": s * (x - e) / A - COST / A,
                         "reg": reg.get(t.floor("h") - pd.Timedelta(hours=1), "?")})
    t = pd.DataFrame(rows)
    t["y"] = t.time.dt.year
    t["相場"] = t.reg.map(rg.NAMES).fillna("不明")
    t["期間"] = np.where(t.y <= 2015, "作る", "確かめ")
    out = ["# 本番の作戦 × 相場の状態 (23年・後知恵なし)", "",
           f"作成 {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC。tools/study_regime_split.py。往復 0.4pips 込み。作る = 〜2015 / 確かめ = 2016〜", ""]
    days = t.time.dt.normalize().nunique()
    for key, g in t.groupby("key"):
        out += [f"## {key} (全 {len(g)}回・平均 {g.R.mean():+.3f}R・勝率 {(g.R > 0).mean():.0%})", "",
                "| 相場 | 作る 回数 | 作る 平均R | 作る 勝率 | 確かめ 回数 | 確かめ 平均R | 確かめ 勝率 | 2022- 平均R |", "|---|---|---|---|---|---|---|---|"]
        for r_, gg in g.groupby("相場"):
            b, k, z = gg[gg.期間 == "作る"], gg[gg.期間 == "確かめ"], gg[gg.y >= 2022]
            out.append(f"| {r_} | {len(b)} | {b.R.mean():+.3f} | {(b.R > 0).mean():.0%} | {len(k)} | {k.R.mean():+.3f} | {(k.R > 0).mean():.0%} | {z.R.mean():+.3f} |")
        out += ["", "その状態だけ止めた場合の1日あたりの合計R (今のまま → 止めた時)。両方の期間で良くなる時だけ候補:", ""]
        for r_ in sorted(g.相場.unique()):
            res = []
            for per in ("作る", "確かめ"):
                gp = g[g.期間 == per]
                nd = gp.time.dt.normalize().nunique()
                res.append((gp.R.sum() / nd, gp[gp.相場 != r_].R.sum() / nd))
            ok = all(b > a for a, b in res)
            out.append(f"- {r_} を止める: 作る {res[0][0]:+.3f} → {res[0][1]:+.3f} / 確かめ {res[1][0]:+.3f} → {res[1][1]:+.3f} R/日"
                       + (" ← 両方で良くなる (候補)" if ok else ""))
        out.append("")
    out.append(f"(日数 {days})")
    os.makedirs("reports", exist_ok=True)
    open("reports/regime_split.md", "w").write("\n".join(out) + "\n")
    t.to_pickle("/tmp/regime_split.pkl")
    # 通知に『今の相場の状態で、この作戦は23年でどうだったか』を書くための表 (止めるためではなく、判断の材料)
    import json
    st = {"note": "tools/study_regime_split.py の結果 (23年・往復0.4pips・後知恵なし)。通知に書く参考の数字。止める決まりには使っていない", "made": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}"}
    for (key, r_), gg in t.groupby(["key", "相場"]):
        k = gg[gg.期間 == "確かめ"]
        st.setdefault(key, {})[r_] = {"n": int(len(gg)), "R": round(float(gg.R.mean()), 3), "win": round(float((gg.R > 0).mean()), 3),
                                      "R_check": round(float(k.R.mean()), 3), "n_check": int(len(k))}
    json.dump(st, open("config/regime_stats.json", "w"), ensure_ascii=False, indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        m1data.DIR = sys.argv[1]
    main()
