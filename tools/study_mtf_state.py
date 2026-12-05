"""仮説3: 相場の状態で『今の組織A (損切り15分足1ATR)』と『損切りを狭く (5分足1ATR)』を切り替える (2026-12-05)。
状態はその合図の時点で確定している値だけ (後知恵なし)。決まりは作る期間 (〜2015) だけで選び、確かめる期間 (2016〜) で確かめる。
使い方: python tools/study_mtf_state.py <作業フォルダ (mtf.pkl がある所)>"""
import sys, pickle
import numpy as np, pandas as pd
from numba import njit

sys.path.insert(0, ".")
S = sys.argv[1]
res = pickle.load(open(S + "/mtf.pkl", "rb"))
m = res["m1"]; d15, d5 = res["15min"], res["5min"]
for _d in (m, d15, d5):
    _d.index = _d.index.as_unit("ns")
O, H, L, C = (m[k].values.astype(np.float64) for k in ("Open", "High", "Low", "Close"))
TM = m.index.asi8
NS = 60_000_000_000
COST = 0.004


@njit(cache=True)
def walk(O, H, L, C, TM, i0, s, e, r, trail, be, hold_ns):
    stop = e - s * r; best = e; tend = TM[i0] + hold_ns; n = len(O)
    for i in range(i0, n):
        if TM[i] >= tend:
            return i, O[i]
        if s == 1:
            if L[i] <= stop:
                return i, min(O[i], stop) if i > i0 else stop
            if H[i] > best:
                best = H[i]
            if best - e >= be * r and stop < e:
                stop = e
            if best - trail > stop:
                stop = best - trail
        else:
            if H[i] >= stop:
                return i, max(O[i], stop) if i > i0 else stop
            if L[i] < best:
                best = L[i]
            if e - best >= be * r and stop > e:
                stop = e
            if best + trail < stop:
                stop = best + trail
    return n - 1, C[n - 1]


# 状態 (15分足の確定時点で分かる値)
c15 = d15.Close
atr = d15.atr
st = pd.DataFrame(index=d15.index)
st["atr_pips"] = atr * 100
st["atr_rank"] = atr.rolling(96 * 20, min_periods=96 * 5).rank(pct=True)            # 直近20日の中での高さ
st["rng24"] = (c15.rolling(96).max() - c15.rolling(96).min()) * 100                    # 24時間の値幅 (終値)
st["eff"] = (c15 - c15.shift(48)).abs() / c15.diff().abs().rolling(48).sum()          # 半日の効率 (一方向に動いたか)
a5_on15 = d5.atr.resample("15min", label="left", closed="left").last().reindex(d15.index)   # 15分足の最後の5分足の ATR
st["r5"] = a5_on15 / atr                                                               # 5分足ATR / 15分足ATR
st["slope3d"] = (c15 - c15.shift(96 * 3)).abs() / atr                                 # 3日の流れの強さ (ATR何個分)
jh = ((d15.index + pd.Timedelta(hours=9)).hour).values
act = (jh >= 10) | (jh < 1)
idx = np.where((d15.sig.values != 0) & act & (d15.atr.values > 0))[0]
s5_t = d5.index.asi8; a5 = d5.atr.values

rows = []
for i in idx:
    s = int(d15.sig.values[i]); T = d15.index.asi8[i] + 15 * NS; A15 = atr.values[i]
    j = int(np.searchsorted(s5_t, T - 5 * NS, "right")) - 1
    a5n = a5[j]
    i0 = int(np.searchsorted(TM, T, "left"))
    if i0 >= len(O) or TM[i0] - T > 30 * NS or not a5n > 0:
        continue
    e = O[i0]
    out = {"time": pd.Timestamp(T, tz="UTC"), "side": s, "hour": jh[i]}
    for name, r in (("A", A15), ("B", a5n)):
        k, x = walk(O, H, L, C, TM, i0, s, e, r, 4 * A15, 2.0, 24 * 60 * NS)
        out[name] = s * (x - e) / r - COST / r
        out[name + "_exit"] = TM[k]
    out.update({c: st[c].values[i] for c in st.columns})
    rows.append(out)
t = pd.DataFrame(rows).dropna()
t["y"] = t.time.dt.year
t["diff"] = t.B - t.A
t.to_pickle(S + "/mtf_state.pkl")
bld, chk = t[t.y <= 2015], t[t.y >= 2016]
print(f"合図 {len(t)}回 (作る {len(bld)} / 確かめ {len(chk)})")
print(f"全部 A: 作る {bld.A.mean():+.3f} 確かめ {chk.A.mean():+.3f} / 全部 B: 作る {bld.B.mean():+.3f} 確かめ {chk.B.mean():+.3f}")

# 1) 状態ごとに B-A の差 (5分位)。作る期間で境目を決め、同じ境目を確かめる期間に当てる
print("\n状態ごとの B-A (5つに分けた。境目は作る期間で決める)")
for c in st.columns:
    qs = bld[c].quantile([.2, .4, .6, .8]).values
    b = np.digitize(bld[c], qs); k = np.digitize(chk[c], qs)
    lb = " ".join(f"{bld['diff'][b == q].mean():+.3f}" for q in range(5))
    lk = " ".join(f"{chk['diff'][k == q].mean():+.3f}" for q in range(5))
    print(f"{c:9s} 境目 {np.round(qs, 2)}\n   作る   {lb}\n   確かめ {lk}")

# 2) 作る期間だけで最良の切り替え (1つの状態・上/下の境目) を選ぶ
best = None
for c in st.columns:
    for q in np.linspace(.1, .9, 17):
        th = bld[c].quantile(q)
        for hi in (True, False):
            use = (bld[c] >= th) if hi else (bld[c] < th)
            v = np.where(use, bld.B, bld.A).mean()
            if best is None or v > best[0]:
                best = (v, c, th, hi, q)
v, c, th, hi, q = best
use_k = (chk[c] >= th) if hi else (chk[c] < th)
print(f"\n作る期間で選んだ切り替え: {c} {'>=' if hi else '<'} {th:.3f} (作る期間の{q:.0%}点) の時は B、それ以外は A")
print(f"  作る {v:+.3f} (A {bld.A.mean():+.3f}) / 確かめ {np.where(use_k, chk.B, chk.A).mean():+.3f} (A {chk.A.mean():+.3f})・B を使う割合 確かめ {use_k.mean():.0%}")
for yy in (2016, 2019, 2022, 2025):
    w = chk[(chk.y >= yy) & (chk.y < yy + 3)]; u = (w[c] >= th) if hi else (w[c] < th)
    print(f"  {yy}-{yy + 2}: 切り替え {np.where(u, w.B, w.A).mean():+.3f} / A {w.A.mean():+.3f} / B {w.B.mean():+.3f}")

# 3) 直近の成績で選ぶ (その時点までに決着した直近 N 回で B と A のどちらが良かったか)
print("\n直近の成績で切り替え (決着済みの取引だけ使う)")
tt = t.sort_values("time").reset_index(drop=True)
for N in (20, 50, 100, 200):
    pick = []
    for i in range(len(tt)):
        now = tt.time.asi8[i] if hasattr(tt.time, "asi8") else tt.time.values[i].astype("int64")
        done = tt.iloc[max(0, i - N * 2):i]
        done = done[done.B_exit.values <= tt.time.iloc[i].value]
        done = done.tail(N)
        pick.append(len(done) >= N // 2 and done["diff"].mean() > 0)
    tt["pick"] = pick
    r = np.where(tt.pick, tt.B, tt.A)
    y = tt.y.values
    print(f"  直近{N:3d}回: 作る {r[y <= 2015].mean():+.3f} / 確かめ {r[y >= 2016].mean():+.3f} / 2022- {r[y >= 2022].mean():+.3f} (A {tt.A[y >= 2022].mean():+.3f})・B の割合 {tt.pick.mean():.0%}")
