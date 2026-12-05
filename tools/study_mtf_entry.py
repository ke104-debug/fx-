"""仮説1: 15分足の組織Aで向きを決め、入る時だけ 5分足/1分足で細かく取る。決済は 1分足でたどる。
手数料+滑り: 成行は往復 0.4pips (スプレッド0.2 + 滑り0.1×2)、指値で入る時は 0.3pips。厳しめ (×2) も出す。
1つずつ持つ (持っている間の合図は飛ばす)。日本時間10時〜翌1時の 15分足の合図だけ"""
import sys, pickle
import numpy as np, pandas as pd
from numba import njit

S = sys.argv[1]
res = pickle.load(open(S + "/mtf.pkl", "rb"))
m = res["m1"]; d15, d5, d1 = res["15min"], res["5min"], res["1min"]
for _d in (m, d15, d5, d1): _d.index = _d.index.as_unit("ns")
O, H, L, C = (m[k].values.astype(np.float64) for k in ("Open", "High", "Low", "Close"))
TM = m.index.asi8
NS = 60_000_000_000
W = int(sys.argv[2]) if len(sys.argv) > 2 else 60          # 15分足の合図の後、何分まで待つか
COSTM = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0    # 手数料の倍率


@njit(cache=True)
def walk(O, H, L, C, TM, i0, s, e, r, trail, be, hold_ns):
    """i0 の足から決済までたどる。戻り値 (決済の足, 決済の値)"""
    stop = e - s * r
    best = e
    tend = TM[i0] + hold_ns
    n = len(O)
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


def at(t_ns):
    return int(np.searchsorted(TM, t_ns, "left"))


i15 = d15.index
jh = ((i15 + pd.Timedelta(hours=9)).hour).values
act = (jh >= 10) | (jh < 1)
sig_idx = np.where((d15.sig.values != 0) & act & (d15.atr.values > 0))[0]
s5_t = d5.index.asi8; s5 = d5.sig.values; a5 = d5.atr.values
s1_t = d1.index.asi8; s1 = d1.sig.values; a1 = d1.atr.values
rng = np.random.default_rng(7)


def entry_after(T, s, tt, ss, bar_ns):
    """T 以降 W 分以内に確定する、同じ向きの短い足の合図 → (入る時刻, その足の番号)"""
    j = int(np.searchsorted(tt, T - bar_ns, "left"))
    while j < len(tt) and tt[j] + bar_ns <= T + W * NS:
        if ss[j] == s:
            return tt[j] + bar_ns, j
        j += 1
    return None, None


def atr_at(tt, aa, t_ns, bar_ns):
    """t_ns の時点で確定している最後の足の ATR"""
    j = int(np.searchsorted(tt, t_ns - bar_ns, "right")) - 1
    return aa[j] if j >= 0 else np.nan


VARS = {}   # 名前 → 取引の一覧
def add(name, rows):
    VARS.setdefault(name, []).extend(rows)


busy = {}
def run(name, T, s, ent_t, stop_d, trail_d, cost, limit=None):
    if ent_t is None or not (stop_d > 0) or busy.get(name, 0) > T:
        return
    i0 = at(ent_t)
    if i0 >= len(O) or TM[i0] - ent_t > 30 * NS:
        return
    if limit is None:
        e = O[i0]
    else:
        e = limit
    k, x = walk(O, H, L, C, TM, i0, s, e, stop_d, trail_d, 2.0, 24 * 60 * NS)
    busy[name] = TM[k]
    add(name, [(pd.Timestamp(T, tz="UTC"), s * (x - e) / stop_d - cost * COSTM / stop_d, stop_d * 100, (TM[k] - TM[i0]) / 3.6e12)])


MK, LM = 0.004, 0.003
for i in sig_idx:
    s = int(d15.sig.values[i]); T = i15.asi8[i] + 15 * NS; A15 = d15.atr.values[i]
    # 0) 今の組織A (15分足の確定で入る・損1ATR15・4ATR15で追いかけ)
    run("A 今の組織A (15分足)", T, s, T, A15, 4 * A15, MK)
    # 1) すぐ入るが損切りだけ狭く (5分足の1ATR)
    a5n = atr_at(s5_t, a5, T, 5 * NS)
    run("B 15分足で入る・損切り5分足1ATR・追いかけ15分足4ATR", T, s, T, a5n, 4 * A15, MK)
    run("B' 15分足で入る・損切り5分足1ATR・追いかけ5分足4ATR", T, s, T, a5n, 4 * a5n, MK)
    run("B'' 15分足で入る・損切り15分足0.5ATR・追いかけ15分足4ATR", T, s, T, 0.5 * A15, 4 * A15, MK)
    # 2) 5分足の転換ラインを待つ
    t5, j5 = entry_after(T, s, s5_t, s5, 5 * NS)
    if t5 is not None:
        run("C 5分足の転換ラインで入る・損切り5分足1ATR・追いかけ15分足4ATR", T, s, t5, a5[j5], 4 * A15, MK)
        run("C' 5分足の転換ラインで入る・損切り5分足1ATR・追いかけ5分足4ATR", T, s, t5, a5[j5], 4 * a5[j5], MK)
        run("C15 5分足の転換ラインで入る・損切り15分足1ATR (待つ効果だけ)", T, s, t5, A15, 4 * A15, MK)
        # 比較: 同じ合図で、待つ時間の中の適当な5分足で入る
        tr_ = T + int(rng.integers(0, W // 5 + 1)) * 5 * NS
        run("C対照 適当な時に入る・損切り5分足1ATR・追いかけ15分足4ATR", T, s, tr_, atr_at(s5_t, a5, tr_, 5 * NS), 4 * A15, MK)
    # 3) 1分足の転換ラインを待つ
    t1, j1 = entry_after(T, s, s1_t, s1, NS)
    if t1 is not None:
        a5e = atr_at(s5_t, a5, t1, 5 * NS)
        run("D 1分足の転換ラインで入る・損切り5分足1ATR・追いかけ15分足4ATR", T, s, t1, a5e, 4 * A15, MK)
        run("D' 1分足の転換ラインで入る・損切り1分足2ATR・追いかけ15分足4ATR", T, s, t1, 2 * a1[j1], 4 * A15, MK)
        tr_ = T + int(rng.integers(0, W + 1)) * NS
        run("D対照 適当な時に入る・損切り5分足1ATR・追いかけ15分足4ATR", T, s, tr_, atr_at(s5_t, a5, tr_, 5 * NS), 4 * A15, MK)
    # 4) 押し目の指値: 合図の値から 0.5ATR15 戻ったら入る (待つ時間内)
    i0 = at(T)
    if i0 < len(O):
        lim = O[i0] - s * 0.5 * A15
        j = i0
        while j < len(O) and TM[j] < T + W * NS:
            if (s == 1 and L[j] <= lim) or (s == -1 and H[j] >= lim):
                break
            j += 1
        if j < len(O) and TM[j] < T + W * NS:
            e = min(O[j], lim) if s == 1 else max(O[j], lim)
            run("E 押し目の指値 (0.5ATR15戻り)・損切り0.5ATR15・追いかけ15分足4ATR", T, s, TM[j], 0.5 * A15, 4 * A15, LM, limit=e)

print(f"待つ時間 {W}分・手数料+滑り {'×' + str(COSTM) if COSTM != 1 else '成行0.4/指値0.3pips'}")
print(f"{'作戦':58s} 年回数  平均R   作る    確かめ  2022-  プラス年 勝ち  損切り幅(中央) 1日のR")
for name, rows in VARS.items():
    t = pd.DataFrame(rows, columns=["time", "R", "risk_pips", "hrs"])
    y = t.time.dt.year; yr = t.groupby(y).R.mean()
    days = t.groupby(t.time.dt.date).R.sum()
    print(f"{name[:58]:58s} {len(t) / y.nunique():5.0f} {t.R.mean():+.3f} {t.R[y <= 2015].mean():+.3f} {t.R[y >= 2016].mean():+.3f} {t.R[y >= 2022].mean():+.3f}  {(yr > 0).sum():2d}/{len(yr)}  {(t.R > 0.1).mean():4.0%}  {t.risk_pips.median():5.1f}pips  {t.R.sum() / (y.nunique() * 250):+.3f}")
pickle.dump({k: pd.DataFrame(v, columns=["time", "R", "risk_pips", "hrs"]) for k, v in VARS.items()}, open(f"{S}/mtf_res_{W}_{COSTM}.pkl", "wb"))
