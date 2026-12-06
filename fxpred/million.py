"""5万円を1年で100万円にする作戦の探索 (利用者の課題 2026-11-29)。
年ごと (1月〜12月) に、あらゆる作戦 × 倍率 × 組み合わせを試し、100万円に届いたものを集める。
その作戦が他の年でどれだけ通用したか、と『前の年までの成績だけで選んで次の年に使う』(未来を見ない選び方) の結果も出す。

未来の情報を混ぜないための決まり:
- 合図は確定した足だけで計算し、入るのは次の足の始値。同じ足で損切りと利確の両方に触れたら損切り。週末をまたぐ窓開けは窓の値で決済
- 流れ・ボリンジャーなどの計算は、その足までの値だけ (rolling / ewm)
- 『その年に100万円に届いた作戦』は、その年の結果を見て選んでいるので未来の情報を使っている。だから必ず他の年と、未来を見ない選び方で確かめる
資金のルール: 国内の規制どおり、同時に持つ全ポジションの合計で25倍まで。往復0.2pips (SBI)。スワップは長く持つ作戦 (流れ買い) だけ計算に入れる"""
import numpy as np
import pandas as pd
try:
    from numba import njit
except ImportError:   # 2026-12-07 5分監視 (numba なし) の組織2以降が 12/3 から毎回『No module named numba』で何も記録していなかった
    from .explore import njit

from . import explore as ex, flowtiming as ft, quest


@njit(cache=True)
def each(O, H, L, C, A, idx, sides, sl, tp, trail, be, hold, cost):
    """合図ごとに独立して取引を計算 (同じ向きに重ねて持つこと = ピラミッディングもできる)。戻り値: 決済した足, R"""
    n = len(O)
    ex_i = np.empty(len(idx), np.int64); R = np.empty(len(idx))
    for t in range(len(idx)):
        i = idx[t]; s = sides[t]
        if i + 1 >= n - 1:
            ex_i[t] = n - 1; R[t] = 0.0; continue
        e = O[i + 1]; a = A[i]
        stop = e - s * sl * a; risk = sl * a
        tgt = e + s * tp * a if tp > 0 else np.nan
        best = e; j = i + 1; px = np.nan
        while True:
            if (s == 1 and L[j] <= stop) or (s == -1 and H[j] >= stop):
                px = stop
                if (s == 1 and O[j] < stop) or (s == -1 and O[j] > stop):
                    px = O[j]
                break
            if tp > 0 and ((s == 1 and H[j] >= tgt) or (s == -1 and L[j] <= tgt)):
                px = tgt; break
            if j - i >= hold or j >= n - 1:
                px = C[j]; break
            if s == 1:
                best = max(best, H[j])
            else:
                best = min(best, L[j])
            if be > 0 and s * (best - e) >= be * a:
                stop = max(stop, e) if s == 1 else min(stop, e)
            if trail > 0:
                ts = best - s * trail * a
                stop = max(stop, ts) if s == 1 else min(stop, ts)
            j += 1
        ex_i[t] = j; R[t] = (s * (px - e) - cost) / risk
    return ex_i, R


def trades(d, sig, key, sl=1.0, tp=0.0, trail=2.0, be=1.0, hold=96, cost=0.002, stack=False, act=None):
    """合図の列 → 取引の表 (time, exit_time, key, R, risk_pips, price)。stack=False なら1つずつ (持っている間は次に入らない)"""
    s = np.asarray(sig).astype(np.int64)
    if act is not None:
        s = np.where(act, s, 0)
    O, H, L, C, A = (d[k].values.astype(np.float64) for k in ("Open", "High", "Low", "Close", "atr"))
    if stack:
        idx = np.where(s != 0)[0]
        ex_i, R = each(O, H, L, C, A, idx, s[idx], sl, tp, trail, be, hold, cost)
    else:
        idx, ex_i, _, R = ex.run(O, H, L, C, A, s, np.ones(len(d), bool), sl, tp, trail, be, hold, cost, False)
    bar = pd.Series(d.index[1:] - d.index[:-1]).mode().iat[0]          # 足の長さ
    # 決済は決済した足の終わり (組織4の指摘 #1: 足の始まりで計上すると、その足の途中に次の取引が25倍の枠を使えてしまう)
    return pd.DataFrame({"time": d.index[np.minimum(idx + 1, len(d) - 1)], "exit_time": d.index[ex_i] + bar, "key": key, "R": R,
                         "risk_pips": A[idx] * sl * 100, "price": C[idx]})


def year_runs(t: pd.DataFrame, lev: dict, years, init=5.0, cap=25.0) -> dict:
    t = t.sort_values("time")
    out = {}
    for y in years:
        s, e = pd.Timestamp(f"{y}-01-01", tz="UTC"), pd.Timestamp(f"{y + 1}-01-01", tz="UTC")
        out[y] = quest.simulate(t, lev, init=init, start=s, end=e, cap=cap)[0]
    return out
