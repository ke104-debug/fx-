"""短い足の独立した組織の候補 (2026-12-05 利用者: 『組織Aを上回る必要はない。短い足で取引を複数回行って利益を上げるのが目的』)。
5分足・1分足の転換ライン (流れ3日+半日を日数で同じ長さ) を単独で動かす。損切り・追いかけはその足の ATR、2Rで建値。
採用の目安: 手数料+滑り込みで 作る・確かめる の両方プラス、適当に入る場合 (同じ流れ・同じ時間帯・同じ回数) より良い。
決済は1分足でたどる (自動売買を想定し遅れ0)。時間帯ごとの成績も出す (仮説2の材料)。
使い方: python tools/study_short_org.py <作業フォルダ (mtf.pkl)> <5min|1min> <持つ時間 (時間)> <手数料 pips 往復>"""
import sys, pickle
import numpy as np, pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "tools")
S, TF = sys.argv[1], sys.argv[2]
HOLD_H = float(sys.argv[3]) if len(sys.argv) > 3 else 24
COST = float(sys.argv[4]) / 100 if len(sys.argv) > 4 else 0.004
from study_mtf_state_walk import walk  # noqa: E402

res = pickle.load(open(S + "/mtf.pkl", "rb"))
m, d = res["m1"], res[TF]
for _d in (m, d):
    _d.index = _d.index.as_unit("ns")
O, H, L, C = (m[k].values.astype(np.float64) for k in ("Open", "High", "Low", "Close"))
TM = m.index.asi8
NS = 60_000_000_000
BAR = int(pd.Timedelta(TF).total_seconds() // 60) * NS
jh = ((d.index + pd.Timedelta(hours=9)).hour).values
atr = d.atr.values
tT = d.index.asi8


def sim(idx, sides, label):
    """1つずつ持つ。戻り値: 取引の表"""
    busy = 0; out = []
    for i, s in zip(idx, sides):
        T = tT[i] + BAR
        if T < busy or not atr[i] > 0:
            continue
        i0 = int(np.searchsorted(TM, T, "left"))
        if i0 >= len(O) or TM[i0] - T > 10 * NS:
            continue
        e = O[i0]; r = atr[i]
        k, x = walk(O, H, L, C, TM, i0, int(s), e, r, 4 * r, 2.0, int(HOLD_H * 3600e9))
        busy = TM[k]
        out.append((pd.Timestamp(T, tz="UTC"), jh[i], s * (x - e) / r - COST / r, r * 100, (TM[k] - TM[i0]) / 3.6e12))
    t = pd.DataFrame(out, columns=["time", "jh", "R", "risk_pips", "hrs"])
    t["y"] = t.time.dt.year
    return t


def line(name, t):
    y = t.y; yr = t.groupby(y).R.mean(); days = y.nunique() * 250
    return (f"{name:34s} 年{len(t) / y.nunique():5.0f}回 1日{len(t) / days:4.1f}回 {t.R.mean():+.3f}R 作る {t.R[y <= 2015].mean():+.3f} 確かめ {t.R[y >= 2016].mean():+.3f} "
            f"2022- {t.R[y >= 2022].mean():+.3f} プラス年 {(yr > 0).sum()}/{len(yr)} 勝ち {(t.R > 0.1).mean():.0%} 損切り {t.risk_pips.median():.1f}pips 1日のR {t.R.sum() / days:+.3f}")


sig = d.sig.values; trd = d.trend.values
print(f"{TF} 持つ時間 最長{HOLD_H:g}時間・手数料+滑り 往復{COST * 100:.1f}pips")
for hours, act in (("日本時間10時〜翌1時", (jh >= 10) | (jh < 1)), ("24時間", np.ones(len(d), bool))):
    idx = np.where((sig != 0) & act)[0]
    t = sim(idx, sig[idx], hours)
    print(line(f"転換ライン ({hours})", t))
    # 比べる: 同じ流れ (trend) の中で、同じ時間帯・同じ回数だけ適当に入る (3回)
    rng = np.random.default_rng(1)
    pool = np.where((trd != 0) & act)[0]
    for k in range(3):
        ri = np.sort(rng.choice(pool, size=len(idx), replace=False))
        print(line(f"  比較: 適当に入る #{k + 1}", sim(ri, trd[ri], "rand")))
    if hours == "24時間":
        print("  日本時間の時間帯ごと (平均R 作る / 確かめ / 回数)")
        for h in range(24):
            w = t[t.jh == h]
            if len(w) > 30:
                print(f"   {h:2d}時 {w.R[w.y <= 2015].mean():+.3f} / {w.R[w.y >= 2016].mean():+.3f}  ({len(w)})")
    t.to_pickle(f"{S}/short_{TF}_{hours[:2]}_{HOLD_H:g}_{COST * 100:.1f}.pkl")
