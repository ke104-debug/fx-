"""『平行線を引いて、線を越えたら入る』は勝てるか (2026-12-10 利用者の質問)。15分足・23年 (1分足で決済をたどる)・往復0.4pips。
線の引き方を2つ、入り方を流れの向き/逆向きで試す。出口は組織Aと同じ (損切り1ATR・2Rで建値・4ATRで追いかけ・24時間)。
  H 水平線: 直近N本で2回以上止められた高値 (安値) の線を、終値で0.1ATR越えたら抜けた向きに入る
  P 平行チャネル: 直近N本の終値の回帰直線に平行な上下の線 (高値・安値が一番離れた所) を、終値で越えたら抜けた向きに入る
比べる相手: 同じ流れ (3日+半日) の中で、でたらめな時刻に同じ回数入った場合。
使い方: python tools/study_lines.py   → reports/lines_study.md"""
import sys

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, ".")
import importlib.util  # noqa: E402
_s = importlib.util.spec_from_file_location("srs", "tools/study_regime_split.py"); srs = importlib.util.module_from_spec(_s); _s.loader.exec_module(srs)
from fxpred import explore as ex, flowtiming as ft, m1data  # noqa: E402

NS = srs.NS


@njit(cache=True)
def hlines(H, L, C, A, n, zone):
    out = np.zeros(len(C), np.int64)
    for i in range(n + 1, len(C)):
        hi = -1e9; lo = 1e9
        for k in range(i - n, i):
            if H[k] > hi: hi = H[k]
            if L[k] < lo: lo = L[k]
        a = A[i]
        if a <= 0: continue
        if C[i] > hi + 0.1 * a and C[i - 1] <= hi:
            cnt = 0; last = -99
            for k in range(i - n, i):
                if H[k] >= hi - zone * a and k - last >= 4:
                    cnt += 1; last = k
            if cnt >= 2: out[i] = 1
        elif C[i] < lo - 0.1 * a and C[i - 1] >= lo:
            cnt = 0; last = -99
            for k in range(i - n, i):
                if L[k] <= lo + zone * a and k - last >= 4:
                    cnt += 1; last = k
            if cnt >= 2: out[i] = -1
    return out


@njit(cache=True)
def channels(H, L, C, A, n):
    out = np.zeros(len(C), np.int64)
    xs = np.arange(n, dtype=np.float64); xm = xs.mean(); sxx = ((xs - xm) ** 2).sum()
    for i in range(n + 1, len(C)):
        y = C[i - n:i]; ym = y.mean()
        b = ((xs - xm) * (y - ym)).sum() / sxx; a0 = ym - b * xm
        up = -1e9; dn = 1e9
        for k in range(n):
            f = a0 + b * k
            if H[i - n + k] - f > up: up = H[i - n + k] - f
            if L[i - n + k] - f < dn: dn = L[i - n + k] - f
        f_now = a0 + b * n
        if A[i] <= 0: continue
        if C[i] > f_now + up and C[i - 1] <= a0 + b * (n - 1) + up:
            out[i] = 1
        elif C[i] < f_now + dn and C[i - 1] >= a0 + b * (n - 1) + dn:
            out[i] = -1
    return out


def main():
    m = m1data.load(); m.index = m.index.as_unit("ns")
    O, H, L, C = (m[k].values.astype(np.float64) for k in ("Open", "High", "Low", "Close"))
    TM = m.index.asi8
    d = ex.bars(tf="15min", src=m.copy()); ft.PER_DAY = 96
    tr = ft.trend(d, 3.0, .5)
    jh = ((d.index + pd.Timedelta(hours=9)).hour).values
    act = ((jh >= 8) | (jh < 1)) & (d.atr.values > 0)
    hh, ll, cc, aa = (d[k].values.astype(np.float64) for k in ("High", "Low", "Close", "atr"))
    rng = np.random.default_rng(0)

    def walk_all(sig):
        R, Y = [], []
        for i in np.where(sig != 0)[0]:
            T = d.index.asi8[i] + 15 * NS
            i0 = int(np.searchsorted(TM, T, "left"))
            if i0 >= len(O) or TM[i0] - T > 30 * NS:
                continue
            s, e, A_ = int(sig[i]), O[i0], aa[i]
            x = srs.walk(O, H, L, C, TM, i0, s, e, A_, 4 * A_, 2.0, 24 * 60 * NS)
            R.append(s * (x - e) / A_ - srs.COST / A_); Y.append(d.index[i].year)
        return np.array(R), np.array(Y)

    def line(name, sig):
        R, Y = walk_all(sig)
        if not len(R):
            return f"| {name} | 0 | | | | | |"
        b, c = R[Y <= 2015], R[Y >= 2016]
        t = R.mean() / R.std() * np.sqrt(len(R))
        return (f"| {name} | {len(R)} | {len(R) / 23:.0f} | {R.mean():+.3f} | {(R > 0).mean():.0%} | {b.mean():+.3f} / {c.mean():+.3f} | "
                f"{R[Y >= 2022].mean():+.3f} | {t:.1f} |")

    rows = ["| 作戦 | 回数 | 1年 | 平均R | 勝率 | 作る / 確かめ | 2022- | t |", "|---|---|---|---|---|---|---|---|"]
    base = None
    for kind, fn in (("水平線", lambda n: hlines(hh, ll, cc, aa, n, 0.15)), ("平行チャネル", lambda n: channels(hh, ll, cc, aa, n))):
        for n in (48, 96, 192):
            sg = fn(n)
            sg = np.where(act, sg, 0)
            rows.append(line(f"{kind} {n}本 全部", sg))
            rows.append(line(f"{kind} {n}本 流れの向きだけ", np.where(sg == tr, sg, 0)))
            rows.append(line(f"{kind} {n}本 流れと逆だけ", np.where((sg != 0) & (sg == -tr), sg, 0)))
            if base is None:
                k = int((np.where(sg == tr, sg, 0) != 0).sum())
                cand = np.where(act & (tr != 0))[0]
                pick = rng.choice(cand, size=min(k, len(cand)), replace=False)
                rnd = np.zeros(len(d), np.int64); rnd[pick] = tr[pick]
                base = line("比べる相手: 流れの中のでたらめな時刻", rnd)
    rows.append(base)
    rows.append(line("参考: 組織A (転換ライン)", np.where(act, ft.trendline_signal(d, big=3.0, mid=0.5), 0)))
    out = ["# 平行線 (水平線・平行チャネル) を越えたら入る作戦 (23年・15分足・往復0.4pips)", "",
           "出口は組織Aと同じ。作る = 〜2015 / 確かめ = 2016〜", ""] + rows
    open("reports/lines_study.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
