"""2026-12-30 利確を早めたらどうなるか。A部・B部の入り方で、決めた利幅で全部/半分を利確する形を比べる。data/m1 が要る"""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from fxpred import m1data, evolve as ev
d = ev.prepare(m1data.resample(m1data.load(), "15min")); O, H, L, C, A = (d[k].values.astype(float) for k in ("Open", "High", "Low", "Close", "atr")); A = np.maximum(A, .05); h = d.jst_h.values; act = (h >= 10) | (h < 1); Y = d.index.year.values
def sim(sig, tp, frac, be):
    """tp (ATR=R) に届いたら frac を利確。be: 利確後に残りの損切りを建値へ。同じ足で両方に届いた時は損切りを先とみなす"""
    out = []; i = 2500; n = len(O)
    while i < n - 2:
        s = sig[i]
        if not s or not act[i]: i += 1; continue
        e, a = O[i + 1], A[i]; st = e - s * a; best = e; got = 0.; left = 1.; j = i + 1
        while True:
            if (L[j] <= st) if s == 1 else (H[j] >= st): px = st if s * (O[j] - st) > 0 else O[j]; break
            if tp and left == 1. and ((H[j] >= e + tp * a) if s == 1 else (L[j] <= e - tp * a)):
                got += frac * tp; left -= frac
                if left <= 0: px = e; break
                if be: st = max(st, e) if s == 1 else min(st, e)
            if j - i >= 96 or j >= n - 1: px = C[j]; break
            best = max(best, H[j]) if s == 1 else min(best, L[j])
            if s * (best - e) >= 2 * a: st = max(st, e) if s == 1 else min(st, e)
            t = best - s * 4 * a; st = max(st, t) if s == 1 else min(st, t); j += 1
        out.append((Y[i], got + left * s * (px - e) / a - .005 / a)); i = j
    return pd.DataFrame(out, columns=["y", "R"])
for nm, g in ev.BENCH.items():
    sg = ev.signal(d, g, {})
    for tp, fr, be in ((0, 0, 0), (.5, 1, 0), (1, 1, 0), (1.5, 1, 0), (2, 1, 0), (3, 1, 0), (5, 1, 0), (1, .5, 0), (1, .5, 1), (2, .5, 1)):
        x = sim(sg, tp, fr, be); e = x.R.cumsum(); q = lambda m: f"{x.R[m].mean():+.3f}"
        print(nm, "今のまま        " if not tp else f"{tp}R で{'全部' if fr == 1 else '半分'}{'+建値' if be else ''}", f"勝率{(x.R > 0).mean():4.0%} 〜15 {q(x.y < 2016)} 16〜23 {q((x.y >= 2016) & (x.y < 2024))} 24〜 {q(x.y >= 2024)} 合計{x.R.sum():+5.0f}R 最大下落{(e - e.cummax()).min():.0f}R 1年{len(x) / 22.7:.0f}回")
