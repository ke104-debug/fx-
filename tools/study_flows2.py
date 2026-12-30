"""study_flows.py で残った2つの確かめ (重なり・遅れ・費用・休みの長さ・損切り・当たり方の偏り)。python tools/study_flows2.py"""
import sys; sys.path.insert(0, "."); sys.path.insert(0, "tools")
import numpy as np, pandas as pd
import study_flows as s
from study_flows import at, test, T, D, G, biz, BD, M, IX
P = lambda h, m=0: at("USDJPY", T, (h, m))
nb = pd.Series([(BD[min(BD.searchsorted(d, side='right'), len(BD) - 1)] - d).days for d in D], index=D)
last = {}
for n in (3, 5, 7, 10):
    x = pd.Series(False, index=D)
    for (y, mo), g in pd.Series(BD, index=BD).groupby([BD.year, BD.month]):
        if mo % 3 == 0: x[g.index[-n:]] = True
    last[n] = x
other = pd.Series(False, index=D)
for (y, mo), g in pd.Series(BD, index=BD).groupby([BD.year, BD.month]):
    if mo % 3: other[g.index[-5:]] = True
pre = biz & (nb >= 4)
print("-- 休みの前: 次の営業日までの日数ごと (8:00買い→9:55)")
for nm, m in (("1日 (ふつうの日)", biz & (nb == 1)), ("2日 (平日に1日休み)", biz & (nb == 2)), ("3日 (ふつうの週末)", biz & (nb == 3)), ("4日 (3連休)", biz & (nb == 4)), ("5日以上", biz & (nb >= 5))): test(nm, 1, P(8), P(9, 55), m)
print("-- 五十日との重なり"); test("休み前 で五十日でもある", 1, P(8), P(9, 55), pre & G); test("休み前 で五十日でない", 1, P(8), P(9, 55), pre & ~G); test("休み前でない五十日", 1, P(8), P(9, 55), G & ~pre)
q = last[5]; test("四半期末5日 で五十日でもある", -1, P(9, 55), P(12), q & G); test("四半期末5日 で五十日でない", -1, P(9, 55), P(12), q & ~G); test("四半期末でない五十日", -1, P(9, 55), P(12), G & ~q)
print("-- 四半期末: 日数・ほかの月・月ごと")
for n in last: test(f"四半期末の最後の{n}営業日", -1, P(9, 55), P(12), last[n])
test("四半期末でない月末5日", -1, P(9, 55), P(12), other)
for mo in (3, 6, 9, 12): test(f"  {mo}月末", -1, P(9, 55), P(12), q & (D.month == mo))
print("-- 遅れ・費用"); 
for dl in (3, 6, 10, 20): test(f"休み前 {dl}分遅れて買う", 1, P(8, dl), P(9, 55), pre)
for dl in (1, 3, 6, 10): test(f"四半期末 {dl}分遅れて売る", -1, at("USDJPY", T, (9, 55 + dl) if dl < 5 else (10, dl - 5)), P(12), q)
test("休み前 費用1.0pips", 1, P(8), P(9, 55), pre, cost=1.); test("四半期末 費用1.0pips", -1, P(9, 55), P(12), q, cost=1.)
print("-- 時刻をずらす"); 
for a in (7, 9): test(f"休み前 {a}:00→9:55", 1, P(a), P(9, 55), pre)
for b in (11, 13, 15): test(f"四半期末 9:55→{b}:00", -1, P(9, 55), P(b), q)
print("-- 損切り15pipsを置いた R と、大きい5回を除いた平均")
m1 = M["USDJPY"]; H, L_, O = m1.High.values, m1.Low.values, m1.Open.values
def R(mask, side, h0, h1, st=.15):
    o = []
    for d in D[mask.values.astype(bool)]:
        a, b = (int(pd.Timestamp(d, tz=T).timestamp()) + 60 * (h * 60 + mi) for h, mi in (h0, h1)); i, j = np.searchsorted(IX["USDJPY"], (a, b))
        if j <= i or IX["USDJPY"][i] - a > 600: continue
        e = O[i]; hit = np.flatnonzero((L_[i:j] <= e - st) if side == 1 else (H[i:j] >= e + st)); px = e - side * st if len(hit) else O[min(j, len(O) - 1)]
        o.append((d, (side * (px - e) - .004) / st))
    return pd.Series(dict(o))
for nm, x in (("休み前の買い", R(pre, 1, (8, 0), (9, 55))), ("四半期末の売り", R(q, -1, (9, 55), (12, 0))), ("五十日の買い", R(G, 1, (8, 0), (9, 55))), ("五十日の売り", R(G, -1, (9, 55), (12, 0))), ("足す分だけ: 休み前の買い (五十日を除く)", R(pre & ~G, 1, (8, 0), (9, 55))), ("足す分だけ: 四半期末の売り (五十日を除く)", R(q & ~G, -1, (9, 55), (12, 0)))):
    y = x.index.year; e = x.cumsum(); print(f"{nm:34s} {len(x)}回 年{len(x) / 22.9:.0f}回 平均 {x.mean():+.3f}R (〜15 {x[y < 2016].mean():+.2f} / 16〜23 {x[(y >= 2016) & (y < 2024)].mean():+.2f} / 24〜 {x[y >= 2024].mean():+.2f}) 勝率{(x > 0).mean():.0%} 合計{x.sum():+.0f}R 最大下落{(e - e.cummax()).min():.0f}R 上位5回を除く平均 {x.sort_values()[:-5].mean():+.3f}R")
