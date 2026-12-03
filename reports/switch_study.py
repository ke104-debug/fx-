exec(open("freq.py").read().split("allh = np.ones")[0])
from fxpred import org2plus
S["O2 前日高安抜け"] = org2plus._org2(d)
adx = d.adx.values
z = ((d.Close - d.mid20) / d.sd20).values; pz = np.r_[np.nan, z[:-1]]
S["RV 逆張りBB2σ(レンジ)"] = np.where((adx < 20) & (pz < -2) & (z >= -2), 1, np.where((adx < 20) & (pz > 2) & (z <= 2), -1, 0))
EX = {k: dict(sl=1.0, tp=0.0, trail=4.0, be=2.0, hold=96) for k in S}
EX["O2 前日高安抜け"] = dict(sl=2.0, tp=0.0, trail=4.0, be=1.0, hold=96)
EX["RV 逆張りBB2σ(レンジ)"] = dict(sl=1.0, tp=1.5, trail=0.0, be=0.0, hold=16)
dd_ = m.resample("1D").agg({"Open":"first","High":"max","Low":"min","Close":"last"}).dropna()
dd_ = dd_[dd_.index.dayofweek < 5]
cl = dd_.Close; tr = pd.concat([dd_.High-dd_.Low,(dd_.High-cl.shift()).abs(),(dd_.Low-cl.shift()).abs()],axis=1).max(axis=1)
atr = tr.rolling(14).mean()
F = pd.DataFrame({"f20": (cl - cl.shift(20)) / atr, "f60": (cl - cl.shift(60)) / atr,
                  "vol": (atr / cl).rolling(250).rank(pct=True),
                  "pos": (cl - cl.rolling(250).min()) / (cl.rolling(250).max() - cl.rolling(250).min())}).shift(1).dropna()
days = F.index.tz_localize("UTC") if F.index.tz is None else F.index
Z = ((F - F.mean()) / F.std()).values      # 標準化の幅は全期間 (向きは使わないので影響は小さい)
names = list(S); ns = len(names)
SUM = np.zeros((len(days), ns)); CNT = np.zeros((len(days), ns)); EXT = np.full((len(days), ns), np.datetime64("NaT"), "datetime64[ns]")
TR = {}
for j, k in enumerate(names):
    t = mi.trades(d, S[k], k, stack=True, act=act, **EX[k])
    t["day"] = t.time.dt.normalize(); TR[k] = t
    g = t.groupby("day").R.agg(["sum", "size"]); ix = days.get_indexer(g.index)
    ok = ix >= 0; SUM[ix[ok], j] = g["sum"].values[ok]; CNT[ix[ok], j] = g["size"].values[ok]
    print(k, len(t), round(t.R.mean(), 3), flush=True)
lag = 3                                    # 決済が終わっている取引だけ (最長24時間 → 3営業日前までの日)
start = days.searchsorted(pd.Timestamp("2006-01-01", tz="UTC"))
rows = []
for frac, th in ((0.15, 0.0), (0.15, 0.05), (0.3, 0.05), (0.08, 0.05)):
    got = []
    for i in range(start, len(days)):
        past = i - lag
        dist = np.sqrt(((Z[:past] - Z[i]) ** 2).sum(1))
        k_ = max(int(past * frac), 50)
        nb = np.argpartition(dist, k_)[:k_]
        c = CNT[nb].sum(0); r = np.where(c >= 30, SUM[nb].sum(0) / np.maximum(c, 1), -9)
        on = r > th
        got.append((days[i], SUM[i][on].sum(), CNT[i][on].sum(), on.sum()))
    g = pd.DataFrame(got, columns=["day", "R", "n", "on"]); y = g.day.dt.year
    f = lambda m_: g.R[m_].sum() / max(g.n[m_].sum(), 1)
    cs = g.R.cumsum(); mdd = (cs - cs.cummax()).min()
    print(f"切り替え 似た日{frac:.0%}・{th:+.2f}R超で使う: 1日{g.n.mean():.2f}回 平均{f(y>0):+.3f}R 1日合計{g.R.mean():+.3f}R (2006-15 {f(y<=2015):+.3f} / 2016- {f(y>=2016):+.3f} / 2022- {f(y>=2022):+.3f} / 2026 {f(y==2026):+.3f}) 最大下落{mdd:.0f}R 使う作戦の数{g.on.mean():.1f}", flush=True)
for name, cols in (("いつも全部", list(range(ns))), ("いつも組織A", [0]), ("いつも組織A+B+MACD2つ", [0,1,3,4])):
    i0 = start; s_ = SUM[i0:, cols].sum(1); n_ = CNT[i0:, cols].sum(1); y = days[i0:].year
    f = lambda m_: s_[m_].sum() / max(n_[m_].sum(), 1); cs = np.cumsum(s_); mdd = (cs - np.maximum.accumulate(cs)).min()
    print(f"{name}: 1日{n_.mean():.2f}回 平均{f(y>0):+.3f}R 1日合計{s_.mean():+.3f}R (2006-15 {f(y<=2015):+.3f} / 2016- {f(y>=2016):+.3f} / 2022- {f(y>=2022):+.3f} / 2026 {f(y==2026):+.3f}) 最大下落{mdd:.0f}R")
