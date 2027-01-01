"""2027-01-01 利用者『複雑化して、取引精度が落ちてない等の確認もして』。素の作戦 (A部・B部) の合図を足だけから計算し直し、本番の記録と1つずつ突き合わせる"""
import sys, json; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
from fxpred import evolve, m1data, flowtiming as ft, eurpaper as ep
raw = evolve.splice(m1data.resample(m1data.load([2026]), "15min")[["Open", "High", "Low", "Close"]], pd.read_csv(evolve.BARS, index_col=0, parse_dates=True))
d = evolve.prepare(raw); px = [d[c].values.astype(float) for c in ("Open", "High", "Low", "Close")]; T = d.index + pd.Timedelta("15min"); h = T.tz_convert("Asia/Tokyo").hour
s = pd.read_csv("journal/signals.csv", dtype=str); s["t"] = pd.to_datetime(s.time_utc, utc=True); rows = []
for key, b in (("TL", evolve.BENCH["A部"]), ("TLB", evolve.BENCH["B部"])):
    sig = ft.trendline_signal(d, w=3, maxd=30, big=b["big"], mid=b["mid"])
    for i in np.flatnonzero((sig != 0) & (T >= "2026-12-04") & ((h >= 10) | (h < 1))):
        if i + 1 >= len(d): continue
        R, X = ep.sim(*px, np.array([i + 1]), np.array([int(sig[i])]), np.array([max(d.atr.iat[i], .05)]), 1, 4, 2, 97, 1, .5 / 100)
        q = s[(s.key == key) & (s.side == str(int(sig[i]))) & (s.t >= T[i]) & (s.t < T[i] + pd.Timedelta("15min"))]
        rows.append((key, T[i], int(sig[i]), R[0], q.verdict.iloc[0] if len(q) else "記録なし", (q.sent == "True").any() if len(q) else False, float(q.entry.iloc[0]) if len(q) else np.nan, d.Open.iat[i + 1], max(d.atr.iat[i], .05) * 100, T[min(X[0], len(d) - 1)]))
r = pd.DataFrame(rows, columns=["key", "t", "s", "R", "verdict", "sent", "entry", "open", "atr", "x"])
r["slip"] = (r.entry - r.open) * r.s * 100
# 本番に出て、素の計算には無いもの
extra = s[s.key.isin(["TL", "TLB"]) & (s.t >= "2026-12-04")]; m = [not ((r.key == q.key) & (r.s == int(q.side)) & (r.t <= q.t) & (r.t > q.t - pd.Timedelta("15min"))).any() for q in extra.itertuples()]
if __name__ == "__main__":
    print("素の合図", len(r), "・決着", r.R.notna().sum()); print(r.groupby("verdict").R.agg(["size", "count", "mean", "sum"]).round(2).to_string())
    print("\n期間ごと:"); r["p"] = pd.cut(r.t, pd.to_datetime(["2026-12-04", "2026-12-10", "2026-12-17", "2026-12-24", "2027-01-02"], utc=True), right=False).astype(str).str[1:11]; print(r.groupby(["p", "verdict"]).size().unstack(fill_value=0).to_string())
    print("\n入る値段の差 (pips、+が不利):", r.slip.describe().round(2).to_dict())
    print("\n本番だけにある合図", sum(m)); print(extra[m][["time_utc", "key", "side", "entry", "verdict"]].to_string())
    print("\n記録なし"); print(r[r.verdict == "記録なし"][["key", "t", "s", "R"]].to_string()); print("\n関門"); print(r[r.verdict.str.contains("関門|動いた")][["key", "t", "s", "R", "verdict"]].to_string())
