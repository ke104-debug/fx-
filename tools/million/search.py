"""年ごとに 作戦 × 倍率 × 組み合わせ を試し、5万→100万に届いたものを集める。届いた作戦が他の年でどうだったか。未来を見ない選び方の結果"""
import sys, pickle, itertools, numpy as np, pandas as pd
sys.path.insert(0, "/home/user/fx-")
from fxpred import quest
T = pickle.load(open("trades.pkl", "rb"))
YEARS = list(range(2004, 2027))
LEV = [2, 4, 6, 8, 10, 13, 16, 20, 25]
def run(t, lev):
    t = t.sort_values("time"); out = {}
    for y in YEARS:
        s, e = pd.Timestamp(f"{y}-01-01", tz="UTC"), pd.Timestamp(f"{y + 1}-01-01", tz="UTC")
        out[y] = quest.simulate(t, lev, init=5.0, start=s, end=e, cap=25.0)[0]
    return out
rows = []
for k, t in T.items():
    for L in LEV:
        r = run(t, {k: L}); rows.append({"cfg": f"{k} ×{L}", "parts": ((k, L),), **r})
    print("単独", k, flush=True)
R = pd.DataFrame(rows)
# 組み合わせ: 各年の上位の作戦どうし (違う種類) を2つ・3つ、倍率を分けて
top = set()
for y in YEARS:
    best = R.sort_values(y, ascending=False).head(40)
    top |= {p[0][0] for p in best.parts}
top = sorted(top); print("組み合わせに使う作戦", len(top), flush=True)
fam = lambda k: k.split(" ")[0] + k.split(" ")[1]
pairs = [(a, b) for a, b in itertools.combinations(top, 2) if fam(a) != fam(b)]
for a, b in pairs:
    for la, lb in ((13, 12), (20, 5), (5, 20), (25, 25)):
        r = run(pd.concat([T[a], T[b]]), {a: la, b: lb}); rows.append({"cfg": f"{a} ×{la} + {b} ×{lb}", "parts": ((a, la), (b, lb)), **r})
print("2つの組み合わせ", len(pairs) * 4, flush=True)
R = pd.DataFrame(rows)
R.to_pickle("results.pkl")
print("総数", len(R))
