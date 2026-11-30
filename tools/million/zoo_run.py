"""作戦の動物園の1シャード: python tools/million/zoo_run.py <番号> <総数> [上限]
結果: out/zoo_<番号>.pkl (作戦ごと × 倍率ごとの年ごとの最終資金) と out/trades_<番号>.pkl (見込みのある作戦の取引の表)"""
import os, sys, time, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from fxpred import m1data, zoo
args = [a for a in sys.argv[1:] if not a.startswith("--")]
KEEP_ALL = "--keep-all" in sys.argv          # 第2弾: 全部の作戦の取引の表を残す (候補選びに未来の情報を入れないため)
i, N = int(args[0]), int(args[1]); limit = int(args[2]) if len(args) > 2 else None
groups = sorted({(tf, fam) for tf, fam, *_ in zoo.specs()})
mine = [g for k, g in enumerate(groups) if k % N == i][:limit]
specs = [s for s in zoo.specs() if (s[0], s[1]) in set(mine)]
print(f"シャード {i}/{N}: 家族×時間足 {len(mine)}、作戦 {len(specs)}", flush=True)
m1 = m1data.load(); miss = zoo.missing_days()
LEV = [5, 10, 15, 20, 25]
rows, keep, t0, bars, sigs = [], {}, time.time(), {}, {}
for tf, fam, f, exn, stack in specs:
    if tf not in bars:
        bars[tf] = zoo.bars(m1, tf)
    d = bars[tf]
    if (tf, fam) not in sigs:
        sigs[(tf, fam)] = dict(zoo.families(d, tf)).get(fam)
    sig = sigs[(tf, fam)]
    if sig is None:
        continue
    ex = dict(zoo.EXITS[exn])
    if ex.get("hold") == 0:
        ex["hold"] = zoo.HOLD[tf]
    t = zoo.trades(d, zoo._filt(d, sig, f), ex, stack=stack, miss=miss)
    name = f"{tf} {fam} [{f}] {exn}{' 重ね' if stack else ''}"
    if len(t) < 20:
        continue
    best = None
    for L in LEV:
        r = zoo.year_sim([(t, L)])
        v = np.array(list(r.values()))
        rows.append({"name": name, "tf": tf, "fam": fam, "filt": f, "exit": exn, "stack": stack, "lev": L, "n": len(t),
                     "avgR": float(t.R.mean()), **r})
        g = float(np.exp(np.log(np.maximum(v, 0.05) / 5).mean()) * 5); hit = int((v >= 100).sum())
        best = max(best or (0, 0), (hit, g))
    if KEEP_ALL or best[0] >= 1 or best[1] >= 6.0:
        keep[name] = t.astype({"R": "float32", "rk": "float32"})
os.makedirs("out", exist_ok=True)
pd.DataFrame(rows).to_pickle(f"out/zoo_{i}.pkl"); pickle.dump(keep, open(f"out/trades_{i}.pkl", "wb"))
print(f"完了: 行 {len(rows)}、残した取引の表 {len(keep)}、{time.time() - t0:.0f}秒", flush=True)
