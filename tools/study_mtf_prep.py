"""仮説1の準備: ドル円 1分足から 15分/5分/1分足を作り、組織Aの転換ライン合図 (流れは日数で同じ長さ) と ATR を保存"""
import sys, pickle, time
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from fxpred import explore as ex, m1data, flowtiming as ft

OUT = sys.argv[1]
m = m1data.load(pair="USDJPY")
res = {"m1": m}
for tf, per in (("15min", 96), ("5min", 288), ("1min", 1440)):
    t0 = time.time()
    d = ex.bars(tf=tf, src=m.copy()) if tf != "1min" else ex.bars(tf=None, src=m.copy())
    ft.PER_DAY = per
    sig = ft.trendline_signal(d, big=3.0, mid=0.5)
    trd = ft.trend(d, 3.0, 0.5)
    res[tf] = pd.DataFrame({"atr": d.atr.values, "sig": sig, "trend": trd, "Close": d.Close.values}, index=d.index)
    print(tf, len(d), (sig != 0).sum(), f"{time.time() - t0:.0f}s", flush=True)
pickle.dump(res, open(OUT, "wb"))
