"""検証のデータ (Dukascopy 1分足) と本番のデータ (Yahoo 15分足) のずれを測る (2026-12-10 ChatGPT・Gemini との議論の1番目の指摘)。
重なる期間の15分足で、値 (始値・高値・安値・終値) の差・ATR の比・本番の作戦 (組織A・B・C) の合図の一致率を出す。
合図が一方にしか出ない足が多いほど、23年の検証の成績が本番でそのまま出ない恐れが大きい。結果は reports/feed_compare.md
使い方: python tools/compare_feeds.py   (data/m1 に data-m1 ブランチの1分足を展開しておく)"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from fxpred import explore as ex, flowtiming as ft, live_tl, m1data, macd_live  # noqa: E402

import os
from fxpred import twelve
SRC = os.getenv("FEED", "yahoo")
y = twelve.bars15() if SRC == "twelve" else live_tl._bars15()
if y is None or y.empty:
    print(f"{SRC} の15分足を取れなかった (鍵が無い・止まっている)。比べずに終わる")
    sys.exit(0)
m = m1data.load(years=[2025, 2026])
d = m1data.resample(m, "15min")
lo = max(d.index[0], y.index[0]) + pd.Timedelta(days=12)    # 流れ (最長5日+1日) の計算がそろうまでの助走を除く
hi = min(d.index[-1], y.index[-1])
NAME = {"yahoo": "Yahoo", "twelve": "Twelve Data"}[SRC]
out = [f"# 検証データ (Dukascopy) と本番データ ({NAME}) のずれ", "", f"作成 {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC。重なる期間 {lo:%Y-%m-%d %H:%M} 〜 {hi:%Y-%m-%d %H:%M} (UTC)", ""]
if hi <= lo:
    out.append("重なる期間が無い (data-m1 の最新の取得を待つ)")
else:
    j = d.loc[lo:hi].join(y.loc[lo:hi], how="inner", lsuffix="_d", rsuffix="_y")
    out.append(f"両方にある15分足 {len(j)}本 (Dukascopy {len(d.loc[lo:hi])}本・{NAME} {len(y.loc[lo:hi])}本)")
    for k in ("Open", "High", "Low", "Close"):
        x = (j[k + "_y"] - j[k + "_d"]) * 100
        out.append(f"- {k}: 差 ({NAME} − Dukascopy) 平均 {x.mean():+.2f}pips・絶対値の中央 {x.abs().median():.2f}・95% {x.abs().quantile(.95):.2f}・最大 {x.abs().max():.1f}pips")
    # 合図は同じ長さの履歴で計算 (それぞれの全体から計算して重なる所だけ比べる)
    ft.PER_DAY = 96
    res = {}
    for name, src in (("d", d.loc[:hi].iloc[-6000:]), ("y", y.loc[:hi].iloc[-6000:])):
        b = ex.bars(tf=None, src=src[["Open", "High", "Low", "Close"]].copy())
        s = {"TL": ft.trendline_signal(b, big=3.0, mid=0.5), "TLB": ft.trendline_signal(b, big=5.0, mid=1.0)}
        s.update(macd_live.signals(b))
        res[name] = (b, {k: pd.Series(v, b.index).loc[lo:hi] for k, v in s.items()})
    bd, by = res["d"][0].atr.loc[lo:hi], res["y"][0].atr.loc[lo:hi]
    r = (by / bd).replace([np.inf, -np.inf], np.nan).dropna()
    out += ["", f"ATR (15分足) の比 {NAME}/Dukascopy: 中央 {r.median():.2f}・10%点 {r.quantile(.1):.2f}・90%点 {r.quantile(.9):.2f}", "",
            f"| 作戦 | 両方に合図 | Dukascopy だけ | {NAME} だけ | 一致率 |", "|---|---|---|---|---|"]
    for k in res["d"][1]:
        a, b2 = res["d"][1][k].reindex(j.index).fillna(0), res["y"][1][k].reindex(j.index).fillna(0)
        both = ((a != 0) & (a == b2)).sum(); od = ((a != 0) & (b2 != a)).sum(); oy = ((b2 != 0) & (a != b2)).sum()
        tot = both + od + oy
        out.append(f"| {k} | {both} | {od} | {oy} | {both / tot:.0%} |" if tot else f"| {k} | 0 | 0 | 0 | - |")
open(f"reports/feed_compare{'' if SRC == 'yahoo' else '_' + SRC}.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
