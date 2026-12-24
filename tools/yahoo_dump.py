"""Yahoo の USD/JPY の足を csv.gz にまとめる (見直しの確認用。本番の合図には使わない)。1分足は直近約29日 (7日ずつ)、15分足は60日。
python tools/yahoo_dump.py 出力フォルダ"""
import os
import sys

import pandas as pd
import yfinance as yf


def get(**k):
    x = yf.download("USDJPY=X", progress=False, auto_adjust=False, **k)
    x.columns = x.columns.get_level_values(0)
    x.index = pd.to_datetime(x.index, utc=True)
    return x[["Open", "High", "Low", "Close"]].dropna()


out = sys.argv[1]
os.makedirs(out, exist_ok=True)
now, parts = pd.Timestamp.now(tz="UTC").tz_localize(None), []
for k in range(4, 0, -1):
    a, b = now - pd.Timedelta(days=7 * k), now - pd.Timedelta(days=7 * (k - 1))
    try:
        parts.append(get(interval="1m", start=f"{a:%Y-%m-%d}", end=f"{min(b, now) + pd.Timedelta(days=1 if k == 1 else 0):%Y-%m-%d}"))
        print(k, len(parts[-1]))
    except Exception as e:
        print("取れない:", k, type(e).__name__, e)
m = pd.concat(parts)
m = m[~m.index.duplicated()].sort_index()
m.round(5).to_csv(os.path.join(out, "usdjpy_1m.csv.gz"))
q = get(interval="15m", period="60d")
q.round(5).to_csv(os.path.join(out, "usdjpy_15m.csv.gz"))
print(len(m), m.index[0], m.index[-1], len(q))
