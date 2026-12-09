"""Twelve Data (無料の Basic プラン: 1分8回・1日800回) から USD/JPY の15分足を取る (2026-12-10 利用者が登録)。
鍵は GitHub の Secret『TWELVEDATA_API_KEY』。無ければ何もしない。今は Yahoo が取れない時の代わりと、どちらが検証のデータ (Dukascopy) に近いかを
比べるのに使う (tools/compare_feeds.py)。回数は journal には残さない (1回の呼び出しで1回分)"""
import json
import os
import urllib.parse
import urllib.request

import pandas as pd


def bars15(n: int = 5000) -> pd.DataFrame | None:
    key = os.getenv("TWELVEDATA_API_KEY")
    if not key:
        return None
    q = urllib.parse.urlencode({"symbol": "USD/JPY", "interval": "15min", "outputsize": min(n, 5000), "timezone": "UTC",
                                "order": "ASC", "apikey": key})
    try:
        with urllib.request.urlopen(f"https://api.twelvedata.com/time_series?{q}", timeout=20) as r:
            d = json.load(r)
    except Exception as e:
        print("Twelve Data を取れませんでした:", type(e).__name__, str(e)[:80])
        return None
    if d.get("status") != "ok" or not d.get("values"):
        print("Twelve Data の答えが使えない:", str(d.get("message", d.get("status")))[:120])
        return None
    x = pd.DataFrame(d["values"])
    x.index = pd.to_datetime(x.datetime, utc=True)
    x = x[["open", "high", "low", "close"]].astype(float)
    x.columns = ["Open", "High", "Low", "Close"]
    return x[x.index + pd.Timedelta(minutes=15) <= pd.Timestamp.now(tz="UTC")]     # 確定した足だけ
