"""Dukascopy の買値 (ASK) を、五十日と月曜の朝の決まった時刻だけ取る。売値だけの検証が、早朝の広いスプレッドで良く見えていないかの確かめ。
python tools/ask_check.py 番号 全体の数 → ログに ROW,日付,時刻(UTC),買値,売値"""
import lzma, sys, time, urllib.error, urllib.request
import numpy as np, pandas as pd, jpholiday
k, n = int(sys.argv[1]), int(sys.argv[2])
D = pd.date_range("2022-01-03", "2026-11-23", freq="B")
biz = lambda t: t.weekday() < 5 and not jpholiday.is_holiday(t.date()) and not (t.month == 1 and t.day <= 3) and not (t.month == 12 and t.day == 31)
want = set()
for per in pd.period_range("2022-01", "2026-11", freq="M"):
    for q in (5, 10, 15, 20, 25, per.days_in_month):
        c = pd.Timestamp(per.year, per.month, q)
        while not biz(c): c -= pd.Timedelta(days=1)
        want |= {c, c - pd.Timedelta(days=1)}
want |= {d - pd.Timedelta(days=1) for d in D if d.weekday() == 0}
want = sorted(w for w in want if w.weekday() != 5 and w <= D[-1])[k::n]
M = [21 * 60, 22 * 60, 22 * 60 + 30, 23 * 60, 23 * 60 + 3, 55, 56, 58, 120, 180]
def get(d, s):
    u = f"https://datafeed.dukascopy.com/datafeed/USDJPY/{d.year}/{d.month - 1:02d}/{d.day:02d}/{s}_candles_min_1.bi5"
    for i in range(6):
        try:
            r = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=15).read()
            if r[:1] != b"{":
                return None if not r else np.frombuffer(lzma.decompress(r), dtype=">i4").reshape(-1, 6)
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
        except Exception: pass
        time.sleep(15)
for d in want:
    a = get(d, "ASK"); time.sleep(2); b = get(d, "BID"); time.sleep(2)
    if a is None or b is None: print("skip", d.date(), flush=True); continue
    A, B = ({int(x[0]) // 60: x[1] / 1000 for x in z} for z in (a, b))
    for m in M:
        if m in A and m in B: print(f"ROW,{d.date()},{m // 60:02d}:{m % 60:02d},{A[m]:.3f},{B[m]:.3f}", flush=True)
