"""python -m tests.test_clean1"""
import pandas as pd

from fxpred import org2plus as o


def test_bad_bars_go_crash_stays():
    i = pd.date_range("2026-12-24 14:00", periods=30, freq="1min", tz="UTC")
    m = pd.DataFrame({k: 161.9 for k in ("Open", "High", "Low", "Close")}, index=i)
    q = m.resample("15min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    bad = m.copy(); bad.iloc[5:9] = 159.86
    assert len(o.clean1(bad, q)) == 26
    crash = m.copy(); crash.iloc[20:] = 158.0              # 本当の急落は15分足にも出る
    q = crash.resample("15min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    assert len(o.clean1(crash, q)) == 30
    assert len(o.clean1(m, q.iloc[:0])) == 30              # 15分足が無い時は残す


if __name__ == "__main__":
    test_bad_bars_go_crash_stays(); print("OK")
