"""2026-12-30 『理由のある注文が出る時刻』を、論文と実例から決めた仮説だけで試す (結果 reports/flows_study.md)。
仮説・向き・時刻は結果を見る前に固定。作る 〜2015 / 確かめる 2016〜2023 / 開けていなかった 2024〜。data/m1 と jpholiday が要る。"""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd, jpholiday
from fxpred import m1data
M = {p: m1data.load(pair=p) for p in ("USDJPY", "EURJPY", "EURUSD")}
IX = {p: m.index.values.astype("datetime64[s]").astype(np.int64) for p, m in M.items()}
OP = {p: m.Open.values for p, m in M.items()}
PIP = {"USDJPY": .01, "EURJPY": .01, "EURUSD": .0001}
D = pd.date_range("2004-01-05", "2026-11-23", freq="B")
def at(p, tz, hm, days=D, shift=0):
    """各日の現地時刻 hm の値 (その時刻から10分以内の最初の1分足の始値)"""
    h, m = hm
    t = (pd.DatetimeIndex(days) + pd.Timedelta(days=shift) + pd.Timedelta(hours=h, minutes=m)).tz_localize(tz, nonexistent="shift_forward", ambiguous=True).tz_convert("UTC")
    s = t.values.astype("datetime64[s]").astype(np.int64); i = np.searchsorted(IX[p], s); i = np.minimum(i, len(IX[p]) - 1)
    v = OP[p][i].astype(float); v[(IX[p][i] - s > 600) | (IX[p][i] < s)] = np.nan
    return pd.Series(v, index=days)
T, N, L, F = "Asia/Tokyo", "America/New_York", "Europe/London", "Europe/Berlin"
hol = {d for y in range(2003, 2028) for d, _ in jpholiday.year_holidays(y)}
biz = pd.Series([d.date() not in hol and not (d.month == 1 and d.day <= 3) and not (d.month == 12 and d.day == 31) for d in D], index=D)
BD = D[biz.values]
def gotobi():
    out = set()
    for per in pd.period_range("2004-01", "2026-11", freq="M"):
        for q in (5, 10, 15, 20, 25, per.days_in_month):
            c = BD[BD <= pd.Timestamp(per.year, per.month, q)]
            if len(c): out.add(c[-1])
    return pd.Series(D.isin(list(out)), index=D)
G = gotobi(); R = []
def test(name, side, a, b, mask=None, p="USDJPY", cost=.4, show=True):
    x = (side * (b - a) / PIP[p] - cost)
    if mask is not None: x = x[mask.reindex(x.index).fillna(False).astype(bool)]
    x = x.dropna(); y = x.index.year; s = [x[y < 2016], x[(y >= 2016) & (y < 2024)], x[y >= 2024]]
    t = lambda v: v.mean() / v.std() * len(v) ** .5 if len(v) > 5 else 0
    g = x.groupby(y).mean()
    if show: print(f"{name:52s} {len(x):5d}回 | " + " | ".join(f"{v.mean():+6.2f} t{t(v):5.2f}" for v in s) + f" | 全 t{t(x):5.2f} プラスの年 {(g > 0).sum()}/{len(g)} 標準偏差{x.std():.0f}")
    R.append((name, t(x))); return x
if __name__ == "__main__":
    print("1回の平均pips (費用込み): 〜2015 | 2016〜2023 | 2024〜")
    fix, ny17 = at("USDJPY", T, (9, 55)), at("USDJPY", T, (8, 0))
    print("-- A 東京の仲値 (Ito・Yamada 2017 / Krohn ほか 2024)")
    for nm, m in (("五十日", G), ("五十日でない営業日", biz & ~G), ("日本の休日 (仲値なし=効果は消えるはず)", ~biz)):
        test(f"A1 8:00買い→9:55 {nm}", 1, ny17, fix, m); test(f"A2 9:55売り→12:00 {nm}", -1, fix, at("USDJPY", T, (12, 0)), m)
        test(f"A3 9:55売り→15:00 {nm}", -1, fix, at("USDJPY", T, (15, 0)), m)
    print("-- B 欧州ECBの公示 14:15 (フランクフルト)・ロンドン16時・ロンドン後")
    ecb, lon = at("USDJPY", F, (14, 15)), at("USDJPY", L, (16, 0))
    test("B1 ドル買い 8:00ロンドン→ECB", 1, at("USDJPY", L, (8, 0)), ecb); test("B2 ドル売り ECB→ロンドン16時", -1, ecb, lon)
    test("B3 ドル買い ロンドン16時→NY16:30", 1, lon, at("USDJPY", N, (16, 30)))
    test("B4 EURUSD 売り 8:00ロンドン→ECB", -1, at("EURUSD", L, (8, 0)), at("EURUSD", F, (14, 15)), p="EURUSD"); test("B5 EURUSD 買い ロンドン16時→NY16:30", 1, at("EURUSD", L, (16, 0)), at("EURUSD", N, (16, 30)), p="EURUSD")
    print("-- C 休みと期末の実需")
    nb = pd.Series([(BD[min(BD.searchsorted(d, side='right'), len(BD) - 1)] - d).days for d in D], index=D)
    pre = biz & (nb >= 4)      # 次の営業日まで4日以上 = 3連休以上の前
    post = pd.Series(np.r_[False, pre.values[:-1]], index=D); prevb = pd.Series([(d - BD[BD.searchsorted(d) - 1]).days if BD.searchsorted(d) > 0 else 1 for d in D], index=D); post = biz & (prevb >= 4)
    for nm, m in (("3連休以上の前日", pre), ("3連休以上の明け", post)):
        test(f"C1 8:00買い→9:55 {nm}", 1, ny17, fix, m); test(f"C2 9:55売り→12:00 {nm}", -1, fix, at("USDJPY", T, (12, 0)), m)
    last = pd.Series(False, index=D)
    for (y, mo), g in pd.Series(BD, index=BD).groupby([BD.year, BD.month]):
        if mo in (3, 6, 9, 12): last[g.index[-5:]] = True
    test("C3 四半期末の最後の5営業日 8:00買い→9:55", 1, ny17, fix, last); test("C4 四半期末の最後の5営業日 9:55売り→12:00", -1, fix, at("USDJPY", T, (12, 0)), last)
    print("-- D 日中の勢い (Baltussen ほか 2021): その日の動きの向きに最後の30分")
    c0, c1 = at("USDJPY", N, (14, 30)), at("USDJPY", N, (15, 0)); prev = c1.shift(1)
    test("D1 前日NY15時→14:30の向きに 14:30→15:00", np.sign(c0 - prev), c0, c1); mv = (c0 - prev).abs(); big = mv > mv.rolling(250, min_periods=100).quantile(.8).shift()
    test("D2 同じ・大きく動いた日 (上位2割) だけ", np.sign(c0 - prev), c0, c1, big)
    print("-- E 週明けの窓 (Dao ほか): 逆向き")
    fri = at("USDJPY", N, (16, 50)); mon = at("USDJPY", T, (8, 0)); e = pd.Series(D.dayofweek == 0, index=D); fp = fri.shift(1); gap = mon - fp
    gb = e & (gap.abs() > .2); test("E1 20pips以上の窓 月曜8時→NY15時", -np.sign(gap), mon, c1, gb); test("E2 同じ 月曜8時→金曜NY15時", -np.sign(gap), mon, c1.shift(-4), gb)
    print("-- F 日足の流れ (CTA): 過去の向きに1日ずつ持つ (NY15時→翌NY15時)")
    for n in (20, 60, 120, 250): test(f"F 過去{n}日の向き", np.sign(c1 - c1.shift(n)), c1, c1.shift(-1), cost=.05)
    print("-- G 仲値を円の側から (ユーロ円・ユーロドル)")
    for p in ("EURJPY", "EURUSD"): test(f"G {p} 9:55売り→12:00 五十日", -1, at(p, T, (9, 55)), at(p, T, (12, 0)), G, p=p, cost=.6)
    print(len(R), "通り。偶然だけでも一番良い t は", round(float(np.mean([np.abs(np.random.default_rng(i).normal(size=len(R))).max() for i in range(2000)])), 2), "くらいになる")
