"""通常の相場 (79%) で、流れに乗るのとは別の仕組みで稼げる作戦を23年で探す (2026-12-10 利用者『組織はすべての相場で戦えるように』・ChatGPT/Gemini との議論の案)。
どれも時刻や値段の構造で決まる取引。1分足 (Dukascopy 2003-2026)・手数料+滑り 往復0.4pips を引いた pips。作る = 〜2015 / 確かめ = 2016〜。
比べる相手 (偽物を見抜くため): 同じ決まりを『効く理由が無い時刻・日』に当てた場合。
  A 週明けの窓埋め         : 金曜の終値と週明けの始値の差が10pips以上 → 埋める向きに入る。金曜の終値で利確・窓と同じ幅で損切り・8時間
  B 五十日の仲値の後の売り : 五十日の 9:55→12:00 の売り。8:00→9:55 に上がった日 / 上がらなかった日に分ける (仲値に向けた買いの巻き戻し)
  C 東京の夕方の戻り       : 15:00 (日本) にその日 9:00 からの値幅の上側2割にいれば売り・下側2割なら買い、17:00 で手じまい
  D NY の夜の行き過ぎの戻り: 22:00 (日本) に 16:00 からの動きが普段の1.5倍以上なら逆に入り、翌1:00 で手じまい
  E オプションの行使価格への吸着: NY 9:00 に一番近い 50銭の節目から 5〜20pips 離れていれば節目の向きに入り、NY 10:00 (行使の締め切り) で手じまい。
                              比べる相手は同じ決まりを NY 11:00→12:00 (締め切りの無い時刻) に当てたもの
結果: reports/normal_orgs.md と /tmp/normal_orgs.pkl"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from fxpred import m1data, regime as rg, explore as ex  # noqa: E402
from fxpred.weekend_lab import gotobi_days  # noqa: E402

COST = 0.4


def px_at(m, local: pd.DatetimeIndex, tol="5min"):
    t = local.tz_convert("UTC")
    idx = m.index
    k = np.minimum(idx.searchsorted(t), len(idx) - 1)
    ok = (idx[k] >= t) & ((idx[k] - t) <= pd.Timedelta(tol))
    return np.where(ok, m.Open.values[k], np.nan)


def days_local(m, tz):
    d = pd.DatetimeIndex(m.index.tz_convert(tz).normalize().unique()).tz_localize(None)
    return d[d.weekday < 5]


def loc(days, tz, h, mi=0):
    return (days + pd.Timedelta(hours=h, minutes=mi)).tz_localize(tz, ambiguous="NaT", nonexistent="NaT")


def summary(name, t, base=None):
    """t: DataFrame(day, pips)"""
    t = t.dropna(subset=["pips"])
    y = t.day.dt.year
    b, c = t.pips[y <= 2015], t.pips[y >= 2016]
    se = t.pips.std() / np.sqrt(len(t)) if len(t) > 2 else np.nan
    yr = t.groupby(y).pips.mean()
    row = {"作戦": name, "回数": len(t), "1年の回数": round(len(t) / max(y.nunique(), 1), 1), "平均pips": round(t.pips.mean(), 2),
           "勝率": f"{(t.pips > 0).mean():.0%}", "作る": round(b.mean(), 2), "確かめ": round(c.mean(), 2),
           "2022-": round(t.pips[y >= 2022].mean(), 2), "t": round(t.pips.mean() / se, 1) if se and se > 0 else np.nan,
           "プラスの年": f"{(yr > 0).sum()}/{len(yr)}", "手数料2倍": round(t.pips.mean() - COST, 2), "ばらつき": round(t.pips.std(), 1)}
    if base is not None:
        row["比べる相手"] = round(base.pips.mean(), 2)
    return row


def main():
    m = m1data.load()
    O, H, L, C = (m[k].values for k in ("Open", "High", "Low", "Close"))
    T = m.index
    rows, store = [], {}

    # A 週明けの窓
    wk = []
    gaps = np.where((T[1:] - T[:-1]) > pd.Timedelta(hours=24))[0]
    for g in gaps:
        if T[g + 1].weekday() not in (6, 0):
            continue
        fri, op = C[g], O[g + 1]
        gap = (op - fri) * 100
        if abs(gap) < 10 or abs(gap) > 150:
            continue
        s = -np.sign(gap)
        stop = op + np.sign(gap) * abs(gap) / 100
        end = T[g + 1] + pd.Timedelta(hours=8)
        j = g + 1; out = None
        while j < len(T) and T[j] < end:
            if (s == 1 and L[j] <= stop) or (s == -1 and H[j] >= stop):
                out = stop; break
            if (s == 1 and H[j] >= fri) or (s == -1 and L[j] <= fri):
                out = fri; break
            j += 1
        if out is None:
            out = C[min(j, len(T) - 1)]
        wk.append({"day": T[g + 1].tz_localize(None).normalize(), "pips": s * (out - op) * 100 - COST, "gap": gap})
    a = pd.DataFrame(wk)
    rows.append(summary("A 週明けの窓埋め (10pips以上)", a)); store["A"] = a
    rows.append(summary("A' 窓が30pips以上の時だけ", a[a.gap.abs() >= 30]))

    # B 五十日の仲値の後の売り (条件つき)
    tz = "Asia/Tokyo"
    d = days_local(m, tz)
    gb = gotobi_days(d)
    p8, p955, p12 = px_at(m, loc(d, tz, 8)), px_at(m, loc(d, tz, 9, 55)), px_at(m, loc(d, tz, 12))
    b = pd.DataFrame({"day": d, "pips": -(p12 - p955) * 100 - COST, "pre": (p955 - p8) * 100, "gb": [x in gb for x in d]})
    g1, g0 = b[b.gb], b[~b.gb]
    rows.append(summary("B 五十日 仲値の後の売り (9:55→12:00)", g1, g0))
    rows.append(summary("B+ 8時から仲値までに5pips以上上がった五十日だけ", g1[g1.pre >= 5], g0[g0.pre >= 5]))
    rows.append(summary("B- 上がらなかった五十日", g1[g1.pre < 5], g0[g0.pre < 5]))
    store["B"] = b

    # C 東京の夕方の戻り
    p9 = px_at(m, loc(d, tz, 9)); p15 = px_at(m, loc(d, tz, 15)); p17 = px_at(m, loc(d, tz, 17))
    hi, lo = np.full(len(d), np.nan), np.full(len(d), np.nan)
    lt = T.tz_convert(tz)
    s9 = loc(d, tz, 9).tz_convert("UTC"); s15 = loc(d, tz, 15).tz_convert("UTC")
    for i in range(len(d)):
        a0, a1 = T.searchsorted(s9[i]), T.searchsorted(s15[i])
        if a1 - a0 > 200:
            hi[i], lo[i] = H[a0:a1].max(), L[a0:a1].min()
    pos = (p15 - lo) / (hi - lo)
    side = np.where(pos >= 0.8, -1, np.where(pos <= 0.2, 1, 0))
    c = pd.DataFrame({"day": d, "pips": side * (p17 - p15) * 100 - COST, "side": side})
    c = c[c.side != 0]
    rows.append(summary("C 東京の夕方の戻り (15:00→17:00)", c)); store["C"] = c

    # D NY の夜の行き過ぎの戻り
    p16, p22 = px_at(m, loc(d, tz, 16)), px_at(m, loc(d, tz, 22))
    p01 = px_at(m, loc(d + pd.Timedelta(days=1), tz, 1))
    mv = (p22 - p16) * 100
    sd = pd.Series(mv).rolling(250, min_periods=60).std().shift(1).values
    z = mv / sd
    side = np.where(z >= 1.5, -1, np.where(z <= -1.5, 1, 0))
    dd = pd.DataFrame({"day": d, "pips": side * (p01 - p22) * 100 - COST, "side": side})
    dd = dd[dd.side != 0]
    rows.append(summary("D NYの夜の行き過ぎの戻り (22:00→翌1:00)", dd)); store["D"] = dd

    # E オプションの行使価格への吸着
    tzn = "America/New_York"
    dn = days_local(m, tzn)
    def pin(h0, h1):
        a0, a1 = px_at(m, loc(dn, tzn, h0)), px_at(m, loc(dn, tzn, h1))
        lvl = np.round(a0 * 2) / 2
        dist = (a0 - lvl) * 100
        side = np.where((np.abs(dist) >= 5) & (np.abs(dist) <= 20), -np.sign(dist), 0)
        t = pd.DataFrame({"day": dn, "pips": side * (a1 - a0) * 100 - COST, "side": side})
        return t[t.side != 0]
    e, e_base = pin(9, 10), pin(11, 12)
    rows.append(summary("E 50銭の節目への吸着 (NY 9:00→10:00)", e, e_base)); store["E"] = e

    # 相場の状態 (日本時間 9時に確定していた1時間足) で分けた成績
    h1 = ex.bars(tf="1h", src=m.copy())
    reg = rg.label(h1)
    r = pd.DataFrame(rows)
    out = ["# 通常の相場で戦う作戦の候補 (23年・1分足・往復0.4pips込みの pips)", "",
           "作る = 〜2015 / 確かめ = 2016〜。比べる相手 = 効く理由の無い日・時刻に同じ決まりを当てた平均 pips", "",
           r.to_markdown(index=False), ""]
    for k, t in store.items():
        tt = t.copy()
        key = pd.DatetimeIndex(tt.day).tz_localize("Asia/Tokyo") + pd.Timedelta(hours=8)
        rr = reg.reindex(key.tz_convert("UTC").floor("h"), method="ffill").values
        tt["相場"] = [rg.NAMES.get(x, "不明") for x in rr]
        g = tt.groupby("相場").pips.agg(["count", "mean"]).round(2)
        out.append(f"- {k} 相場の状態ごと: " + " / ".join(f"{i} {int(v['count'])}回 {v['mean']:+.2f}pips" for i, v in g.iterrows()))
    open("reports/normal_orgs.md", "w").write("\n".join(out) + "\n")
    pd.to_pickle(store, "/tmp/normal_orgs.pkl")
    print("\n".join(out))


if __name__ == "__main__":
    main()
