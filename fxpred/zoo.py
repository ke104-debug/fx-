"""作戦の動物園: 5万→1年で100万の課題のために、作戦の種類を大きく増やして GitHub Actions で総当たりする (利用者の指示 2026-11-30)。

作戦の種類 (家族) × 時間足 × パラメータ × 絞り込み × 決済 で数千通りの作戦を作り、年ごとに倍率・資金管理を変えて複利で計算する。
計算は Actions の並列 (million-zoo.yml) で分担し、最後にまとめて組み合わせ・未来を見ない選び方 (ウォークフォワード) まで行う。

組織4の指摘 (reports/million_orgs/org4.md) を最初から直してある:
- 決済は決済した足の終わりで計上 (#1)。同じ時刻に入る取引は両方の順で計算し、悪い方を使う (#2)
- 取引は年末に手じまい (年をまたがない) (#3)。ATR は3つの差の最大 (#10)
- 1分足の欠けた平日をまたぐ取引は数えない (#4)。日本時間5〜7時 (売値だけのデータのロールオーバーの見かけの動き) には入らない (#5)
- 手数料は 往復0.2pips × 時間帯の倍率 (costs.DEFAULT) + 滑り0.1pips (#6)。比較用に一律0.8pipsも
未来の情報: 合図は確定した足まで (rolling/ewm/shift)、入るのは次の足の始値。同じ足で損切りと利確なら損切り。窓は始値で決済"""
import os

import numpy as np
import pandas as pd
try:
    from numba import njit  # noqa: E402
except ImportError:   # 夜の復習 (見逃しの反省) など numba の無い所でも動かす (2026-12-07 点検 NG: missed.csv が5日増えていない)
    from .explore import njit  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
YEARS = list(range(2004, 2027))
TF_BARS = {"15min": 96, "1h": 24, "4h": 6, "1D": 1}


# ------------------------------------------------------------------ データ
def bars(m1: pd.DataFrame, tf: str) -> pd.DataFrame:
    d = m1.resample(tf, label="left", closed="left").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    c, hi, lo = d.Close, d.High, d.Low
    tr = pd.concat([hi - lo, (hi - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    pd_ = TF_BARS[tf]
    d["jst_h"] = (d.index + pd.Timedelta(hours=9)).hour
    d["wd"] = (d.index + pd.Timedelta(hours=9)).weekday
    d["up"] = c.ewm(span=20 * pd_).mean().diff(pd_) > 0                       # 20日の流れ
    d["up3"] = c.ewm(span=3 * pd_).mean().diff(max(pd_ // 10, 1)) > 0          # 3日の流れ
    d.attrs["per_day"] = pd_
    return d[d.atr > 0]


def missing_days() -> np.ndarray:
    p = os.path.join(ROOT, "tools", "million", "missing_days.csv")
    if not os.path.exists(p):
        return np.array([], dtype="datetime64[ns]")
    return np.sort(pd.to_datetime(pd.read_csv(p).iloc[:, 0]).values.astype("datetime64[ns]"))


# ------------------------------------------------------------------ 取引の再現 (年末に手じまい)
@njit(cache=True)
def gen(O, H, L, C, A, sig, cost, dead, sl, tp, trail, be, hold, stack, xl, xh):
    n = len(O)
    ent = np.empty(n, np.int64); ext = np.empty(n, np.int64); R = np.empty(n); rk = np.empty(n)
    m = 0; busy = -1
    for i in range(n - 2):
        s = sig[i]
        if s == 0 or not (A[i] > 0) or (not stack and i <= busy):
            continue
        e = O[i + 1]; a = A[i]
        stop = e - s * sl * a; tgt = e + s * tp * a if tp > 0 else np.nan
        best = e; j = i + 1; px = np.nan
        while True:
            if (s == 1 and L[j] <= stop) or (s == -1 and H[j] >= stop):
                px = stop
                if (s == 1 and O[j] < stop) or (s == -1 and O[j] > stop):
                    px = O[j]
                # 指標の発表から5分 (xl・xh = その1分ごとの安値・高値。無い足は NaN) に損切りに届いたら、
                # 届いた1分の一番不利な値で決済 (2026-12-24 見直し3)
                for q in range(xl.shape[1]):
                    if s == 1 and xl[j, q] <= stop:
                        px = min(px, xl[j, q]); break
                    if s == -1 and xh[j, q] >= stop:
                        px = max(px, xh[j, q]); break
                break
            if tp > 0 and ((s == 1 and H[j] >= tgt) or (s == -1 and L[j] <= tgt)):
                px = tgt; break
            if j - i >= hold or j >= dead[i] or j >= n - 1:
                px = C[j]; break
            if s == 1:
                best = max(best, H[j])
            else:
                best = min(best, L[j])
            if be > 0 and s * (best - e) >= be * a:
                stop = max(stop, e) if s == 1 else min(stop, e)
            if trail > 0:
                ts = best - s * trail * a
                stop = max(stop, ts) if s == 1 else min(stop, ts)
            j += 1
        ent[m] = i + 1; ext[m] = j; R[m] = (s * (px - e) - cost[i]) / (sl * a); rk[m] = sl * a / C[i]
        m += 1; busy = j
    return ent[:m], ext[:m], R[:m], rk[:m]


_EV: dict = {}


def _ev(d) -> tuple[np.ndarray, np.ndarray]:
    """指標の発表から5分の1分ごとの安値・高値 (weekend_lab._bars が付ける)。無ければ空。同じ表を何百回も使うので覚えておく"""
    if "ev_lo0" not in d:
        z = np.zeros((len(d), 0)); return z, z
    import weakref
    got = _EV.get(id(d))
    if got is None or got[0]() is not d:
        _EV.clear()
        _EV[id(d)] = got = (weakref.ref(d), *(np.column_stack([d[f"{k}{q}"].values for q in range(5)]).astype(np.float64) for k in ("ev_lo", "ev_hi")))
    return got[1], got[2]


def trades(d: pd.DataFrame, sig, ex: dict, stack=False, flat_cost=None, miss=None) -> pd.DataFrame:
    """合図 → 取引の表 (entry_ns, exit_ns, R, rk = 損切り幅/値段)。rk×倍率 = 1回の損切りで失う資金の割合"""
    # 合図は +1 / -1 / 0 だけ (2026-11-30: 欠けた値 (NaN) を整数にした -9.2e18 が合図に混ざり、2004年が10の19乗円になった誤りの再発防止)
    s = np.sign(np.nan_to_num(np.asarray(sig, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)).astype(np.int64)
    s[np.isin(d.jst_h.values, (5, 6, 7))] = 0                           # ロールオーバーの時間には入らない
    from . import costs
    mult = np.array([costs.DEFAULT.get(h, 1.0) for h in range(24)])
    cost = (np.full(len(d), flat_cost) if flat_cost is not None else 0.2 * mult[d.jst_h.values] + 0.1) / 100
    yr = d.index.year.values
    last = np.r_[np.where(np.diff(yr) != 0)[0], len(d) - 1]                 # 各年の最後の足
    dead = last[np.searchsorted(np.unique(yr), yr)]
    O, H, L, C, A = (d[k].values.astype(np.float64) for k in ("Open", "High", "Low", "Close", "atr"))
    e, x, R, rk = gen(O, H, L, C, A, s, cost, dead, ex.get("sl", 1.0), ex.get("tp", 0.0), ex.get("trail", 0.0),
                      ex.get("be", 0.0), ex.get("hold", 10 ** 9), stack,
                      *_ev(d))
    bar = (d.index[1:] - d.index[:-1]).to_series().mode().iat[0]
    t = pd.DataFrame({"entry": d.index[e], "exit": d.index[x] + bar, "R": R, "rk": rk})
    if miss is not None and len(miss) and len(t):                           # 欠けた平日をまたぐ取引は数えない
        k0 = np.searchsorted(miss, t.entry.values.astype("datetime64[ns]")); k1 = np.searchsorted(miss, t.exit.values.astype("datetime64[ns]"))
        t = t[k1 == k0]
    return t.reset_index(drop=True)


# ------------------------------------------------------------------ 資金の計算 (年ごと、合計25倍まで、100万で止める)
@njit(cache=True)
def _sim(en, xn, R, rk, lev, cap, init, goal):
    eq = init; peak = init; mdd = 0.0
    k = len(en)
    open_x = np.empty(k, np.int64); open_p = np.empty(k); open_l = np.empty(k); no = 0
    for t in range(k):
        # 入る前に、決済が済んだものを清算 (決済は足の終わりで計上)
        w = 0
        for q in range(no):
            if open_x[q] <= en[t]:
                eq += open_p[q]
            else:
                open_x[w] = open_x[q]; open_p[w] = open_p[q]; open_l[w] = open_l[q]; w += 1
        no = w
        peak = max(peak, eq); mdd = max(mdd, 1 - eq / peak)
        if eq <= init * 0.02 or eq >= goal:
            break
        used = 0.0
        for q in range(no):
            used += open_l[q]
        L = min(lev[t], cap - used)
        if L < 0.5:
            continue
        open_x[no] = xn[t]; open_p[no] = max(eq * L * rk[t] * R[t], -eq); open_l[no] = L; no += 1
    for q in range(no):
        eq += open_p[q]
    peak = max(peak, eq); mdd = max(mdd, 1 - eq / peak)
    return eq, mdd


def year_sim(parts: list, init=5.0, goal=100.0, cap=25.0) -> dict:
    """parts = [(取引の表, 倍率), ...]。年ごとの最終資金 (万円)。同時刻の入りは両方の順で計算して悪い方"""
    t = pd.concat([p.assign(lev=float(L), k=i) for i, (p, L) in enumerate(parts)], ignore_index=True)
    out = {}
    if t.empty:
        return {y: init for y in YEARS}
    yr = t.entry.dt.year.values
    for y in YEARS:
        g = t[yr == y]
        if g.empty:
            out[y] = init; continue
        res = []
        for asc in (True, False):
            g2 = g.sort_values(["entry", "k"], ascending=[True, asc], kind="stable")
            res.append(_sim(g2.entry.values.astype("int64"), g2.exit.values.astype("int64"), g2.R.values, g2.rk.values,
                            g2.lev.values, cap, init, goal)[0])
            if len(parts) == 1:
                break
        out[y] = float(min(res))
    return out


# ------------------------------------------------------------------ 作戦の家族 (合図は確定した足まで)
def _cross(a, b):
    a, b = np.asarray(a), np.asarray(b)
    pa, pb = np.r_[np.nan, a[:-1]], np.r_[np.nan, b[:-1]]
    return np.where((a > b) & (pa <= pb), 1, np.where((a < b) & (pa >= pb), -1, 0))


def _filt(d, sig, f):
    up, up3 = d.up.values, d.up3.values
    if f == "流れ20日":
        return np.where((sig == 1) & up | (sig == -1) & ~up, sig, 0)
    if f == "流れ3日と20日":
        return np.where((sig == 1) & up & up3 | (sig == -1) & ~up & ~up3, sig, 0)
    if f == "買いだけ":
        return np.where(sig == 1, 1, 0)
    if f == "運用時間":
        jh = d.jst_h.values
        return np.where((jh >= 10) | (jh < 1), sig, 0)
    return sig


def families(d: pd.DataFrame, tf: str):
    """(名前, 合図) を次々に出す"""
    c, hi, lo, pd_ = d.Close, d.High, d.Low, d.attrs["per_day"]
    out = []
    # 1 高値・安値の更新 (ブレイク)
    for n in (10, 20, 55, 100, 200):
        hh, ll = hi.rolling(n).max().shift(1), lo.rolling(n).min().shift(1)
        out.append((f"ブレイク{n}本", np.where(c > hh, 1, np.where(c < ll, -1, 0))))
    # 2 移動平均のクロス
    for a, b in ((5, 20), (10, 50), (20, 100), (50, 200)):
        out.append((f"平均クロス{a}/{b}", _cross(c.ewm(span=a).mean(), c.ewm(span=b).mean())))
    # 3 ボリンジャー: スクイーズからの抜け・バンドウォーク・2σの逆張り
    m20, sd = c.rolling(20).mean(), c.rolling(20).std()
    bw = (4 * sd / m20); sq = bw.rolling(5 * pd_ if pd_ > 1 else 120).rank(pct=True).shift(1) <= 0.15
    out.append(("スクイーズ抜け", np.where(sq & (c > m20 + 2 * sd), 1, np.where(sq & (c < m20 - 2 * sd), -1, 0))))
    walk_u, walk_d = (c > m20 + sd).rolling(5).sum() >= 4, (c < m20 - sd).rolling(5).sum() >= 4
    out.append(("バンドウォーク", np.where(walk_u & ~walk_u.shift(1, fill_value=False), 1, np.where(walk_d & ~walk_d.shift(1, fill_value=False), -1, 0))))
    out.append(("2σ逆張り", np.where(c < m20 - 2 * sd, 1, np.where(c > m20 + 2 * sd, -1, 0))))
    # 4 押し目・戻り (RSI・ストキャス)
    dl = c.diff(); up_, dn_ = dl.clip(lower=0).ewm(alpha=1 / 14).mean(), (-dl.clip(upper=0)).ewm(alpha=1 / 14).mean()
    rsi = 100 - 100 / (1 + up_ / dn_)
    out.append(("RSI押し目", np.where((rsi < 35) & (rsi.shift(1) >= 35), 1, np.where((rsi > 65) & (rsi.shift(1) <= 65), -1, 0))))
    k = 100 * (c - lo.rolling(14).min()) / (hi.rolling(14).max() - lo.rolling(14).min())
    out.append(("ストキャス押し目", np.where((k > 20) & (k.shift(1) <= 20), 1, np.where((k < 80) & (k.shift(1) >= 80), -1, 0))))
    # 5 勢い (時系列モメンタム): N日の騰落の向きが変わった時
    for nd in (1, 5, 20, 60):
        n = max(nd * pd_, 2); mo = np.sign(c - c.shift(n))
        out.append((f"勢い{nd}日", np.nan_to_num(np.where(mo != mo.shift(1), mo, 0))))
    # 6 大きな足に付いていく (急変)
    rz = dl / dl.rolling(max(20 * pd_, 50)).std()
    for z in (2.5, 3.5, 5.0):
        out.append((f"大きな足{z}σ", np.where(rz >= z, 1, np.where(rz <= -z, -1, 0))))
    # 7 はらみ足・NR7 のブレイク
    inside = (hi < hi.shift(1)) & (lo > lo.shift(1)); rng = hi - lo; nr7 = rng <= rng.rolling(7).min()
    for nm, m in (("はらみ足抜け", inside.shift(1, fill_value=False)), ("NR7抜け", nr7.shift(1, fill_value=False))):
        out.append((nm, np.where(m & (c > hi.shift(1)), 1, np.where(m & (c < lo.shift(1)), -1, 0))))
    # 8 平均からの離れの逆張り (流れが弱い時)
    z = (c - c.ewm(span=50).mean()) / c.rolling(50).std()
    out.append(("離れの逆張り", np.where(z < -2.5, 1, np.where(z > 2.5, -1, 0))))
    # 9 流れ×タイミング (トレンド転換ライン)
    if tf in ("15min", "1h", "4h"):
        from . import flowtiming as ft
        old = ft.PER_DAY; ft.PER_DAY = pd_
        try:
            for big, mid in ((3, .5), (5, 1), (10, 2)):
                out.append((f"転換ライン{big}日+{mid}日", ft.trendline_signal(d, big=big, mid=mid)))
        finally:
            ft.PER_DAY = old
    # 10 時間の作戦 (15分足・1時間足): 東京の値幅をロンドンで抜ける・NY の始まりの勢い・週明けの窓
    if tf in ("15min", "1h"):
        jh = d.jst_h.values; day = (d.index + pd.Timedelta(hours=9)).normalize()
        tok = d[(jh >= 9) & (jh < 15)].groupby(day[(jh >= 9) & (jh < 15)]).agg({"High": "max", "Low": "min"})
        th, tl = tok.High.reindex(day).values, tok.Low.reindex(day).values
        lon = (jh >= 16) & (jh < 20)
        out.append(("東京の値幅をロンドンで抜ける", np.where(lon & (c.values > th), 1, np.where(lon & (c.values < tl), -1, 0))))
        ny = (jh == 22) | (jh == 23)
        mo3 = np.sign(c - c.shift(max(pd_ // 8, 1))).values
        out.append(("NYの始まりの勢い", np.nan_to_num(np.where(ny, mo3, 0))))
        wk = d.wd.values; first = (wk == 0) & (np.r_[True, wk[:-1] != 0])
        gap = (d.Open - c.shift(1)).values
        out.append(("週明けの窓埋め", np.where(first & (gap > 0), -1, np.where(first & (gap < 0), 1, 0))))
        out.append(("週明けの窓に付く", np.where(first & (gap > 0), 1, np.where(first & (gap < 0), -1, 0))))
        # 雇用統計 (第1金曜): 発表後の最初の足の向きに付いていく / 逆張り
        from . import strategies as st
        ev = st.events(d.index)
        pos = np.searchsorted(d.index.values, ev.values.astype("datetime64[ns]"))
        e_sig = np.zeros(len(d), int)
        for p in pos:
            if 0 <= p < len(d) - 1:
                e_sig[p] = int(np.sign(c.iat[p] - d.Open.iat[p]))
        out.append(("指標の最初の足に付く", e_sig)); out.append(("指標の最初の足の逆", -e_sig))
    return [(nm, np.nan_to_num(np.asarray(s, dtype=float)).astype(int)) for nm, s in out]


EXITS = {"損1・追2": dict(sl=1.0, trail=2.0, be=1.0, hold=10 ** 6), "損1.5・利3": dict(sl=1.5, tp=3.0),
         "損2・追4": dict(sl=2.0, trail=4.0, hold=10 ** 6), "損1・利1.5": dict(sl=1.0, tp=1.5), "損1・時間": dict(sl=1.0, hold=0)}
HOLD = {"15min": 32, "1h": 24, "4h": 12, "1D": 5}       # 『時間』で決済する時の本数 (約8時間〜1週間)
FILTERS = ["なし", "流れ20日", "流れ3日と20日", "買いだけ"]


def specs():
    """全部の作戦の設定 (時間足, 家族, 絞り込み, 決済, 重ね持ち)。シャードで分けるための一覧"""
    from itertools import product
    fams = ["ブレイク10本", "ブレイク20本", "ブレイク55本", "ブレイク100本", "ブレイク200本", "平均クロス5/20", "平均クロス10/50",
            "平均クロス20/100", "平均クロス50/200", "スクイーズ抜け", "バンドウォーク", "2σ逆張り", "RSI押し目", "ストキャス押し目",
            "勢い1日", "勢い5日", "勢い20日", "勢い60日", "大きな足2.5σ", "大きな足3.5σ", "大きな足5.0σ", "はらみ足抜け", "NR7抜け",
            "離れの逆張り", "転換ライン3日+0.5日", "転換ライン5日+1日", "転換ライン10日+2日", "東京の値幅をロンドンで抜ける",
            "NYの始まりの勢い", "週明けの窓埋め", "週明けの窓に付く", "指標の最初の足に付く", "指標の最初の足の逆"]
    out = []
    for tf, fam, f, ex, stack in product(TF_BARS, fams, FILTERS, EXITS, (False, True)):
        if stack and ex in ("損1・利1.5", "損1・時間"):
            continue
        out.append((tf, fam, f, ex, stack))
    return out
