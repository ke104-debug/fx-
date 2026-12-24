"""スキャルピングの毎週の研究と紙の運用で共通に使う計算 (2026-12-24 利用者『スキャルピングでの利益を徹底研究。これは毎週やろう』)。
研究 (23年の1分足) と紙の運用 (5分監視の1分足 bars1.pkl) で、合図・約定・コストの計算を1つにそろえる。通知・売買の決まりには使わない。

- 約定の決まり (2026-12-24 の見直しで見つかった『理想の値段で約定する』甘さを入れない):
  入るのは次の足の始値。損切りを飛び越えて始まった足は、その始値で決済 (窓の損をそのまま数える)。
  指標の発表の時刻 (RELEASES) の前後5分は入らない。発表の足で損切りに当たったら、その足の一番不利な値で決済する
- コスト: ドル円 往復 0.3pips (原則固定スプレッド 0.2 + 滑り 0.1)。入るのは日本時間 9:00〜翌0:59、持つのは最長4時間・固定スプレッドの終わる 2:59 まで
- 指標は直近2日分までの値だけで計算する (紙の運用は5日分の1分足しか無いので、同じ合図を出せるように)
- 比べる相手: 同じ時刻・同じ絞り込みの別の日に、同じ回数・同じ買い売りの割合で適当に入る (match_random)。
  もう1つは、同じ取引の向きをコイン投げで決めた時の平均 (Rcoin)。同じ時刻に入るだけで出る得を、作戦の力と取り違えないため"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:            # 5分監視には numba が無い
    from .explore import njit

PIP = 0.01
COST = 0.3                     # 往復 pips (ドル円)
TFS = {"1分": 1, "3分": 3, "5分": 5, "10分": 10}
WARM_MIN = 3 * 1440            # これより前の足が無い所の合図は使わない (市場の開いている分の数)
# 毎日この時刻に主な指標・中銀の発表がありうる。発表の無い日も含めて前後5分は入らない (23年分の発表の一覧が無いため、広めに避ける)
RELEASES = (("America/New_York", 8, 30), ("America/New_York", 10, 0), ("America/New_York", 14, 0),
            ("Europe/Berlin", 14, 15), ("Europe/Berlin", 13, 45), ("Europe/London", 9, 30))
SESS = {"9時〜翌1時": None, "東京の朝 9-11時": ("Asia/Tokyo", 9, 11), "東京の昼 11-15時": ("Asia/Tokyo", 11, 15),
        "ロンドン 7-10時": ("Europe/London", 7, 10), "ロンドンの昼 10-13時": ("Europe/London", 10, 13), "NY 8-11時": ("America/New_York", 8, 11)}
FILTERS = ("なし", "流れに沿う", "流れに逆らう", "荒い時", "静かな時", "一直線の時", "もみ合いの時", "損切り幅がコストの20倍以上")
SIDES = ("両方", "買いだけ", "売りだけ")
SIGN = ("付く", "逆らう")
# 損切り・利確・追いかけは ATR(14本) の倍数、時間は分
EXITS = {f"損{sl:g}・利{tp:g}・{h}分" if tp else f"損{sl:g}・{h}分": dict(sl=sl, tp=tp, trail=0.0, minutes=h)
         for sl in (1.5, 2.0, 3.0, 4.0) for tp in (0.0, sl, 1.5 * sl) for h in (30, 60, 120, 240)}
EXITS.update({f"損{sl:g}・追{tr:g}・{h}分": dict(sl=sl, tp=0.0, trail=tr, minutes=h) for sl, tr in ((2.0, 2.0), (2.0, 3.0), (3.0, 3.0)) for h in (60, 120, 240)})


# ------------------------------------------------------------------ 足
def bars(m1: pd.DataFrame, tf: str) -> pd.DataFrame:
    """1分足 → 確定した足だけ"""
    k = TFS[tf]
    last = m1.index[-1] + pd.Timedelta(minutes=1)
    d = m1[["Open", "High", "Low", "Close"]].copy() if k == 1 else m1.resample(f"{k}min", label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    d = d[d.index + pd.Timedelta(minutes=k) <= last]
    c, hi, lo = d.Close, d.High, d.Low
    tr = pd.concat([hi - lo, (hi - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d.attrs["k"] = k
    return d


def _min_from(idx, tz, h, m):
    """現地の h:m から何分たったか (その日の中)"""
    x = idx.tz_convert(tz)
    return np.asarray(x.hour * 60 + x.minute - (h * 60 + m))


class Bars:
    """足と、よく使う値をまとめて持つ"""
    def __init__(self, m1, tf):
        d = bars(m1, tf)
        self.d, self.k = d, TFS[tf]
        k, idx = self.k, d.index
        self.O, self.H, self.L, self.C, self.A = (d[x].values.astype(float) for x in ("Open", "High", "Low", "Close", "atr"))
        self.day = 1440 // k
        ent = idx + pd.Timedelta(minutes=k)                       # この足の合図で入る時刻
        j = ent.tz_convert("Asia/Tokyo")
        jm = np.asarray(j.hour * 60 + j.minute); wd = np.asarray(j.weekday)
        sat = ((wd == 5) & (jm >= 60)) | (wd == 6) | ((wd == 0) & (jm < 540))
        near = np.zeros(len(d), bool); rel = np.zeros(len(d), bool)
        for tz, h, m in RELEASES:
            a = _min_from(ent, tz, h, m)
            near |= (a >= -5) & (a < 5)                             # 発表の前後5分は入らない
            b = _min_from(idx, tz, h, m)
            rel |= (b > -k) & (b < 5)                               # 発表〜5分後を含む足
        gap = np.r_[(idx[1:] - idx[:-1]) > pd.Timedelta(minutes=max(k, 5) * 3), True] if len(d) else np.zeros(0, bool)
        warm = np.arange(len(d)) >= WARM_MIN // k
        self.ok = ((jm >= 540) | (jm < 60)) & ~sat & ~near & ~gap & warm & np.nan_to_num(self.A > 0).astype(bool)
        self.rel = rel
        jb = idx.tz_convert("Asia/Tokyo")
        bid = np.asarray((jb - pd.Timedelta(hours=3)).normalize().asi8)      # 日本時間 3:00 で区切る (固定スプレッドの終わり)
        end = np.r_[np.where(np.diff(bid) != 0)[0], len(d) - 1]
        self.dead = end[np.searchsorted(end, np.arange(len(d)))]
        jd = (jb - pd.Timedelta(hours=7)).normalize()
        jd = jd.where(jd.weekday != 6, jd + pd.Timedelta(days=1))              # 夏の日曜 6時台 (日本時間) に開く分は月曜に入れる
        self.jday = np.asarray(jd.asi8)
        self.ent, self.year = ent, np.asarray(ent.year)
        self.slot = np.asarray(ent.hour * 60 + ent.minute) // k
        self._c = {}

    def memo(self, key, f):
        if key not in self._c:
            x = f()
            # 1分足は1つの値で約70MB。使い回しは合わせて1.2GBまでにし、古いものから捨てる (捨てても計算し直すだけ)
            while self._c and sum(v.nbytes for v in self._c.values()) + x.nbytes > 1.2e9:
                self._c.pop(next(iter(self._c)))
            self._c[key] = x
        return self._c[key]

    def s(self, x):
        return pd.Series(x, index=self.d.index)

    def hh(self, n):          # 直前 n 本の高値 (今の足は含まない)
        return self.memo(("hh", n), lambda: self.s(self.H).rolling(n).max().shift(1).values)

    def ll(self, n):
        return self.memo(("ll", n), lambda: self.s(self.L).rolling(n).min().shift(1).values)

    def ema(self, n):
        return self.memo(("ema", n), lambda: self.s(self.C).ewm(span=n).mean().values)

    def flow(self):           # 流れ: 1日の平均が半日前より上か下か
        def f():
            m = self.s(self.C).rolling(self.day).mean()
            return np.sign(m - m.shift(self.day // 2)).fillna(0).values.astype(int)
        return self.memo("flow", f)

    def sess(self, name):
        def f():
            if SESS[name] is None:
                return self.ok
            tz, a, b = SESS[name]
            x = _min_from(self.ent, tz, a, 0)
            return self.ok & (x >= 0) & (x < (b - a) * 60)
        return self.memo(("sess", name), f)


def _p(x, fill=np.nan):
    return np.r_[fill, x[:-1]]


def _cross(up, dn):
    """条件が新しく成り立った足だけ +1 / -1"""
    u, v = up & ~_p(up, False).astype(bool), dn & ~_p(dn, False).astype(bool)
    return np.where(u, 1, np.where(v, -1, 0))


def _rsi(B, n):
    def f():
        x = B.s(B.C).diff()
        up, dn = x.clip(lower=0).ewm(alpha=1 / n).mean(), (-x.clip(upper=0)).ewm(alpha=1 / n).mean()
        return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50).values
    return B.memo(("rsi", n), f)


# ------------------------------------------------------------------ 入り方。戻り値は『自然な向き』(抜けた方・動いた方)。逆に入る形は SIGN で作る
def t_break(B, n):
    return _cross(B.C > B.hh(n), B.C < B.ll(n))


def t_sweep(B, n):             # 直近の高値・安値を超えたが、終値は中に戻った
    return np.where((B.H > B.hh(n)) & (B.C < B.hh(n)), 1, np.where((B.L < B.ll(n)) & (B.C > B.ll(n)), -1, 0))


def t_open_range(B, city, m):  # 市場の始まり m 分の値幅を、3時間以内に最初に抜ける
    tz, h, mi = {"東京": ("Asia/Tokyo", 9, 0), "ロンドン": ("Europe/London", 8, 0), "NY": ("America/New_York", 9, 30)}[city]
    a = _min_from(B.d.index, tz, h, mi)
    loc = np.asarray(B.d.index.tz_convert(tz).normalize().asi8)
    inr, aft = (a >= 0) & (a + B.k <= m), (a >= m) & (a < m + 180)
    hi = B.s(np.where(inr, B.H, np.nan)).groupby(loc).transform("max").values
    lo = B.s(np.where(inr, B.L, np.nan)).groupby(loc).transform("min").values
    x = np.where(aft & (B.C > hi), 1, np.where(aft & (B.C < lo), -1, 0))      # aft の足からは、始まりの値幅はもう確定している
    first = B.s(np.abs(x)).groupby(loc).cumsum().values == 1
    return np.where(first, x, 0)


def t_prev_day(B):             # 前日 (日本時間7時区切り) の高値・安値を抜ける
    hi, lo = B.s(B.H).groupby(B.jday).max(), B.s(B.L).groupby(B.jday).min()
    H, L = pd.Series(B.jday).map(hi.shift(1)).values, pd.Series(B.jday).map(lo.shift(1)).values
    return _cross(B.C > H, B.C < L)


def t_tokyo_range(B):          # 東京の昼まで (9〜15時) の値幅を、その後に抜ける
    jb = B.d.index.tz_convert("Asia/Tokyo"); m = np.asarray(jb.hour * 60 + jb.minute)
    inr, aft = (m >= 540) & (m + B.k <= 900), (m >= 900) | (m < 60)
    hi = B.s(np.where(inr, B.H, np.nan)).groupby(B.jday).transform("max").values
    lo = B.s(np.where(inr, B.L, np.nan)).groupby(B.jday).transform("min").values
    return _cross(aft & (B.C > hi), aft & (B.C < lo))


def t_day_mean(B, z):          # その日 (日本時間7時から) の平均値から ATR の z 倍離れた
    m = (B.s(B.C).groupby(B.jday).cumsum() / (B.s(B.C).groupby(B.jday).cumcount() + 1)).values
    x = (B.C - m) / B.A
    return _cross(x > z, x < -z)


def t_burst(B, k, z):          # k 本で、普段の揺れの z 倍動いた
    x = (B.C - B.s(B.C).shift(k).values) / (B.s(B.A).shift(k).values * np.sqrt(k))
    return _cross(x > z, x < -z)


def t_rsi(B, n, q):            # 行き過ぎに入った (自然な向き = 動いた方)
    r = _rsi(B, n)
    return _cross(r > 100 - q, r < q)


def t_rsi_back(B, n, q):       # 行き過ぎから戻った (自然な向き = 戻る方)
    r = _rsi(B, n); p = _p(r, 50)
    return np.where((p <= q) & (r > q), 1, np.where((p >= 100 - q) & (r < 100 - q), -1, 0))


def t_boll(B, n, z):
    m, sd = B.s(B.C).rolling(n).mean().values, B.s(B.C).rolling(n).std().values
    return _cross(B.C > m + z * sd, B.C < m - z * sd)


def t_squeeze(B, n):           # 値幅が1日の中で下から2割まで縮んだ後に、n本の高値・安値を抜ける
    w = (B.hh(n) - B.ll(n)); r = B.s(w).rolling(B.day).quantile(.2).values
    return np.where(w <= r, _cross(B.C > B.hh(n), B.C < B.ll(n)), 0)


def t_ema(B, a, b):
    x = np.sign(B.ema(a) - B.ema(b))
    return _cross(x > 0, x < 0)


def t_macd(B, a, b, c):
    m = B.s(B.ema(a) - B.ema(b)); g = np.sign((m - m.ewm(span=c).mean()).values)
    return _cross(g > 0, g < 0)


def t_run(B, n):               # n 本続けて同じ向き
    b = np.sign(B.C - B.O); s = B.s(b).rolling(n).sum().values
    return _cross(s == n, s == -n)


def t_big(B, z):               # 普段の z 倍の大きな足
    return np.where((B.H - B.L) > z * _p(B.A), np.sign(B.C - B.O), 0).astype(int)


def t_wick(B, q):              # 長いひげ (足の q 以上) を残した。自然な向き = ひげと反対
    r = np.maximum(B.H - B.L, 1e-9); big = (B.H - B.L) > B.A
    lo, hi = (np.minimum(B.O, B.C) - B.L) / r, (B.H - np.maximum(B.O, B.C)) / r
    return np.where(big & (lo > q), 1, np.where(big & (hi > q), -1, 0))


def t_engulf(B):               # 前の足を包む足
    po, pc = _p(B.O), _p(B.C); big = (B.H - B.L) > B.A
    return np.where(big & (pc < po) & (B.C > po) & (B.O <= pc), 1, np.where(big & (pc > po) & (B.C < po) & (B.O >= pc), -1, 0))


def t_inside(B):               # はらみ足の次に抜ける
    ph, pl = _p(B.H), _p(B.L); ins = _p((B.H < ph) & (B.L > pl), False).astype(bool)
    return np.where(ins & (B.C > ph), 1, np.where(ins & (B.C < pl), -1, 0))


def t_round(B, step):          # キリの良い値 (step 円ごと) を、2時間ぶりに越える
    g = np.floor(B.C / step); p = _p(g); n = max(120 // B.k, 2)
    lv = np.where(g > p, g * step, p * step)
    up = (g > p) & (B.hh(n) < lv + 1e-9) ; dn = (g < p) & (B.ll(n) > lv - 1e-9)
    return np.where(up, 1, np.where(dn, -1, 0))


def t_pull(B, n):              # 流れの途中で EMA n に触れて戻る
    e, f = B.ema(n), B.flow()
    return np.where((f == 1) & (B.L < e) & (B.C > e) & (B.C > B.O), 1, np.where((f == -1) & (B.H > e) & (B.C < e) & (B.C < B.O), -1, 0))


def t_edge(B, n):              # n本の値幅の端1割から、内側へ戻る足
    h, l = B.hh(n), B.ll(n); w = h - l
    return np.where((B.L < l + .1 * w) & (B.C > B.O) & (B.C > l), 1, np.where((B.H > h - .1 * w) & (B.C < B.O) & (B.C < h), -1, 0))


TRIG = {}
for _n in (12, 24, 48, 96, 144):
    TRIG[f"{_n}本の高値安値の抜け"] = (t_break, (_n,))
for _n in (24, 48, 96, 144):
    TRIG[f"{_n}本の高値安値を超えて戻る"] = (t_sweep, (_n,))
for _c in ("東京", "ロンドン", "NY"):
    for _m in (30, 60):
        TRIG[f"{_c}の始まり{_m}分の値幅の抜け"] = (t_open_range, (_c, _m))
TRIG["前日の高値安値の抜け"] = (t_prev_day, ())
TRIG["東京時間の値幅の抜け"] = (t_tokyo_range, ())
for _z in (4, 6, 9):
    TRIG[f"1日の平均から{_z}ATR離れる"] = (t_day_mean, (_z,))
for _k in (3, 6, 12, 24):
    for _z in (1.0, 1.5):
        TRIG[f"{_k}本で普段の{_z:g}倍動く"] = (t_burst, (_k, _z))
for _n, _q in ((2, 5), (3, 10), (7, 20), (14, 25), (14, 30)):
    TRIG[f"RSI{_n}が{_q}の外へ"] = (t_rsi, (_n, _q))
    TRIG[f"RSI{_n}が{_q}から戻る"] = (t_rsi_back, (_n, _q))
for _n, _z in ((20, 2), (20, 2.5), (48, 2), (48, 2.5)):
    TRIG[f"ボリンジャー{_n}本{_z:g}σの外へ"] = (t_boll, (_n, _z))
for _n in (6, 12, 24):
    TRIG[f"縮んだ後の{_n}本の抜け"] = (t_squeeze, (_n,))
for _a, _b in ((5, 20), (8, 34), (12, 48), (20, 60)):
    TRIG[f"EMA{_a}と{_b}のクロス"] = (t_ema, (_a, _b))
for _a, _b, _c in ((12, 26, 9), (6, 13, 5), (24, 52, 18)):
    TRIG[f"MACD({_a},{_b},{_c})の0越え"] = (t_macd, (_a, _b, _c))
for _n in (3, 4, 5, 6):
    TRIG[f"{_n}本続けて同じ向き"] = (t_run, (_n,))
for _z in (2.0, 3.0):
    TRIG[f"普段の{_z:g}倍の大きな足"] = (t_big, (_z,))
TRIG["長いひげ"] = (t_wick, (.6,))
TRIG["包み足"] = (t_engulf, ())
TRIG["はらみ足の抜け"] = (t_inside, ())
for _s in (0.25, 0.5, 1.0):
    TRIG[f"{_s:g}円ごとの節目を越える"] = (t_round, (_s,))
for _n in (20, 50):
    TRIG[f"流れの途中でEMA{_n}に触れて戻る"] = (t_pull, (_n,))
for _n in (48, 96):
    TRIG[f"{_n}本の値幅の端から戻る"] = (t_edge, (_n,))

DIMS = ("tf", "trig", "sign", "sess", "filt", "side", "exit")
MENU = {"tf": list(TFS), "trig": list(TRIG), "sign": list(SIGN), "sess": list(SESS), "filt": list(FILTERS), "side": list(SIDES), "exit": list(EXITS)}


def key(sp: dict) -> str:
    return "週スキャ:USDJPY|" + "|".join(sp[k] for k in DIMS)


def parse(k: str) -> dict:
    return dict(zip(DIMS, k.split("|")[1:]))


# ------------------------------------------------------------------ 絞り込み・合図
def filt_mask(B: Bars, f: str, sl: float) -> np.ndarray:
    """向きによらない絞り込み。流れは signal の中で向きと合わせる"""
    if f in ("荒い時", "静かな時"):
        r = B.memo("volr", lambda: B.A / B.s(B.A).rolling(2 * B.day).median().values)
        return r > 1.2 if f == "荒い時" else r < 0.8
    if f in ("一直線の時", "もみ合いの時"):
        def er():
            c = B.s(B.C); return ((c - c.shift(24)).abs() / c.diff().abs().rolling(24).sum().replace(0, np.nan)).fillna(0).values
        r = B.memo("er", er)
        return r > 0.4 if f == "一直線の時" else r < 0.15
    if f == "損切り幅がコストの20倍以上":
        return sl * B.A >= 20 * COST * PIP
    return np.ones(len(B.C), bool)


def signal(B: Bars, sp: dict) -> tuple[np.ndarray, np.ndarray]:
    """(合図 +1/-1/0, 適当に入る時に使ってよい足)。i の足の合図は i の足の終値までの値だけを使い、i+1 の足の始値で入る"""
    fn, a = TRIG[sp["trig"]]
    s = B.memo(("t", sp["trig"]), lambda: np.nan_to_num(np.asarray(fn(B, *a), float)).astype(np.int8)).astype(np.int64)
    if sp["sign"] == "逆らう":
        s = -s
    pool = B.sess(sp["sess"]) & filt_mask(B, sp["filt"], EXITS[sp["exit"]]["sl"])
    s = np.where(pool, s, 0)
    fl = {"流れに沿う": 1, "流れに逆らう": -1}.get(sp["filt"])
    if fl:
        want = fl * B.flow(); pool = pool & (want != 0); s = np.where(s == want, s, 0)
    else:
        want = None
    if sp["side"] != "両方":
        w = 1 if sp["side"] == "買いだけ" else -1
        s = np.where(s == w, s, 0)
        if want is not None:
            pool = pool & (want == w)
    return s, pool


# ------------------------------------------------------------------ 取引の再現
@njit(cache=True)
def _sim(O, H, L, C, A, rel, dead, idx, sd, sl, tp, trail, hold, delay, both):
    """合図の足 idx・向き sd → 1つずつ持つ取引。both=1 なら同じ入りで逆向きの成績も出す (コイン投げの平均用)"""
    n = len(O); m = 0; busy = -1
    ent = np.empty(len(idx), np.int64); ext = np.empty(len(idx), np.int64); G = np.empty((len(idx), 2)); src = np.empty(len(idx), np.int64)
    for q in range(len(idx)):
        i = idx[q] + delay
        if idx[q] <= busy or i + 1 >= n or dead[i + 1] != dead[idx[q]]:
            continue
        a = A[idx[q]]; e = O[i + 1]; last = min(i + hold, dead[i + 1], n - 1)
        for z in range(2 if both else 1):
            s = sd[q] if z == 0 else -sd[q]
            stop = e - s * sl * a; tgt = e + s * tp * a; best = e; j = i + 1; px = C[last]
            while True:
                hit = L[j] <= stop if s == 1 else H[j] >= stop
                if hit:
                    px = stop
                    if s * (O[j] - stop) < 0:
                        px = O[j]
                    if rel[j]:                        # 発表の足: 一番不利な値で決済したとみなす
                        px = L[j] if s == 1 else H[j]
                    break
                if tp > 0 and (H[j] >= tgt if s == 1 else L[j] <= tgt):
                    px = tgt; break
                if j >= last:
                    px = C[j]; break
                if trail > 0:
                    best = max(best, H[j]) if s == 1 else min(best, L[j])
                    ts = best - s * trail * a
                    stop = max(stop, ts) if s == 1 else min(stop, ts)
                j += 1
            G[m, z] = s * (px - e) / (sl * a)
            if z == 0:
                jx = j
        ent[m] = i + 1; ext[m] = jx; src[m] = idx[q]; m += 1; busy = jx
    return ent[:m], ext[:m], G[:m], src[:m]


def trades(B: Bars, s: np.ndarray, ex: dict, delay=0, both=True) -> pd.DataFrame:
    """gross = コストを引く前の R、cost_R = 往復コストの R、coin = 同じ入りの向きをコイン投げで決めた平均 (コスト前)"""
    idx = np.where(s != 0)[0]
    e, x, G, i = _sim(B.O, B.H, B.L, B.C, B.A, B.rel, B.dead, idx, s[idx].astype(np.int64), float(ex["sl"]), float(ex["tp"]), float(ex["trail"]),
                      max(int(ex["minutes"] // B.k), 1), delay, both)
    risk = ex["sl"] * B.A[i]
    t = pd.DataFrame({"entry": B.d.index[e], "exit": B.d.index[x] + pd.Timedelta(minutes=B.k), "side": s[i], "gross": G[:, 0],
                      "coin": (G[:, 0] + G[:, 1]) / 2 if both else np.nan, "cost_R": COST * PIP / risk, "risk_pips": risk / PIP, "price": B.O[e]})
    t["R"] = t.gross - t.cost_R
    t["closed"] = x < len(B.C) - 1                # 最後の足で切れた取引は、まだ決済していない
    return t


def match_random(B: Bars, s: np.ndarray, pool: np.ndarray, sp: dict, n: int, seed: int) -> np.ndarray:
    """同じ年・同じ時刻・同じ絞り込みの足から、同じ回数だけ適当に入る n 回。向きは、流れの絞り込みがあれば流れの向き、無ければ同じ割合で混ぜる。
    戻り値 (n, 2) = (作る期間の平均R, 確かめる期間の平均R)。コスト込み"""
    si, pi = np.where(s != 0)[0], np.where(pool)[0]
    g = B.year.astype(np.int64) * 10000 + B.slot
    o = np.argsort(g[pi], kind="stable"); pi = pi[o]; gp = g[pi]
    a, b = np.searchsorted(gp, g[si], "left"), np.searchsorted(gp, g[si], "right")
    ex, rng, out = EXITS[sp["exit"]], np.random.default_rng(seed), []
    fl = {"流れに沿う": 1, "流れに逆らう": -1}.get(sp["filt"])
    want = fl * B.flow() if fl else None
    for _ in range(n):
        r = pi[a + (rng.random(len(si)) * (b - a)).astype(np.int64)]
        r = np.unique(r)
        rs = np.zeros(len(s), np.int64)
        rs[r] = want[r] if fl else rng.permutation(s[si])[:len(r)]
        t = trades(B, rs, ex, both=False)
        y = t.entry.dt.year.values
        out.append((t.R.values[y <= 2015].mean(), t.R.values[y >= 2016].mean()))
    return np.asarray(out)


def sig_id(B: Bars, s: np.ndarray, sp: dict) -> str:
    return "w" + hashlib.md5(np.asarray(s, np.int8).tobytes() + f"{sp['tf']}|{sp['exit']}".encode()).hexdigest()[:11]
