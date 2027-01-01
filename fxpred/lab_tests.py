"""週末の研究所の『試し』の道具 (2026-12-24)。課題の列 (fxpred/lab_agenda.py) から使う。研究だけで、合図・通知・売買の決まりは変えない。

試し1つ = 文字1行: 入り方|足|時間帯|流れの絞り込み|決済|場面+場面...
  例: 2σ逆張り|5分|運用|なし|損1.5・利1|レンジ+静か+24時間の端から戻る
  入り方の後ろに『(直前6本にMACDの0越え)』と付けると、直前6本以内に同じ向きの別の合図があった時だけ。場面に『1本遅れ』と書くと1本遅れて入る

見せかけの成績を防ぐ決まり (2026-12-24 の見直し3番を最初から入れてある)
- 主な指標・中銀の時刻の前後5分には入らない (発表の一覧が無いので毎日。scalp_core.RELEASES)
- 使う期間は 2023年まで。作る = 〜2015、確かめる = 2016〜2023。2024-01-01〜2026-11-19 は封印し、合格の線を越えた作戦だけが1回ずつ開ける
- 比べる相手は2つ: 同じ時刻に入って向きだけコイン投げ / 同じ年・同じ時刻・同じ場面・同じ向きの別の足に適当に入る。良い方の相手 (0より下なら0) を引いてから t値を出す
- 相手2に勝てなくても、相手1に勝てば『場面と向きの力』として見込みありに残す。合格にはしない
- 合格の線は、研究所がこれまでに試した全部の数で上がる (全部がまぐれでも、1つでも通る確率が1割になる線)"""
import hashlib
import json
import os
import re
from statistics import NormalDist

import numpy as np
import pandas as pd

from . import weekend_lab as wl, zoo

ROOT = os.path.join(os.path.dirname(__file__), "..")
J = lambda *p: os.path.join(ROOT, *p)
TRIALS, RESERVE = J("journal", "lab_agenda_trials.csv"), J("journal", "lab_reserve.csv")
SEAL0, SEAL1 = pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2026-11-20", tz="UTC")     # 封印した期間 [始まり, 終わり)。後ろは本番の記録が始まる日
MIN_N, N_RAND, P_RAND, ALPHA = 100, 200, 0.05, 0.10
Z = NormalDist().inv_cdf

TF = {"5分": "5min", "15分": "15min", "1時間": "1h"}
WIN = {"いつでも": "いつでも", "運用": "運用時間 (日本時間10時〜翌1時)", "東京の始まり": "東京の始まり (9-11時)", "ロンドンの始まり": "ロンドンの始まり (7-10時)",
       "NYの始まり": "NYの始まり (8-11時)", "ロンドンとNYの始まり": "ロンドン+NYの始まり", "欧州の昼": "欧州の昼 (10-13時 ロンドン)"}
FLT = {"なし": "なし", "流れ3日": "流れ3日+半日", "流れ20日": "流れ20日"}
TAKE = ("損1・利1", "損1.5・利1", "損2・利1", "損1・利1.5", "損1.5・利3")             # 利確を置く決済
TRAIL = tuple(e for e in wl.EXITS if e not in TAKE)                                  # 追いかける決済
DOUBT = ("始まりの30分", "雇用統計の15分")                                            # 8時30分ちょうどの約定に頼っていた形 (見直し3番)
GROUP = [("ブレイク", "ブレイク"), ("平均クロス", "平均クロス"), ("勢い", "勢い"), ("大きな足", "大きな足"), ("転換ライン", "転換ライン"), ("大台", "大台"), ("三角", "三角")]
# 場面: 名前 → (軸, 説明)
COND = {"上昇トレンド": "相場", "下降トレンド": "相場", "レンジ": "相場", "荒い": "荒さ", "静か": "荒さ", "東京": "時間", "ロンドン": "時間", "NY": "時間",
        "流れに付く": "流れ", "流れに逆らう": "流れ", "流れ無し": "流れ", "月曜": "曜日", "火曜": "曜日", "水曜": "曜日", "木曜": "曜日", "金曜": "曜日",
        "五十日": "暦", "五十日以外": "暦", "前日の値幅の中": "前日", "前日の値幅の外": "前日", "24時間の端から戻る": "位置", "24時間の端へ向かう": "位置",
        "24時間の真ん中": "位置", "今日まだ動いていない": "今日", "今日もう動いた": "今日", "1時間の勢いに付く": "勢い", "1時間の勢いに逆らう": "勢い",
        "買いだけ": "向き", "売りだけ": "向き", "損切り幅がコストの15倍以上": "コスト", "1本遅れ": "遅れ"}


# ------------------------------------------------------------------ 書き方
def parse(k: str) -> dict:
    p = [x.strip() for x in str(k).split("|")]
    if len(p) == 5:
        p.append("")
    if len(p) != 6:
        raise ValueError("形が違う (入り方|足|時間帯|流れ|決済|場面)")
    c = sorted({x.strip() for x in p[5].split("+") if x.strip()}, key=lambda x: list(COND).index(x) if x in COND else 99)
    m = re.match(r"^(.+)\(直前(\d+)本に(.+)\)$", p[0])
    s = {"sig": m.group(1) if m else p[0], "with": m.group(3) if m else None, "bars": int(m.group(2)) if m else 0,
         "tf": p[1], "win": p[2], "flt": p[3], "exit": p[4], "cond": c}
    for v, menu, nm in ((s["tf"], TF, "足"), (s["win"], WIN, "時間帯"), (s["flt"], FLT, "流れ"), (s["exit"], wl.EXITS, "決済")):
        if v not in menu:
            raise ValueError(f"{nm}『{v}』が一覧に無い")
    for x in c:
        if x not in COND:
            raise ValueError(f"場面『{x}』が一覧に無い")
    ax = [COND[x] for x in c]
    if len(ax) != len(set(ax)):
        raise ValueError("同じ種類の場面を2つ重ねている")
    if s["flt"] != "なし" and "流れ" in ax:
        raise ValueError("流れの絞り込みと、流れの場面が重なっている")
    if s["with"] and not 1 <= s["bars"] <= 48:
        raise ValueError("直前の本数は1〜48")
    return s


def key(s: dict) -> str:
    sig = s["sig"] + (f"(直前{s['bars']}本に{s['with']})" if s.get("with") else "")
    return "|".join([sig, s["tf"], s["win"], s["flt"], s["exit"], "+".join(s["cond"])])


def group(sig: str) -> str:
    return next((g for a, g in GROUP if a in sig), sig)


def near(s: dict) -> str:
    """ほとんど同じ試しを見分ける鍵: 期間だけ違う同じ仲間の入り方 (ブレイク20本と55本など)、同じ型の決済は同じとみる"""
    return "|".join([group(s["sig"]), group(s["with"] or ""), s["tf"], s["win"], s["flt"], "利確" if s["exit"] in TAKE else "追いかけ", "+".join(s["cond"])])


def old_near() -> set:
    """これまでの総当たり (journal/weekend_trials.csv) で試した形"""
    out = set()
    if not os.path.exists(wl.TRIALS):
        return out
    tf, win, flt = ({v: k for k, v in x.items()} for x in (TF, WIN, FLT))
    for k in pd.read_csv(wl.TRIALS, usecols=["key"]).key.astype(str).unique():
        p = k.split("|")
        if len(p) == 5 and p[1] in tf and p[2] in win and p[3] in flt:
            out.add("|".join([group(p[0]), "", tf[p[1]], win[p[2]], flt[p[3]], "利確" if p[4] in TAKE else "追いかけ", ""]))
    return out


# ------------------------------------------------------------------ 足・場面
class Ctx:
    """1分足1つ分の足・合図・場面を、使う時に作って覚えておく"""
    def __init__(self, m1: pd.DataFrame):
        self.m1, self.miss, self._b, self._a = m1, zoo.missing_days(), {}, {}

    def bars(self, tf):
        if tf not in self._b:
            d, f = wl._bars(self.m1, TF[tf])
            self._b[tf] = (d, {k: np.sign(np.nan_to_num(np.asarray(v, float))).astype(np.int8) for k, v in f.items()})
        return self._b[tf]

    def attrs(self, tf) -> dict:
        if tf not in self._a:
            self._a[tf] = _attrs(self.bars(tf)[0], tf)
        return self._a[tf]


def need_t() -> tuple[int, float]:
    """(何回目の開封か, 必要な t)。どの研究が開けても同じ帳簿で数え、開けるほど厳しくする"""
    n = (len(pd.read_csv(RESERVE)) if os.path.exists(RESERVE) else 0) + 1
    return n, round(Z(1 - ALPHA / (n * (n + 1))), 2)


def open_once(key: str, who: str, x, now=None) -> dict:
    """封印した期間の成績 x (1回ごと・費用込み) を1度だけ開けて帳簿に残す。同じ key は二度と計算せず、前の結果を返す (2027-01-01 から全部の研究で使う)"""
    from . import jlog
    if os.path.exists(RESERVE):
        old = pd.read_csv(RESERVE)
        if (old.key == key).any():
            return old[old.key == key].iloc[-1].to_dict()
    n, need = need_t(); x = np.asarray(x, float); x = x[np.isfinite(x)]
    t = float(x.mean() / x.std() * len(x) ** .5) if len(x) >= 30 and x.std() > 0 else 0.
    row = {"time_utc": f"{now or pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}", "qid": who, "key": key, "opened": n, "need_t": need, "n": len(x), "R": round(float(x.mean()), 4) if len(x) else 0., "base": 0., "t_ex": round(t, 2),
           "verdict": "回数不足" if len(x) < 30 else "封印でも通過" if t >= need else "封印で落ちた" if x.mean() <= 0 else "封印でははっきりしない"}
    jlog.append(RESERVE, row)
    return row


def open_part(m1: pd.DataFrame) -> pd.DataFrame:
    """封印していない期間だけ"""
    return m1[m1.index < SEAL0]


def _attrs(d: pd.DataFrame, tf: str) -> dict:
    """合図の足が閉じた時 (= 次の足の始まり = 入る時) に分かっていることだけ"""
    from .lab_topics import regimes
    from .scalp_core import RELEASES
    bar = pd.Timedelta(TF[tf])
    t1 = d.index + bar
    j = t1 + pd.Timedelta(hours=9)
    c, hi, lo = d.Close, d.High, d.Low
    rg = regimes(d)
    a = {"regime": np.asarray(rg.regime.fillna("").astype(str), dtype="U6"), "vol": np.asarray(rg.vol.fillna("").astype(str), dtype="U2"), "h": np.asarray(j.hour), "wd": np.asarray(j.weekday), "year": np.asarray(d.index.year)}
    rel = np.zeros(len(d), bool)
    for tz, h, m in RELEASES:
        x = t1.tz_convert(tz)
        rel |= np.abs(np.asarray(x.hour * 60 + x.minute) - (h * 60 + m)) <= 5
    a["rel"] = rel
    a["slot"] = np.asarray(t1.hour * 2 + t1.minute // 30)
    # 日 = 日本時間7時区切り
    day = pd.Index((d.index + pd.Timedelta(hours=2)).normalize())
    g = d.groupby(day)
    full = pd.DataFrame({"hi": g.High.max(), "lo": g.Low.min()})
    ph, pl = full.hi.shift(1).reindex(day).values, full.lo.shift(1).reindex(day).values
    a["in_prev"] = (c.values <= ph) & (c.values >= pl)
    rng = (full.hi - full.lo).rolling(20, min_periods=10).mean().shift(1).reindex(day).values
    a["moved"] = ((g.High.cummax() - g.Low.cummin()).values) / rng
    n = {"5分": 288, "15分": 96, "1時間": 24}[tf]
    h24, l24 = hi.rolling(n).max(), lo.rolling(n).min()
    a["pos"] = ((c - l24) / (h24 - l24)).values
    a["mom"] = np.sign(c - c.shift(n // 24)).values
    js = pd.DatetimeIndex(j.tz_localize(None).normalize())
    gd = wl.gotobi_days(js[js.weekday < 5].unique())
    a["gotobi"] = np.asarray(js.isin(gd))
    a["flow"] = d.flow.values
    a["wide"] = d.atr.values * 100 >= 15 * 0.3
    return a


def side_mask(a: dict, name: str, s: int) -> np.ndarray:
    """場面 name に当てはまるか (s = 入る向き)"""
    n = len(a["h"])
    if name in ("上昇トレンド", "下降トレンド", "レンジ"):
        return a["regime"] == name
    if name in ("荒い", "静か"):
        return a["vol"] == name
    h = a["h"]
    return {"東京": lambda: (h >= 9) & (h < 15), "ロンドン": lambda: (h >= 15) & (h < 21), "NY": lambda: (h >= 21) | (h < 2),
            "流れに付く": lambda: a["flow"] == s, "流れに逆らう": lambda: a["flow"] == -s, "流れ無し": lambda: a["flow"] == 0,
            "五十日": lambda: a["gotobi"], "五十日以外": lambda: ~a["gotobi"],
            "前日の値幅の中": lambda: a["in_prev"], "前日の値幅の外": lambda: ~a["in_prev"],
            "24時間の端から戻る": lambda: a["pos"] <= 0.2 if s > 0 else a["pos"] >= 0.8, "24時間の端へ向かう": lambda: a["pos"] >= 0.8 if s > 0 else a["pos"] <= 0.2,
            "24時間の真ん中": lambda: (a["pos"] > 0.2) & (a["pos"] < 0.8),
            "今日まだ動いていない": lambda: a["moved"] < 0.5, "今日もう動いた": lambda: a["moved"] >= 1.0,
            "1時間の勢いに付く": lambda: a["mom"] == s, "1時間の勢いに逆らう": lambda: a["mom"] == -s,
            "買いだけ": lambda: np.full(n, s > 0), "売りだけ": lambda: np.full(n, s < 0), "損切り幅がコストの15倍以上": lambda: a["wide"],
            "1本遅れ": lambda: np.ones(n, bool),
            **{w: (lambda i=i: a["wd"] == i) for i, w in enumerate(("月曜", "火曜", "水曜", "木曜", "金曜"))}}[name]()


def signal(ctx: Ctx, s: dict):
    """(足の表, 合図, 買いで入ってよい足, 売りで入ってよい足)"""
    d, f = ctx.bars(s["tf"])
    a = ctx.attrs(s["tf"])
    if s["sig"] not in f or (s["with"] and s["with"] not in f):
        raise ValueError(f"入り方『{s['sig'] if s['sig'] not in f else s['with']}』が一覧に無い")
    x = f[s["sig"]].astype(int)
    if s["with"]:
        b = pd.Series(f[s["with"]])
        x = np.where((x > 0) & ((b.shift(1) > 0).rolling(s["bars"]).max().fillna(0).values > 0), 1,
                     np.where((x < 0) & ((b.shift(1) < 0).rolling(s["bars"]).max().fillna(0).values > 0), -1, 0))
    base = wl._win_mask(d, WIN[s["win"]]) & ~a["rel"] & ~np.isin(d.jst_h.values, (5, 6, 7))
    ok = {}
    for sd in (1, -1):
        m = base.copy()
        if s["flt"] == "流れ3日":
            m &= a["flow"] == sd
        elif s["flt"] == "流れ20日":
            m &= d.up.values if sd > 0 else ~d.up.values
        for cn in s["cond"]:
            m &= side_mask(a, cn, sd)
        ok[sd] = m
    if "1本遅れ" in s["cond"]:          # 1本遅れて入る。遅れた先も指標の時刻なら入らない
        x = np.r_[0, np.where((x > 0) & ok[1], 1, np.where((x < 0) & ok[-1], -1, 0))[:-1]]
        x = np.where(a["rel"], 0, x)
    else:
        x = np.where((x > 0) & ok[1], 1, np.where((x < 0) & ok[-1], -1, 0))
    return d, x, ok[1], ok[-1]


def _t(x) -> float:
    x = np.asarray(x, float)
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 and x.std() > 0 else 0.0


def _matched(a, x, up, dn, seed):
    """同じ年・同じ30分・同じ場面・同じ向きの別の足に、同じ回数だけ適当に入る"""
    rng = np.random.default_rng(seed)
    g = a["year"].astype(np.int64) * 100 + a["slot"]
    parts = []
    for sd, pool in ((1, up), (-1, dn)):
        si, pi = np.where(x == sd)[0], np.where(pool)[0]
        if len(si) and len(pi):
            o = np.argsort(g[pi], kind="stable"); pi = pi[o]; gp = g[pi]
            parts.append((sd, pi, np.searchsorted(gp, g[si], "left"), np.searchsorted(gp, g[si], "right")))

    def draw():
        r = np.zeros(len(x), int)
        for sd, pi, lo, hi in parts:
            k = hi > lo
            r[pi[lo[k] + (rng.random(k.sum()) * (hi - lo)[k]).astype(np.int64)]] = sd
        return r
    return draw


def _coin(x, seed):
    rng, nz = np.random.default_rng(seed), np.where(x != 0)[0]

    def draw():
        r = np.zeros(len(x), int); r[nz] = rng.choice((-1, 1), len(nz))
        return r
    return draw


def evaluate(ctx: Ctx, k: str, line: float, seen: dict | None = None) -> dict:
    """封印していない期間で1つ確かめる。戻り値 verdict: 合格 / 見込みあり / 不合格 / 回数不足 / 同じ取引"""
    s = parse(k)
    d, x, up, dn = signal(ctx, s)
    ex = wl.EXITS[s["exit"]]
    sid = hashlib.md5(x.astype(np.int8).tobytes() + f"{s['tf']}|{s['exit']}".encode()).hexdigest()[:12]
    if seen is not None and sid in seen:
        return {"sig_id": sid, "verdict": "同じ取引", "note": seen[sid]}
    tr = lambda sg, **kw: zoo.trades(d, sg, ex, miss=ctx.miss, **kw)
    t = tr(x)
    y = t.entry.dt.year.values
    b, c = t.R.values[y <= 2015], t.R.values[y >= 2016]
    if len(b) < MIN_N or len(c) < MIN_N:
        return {"sig_id": sid, "verdict": "回数不足", "n": len(t), "note": f"作る {len(b)}回・確かめ {len(c)}回"}
    yr = t.groupby(y).R.mean()
    st = {"sig_id": sid, "n": len(t), "n_check": len(c), "R": t.R.mean(), "build": b.mean(), "check": c.mean(), "sd": c.std(ddof=1), "win_build": (b > .05).mean(),
          "win_check": (c > .05).mean(), "t": _t(c), "pos_years": round(float((yr > 0).mean()), 2), "line": line}
    st["base"], st["t_ex"], st["verdict"] = 0.0, st["t"], "不合格"
    if st["build"] > 0 and st["t"] >= 2:            # 見込みのあるものだけ、比べる相手を作る
        seed = int(sid[:8], 16)

        def many(draw, n):
            out = []
            for _ in range(n):
                q = tr(draw()); out.append(q.R.values[q.entry.dt.year.values >= 2016].mean())
            return np.asarray(out)
        coin, rnd = many(_coin(x, seed), 60), many(_matched(ctx.attrs(s["tf"]), x, up, dn, seed + 1), N_RAND)
        base = max(0.0, float(np.nanmean(coin)), float(np.nanmean(rnd)))
        st.update(coin=coin.mean(), rnd=np.nanmean(rnd), base=base, t_ex=st["t"] * (st["check"] - base) / st["check"],
                  p_rand=(1 + int((rnd >= st["check"]).sum())) / (len(rnd) + 1))
        c2 = tr(x, flat_cost=0.6); dl = tr(np.r_[0, x[:-1]])
        st["cost2"], st["delay"] = (q.R.values[q.entry.dt.year.values >= 2016].mean() for q in (c2, dl))
        hard = st["cost2"] > 0 and st["delay"] > 0
        if hard and st["t_ex"] >= 2.5 and st["p_rand"] <= P_RAND:
            st["verdict"] = "合格" if st["t_ex"] >= line and st["pos_years"] >= 0.5 and st["check"] - base >= 0.03 else "見込みあり"
        elif hard and st["t"] * (st["check"] - max(0.0, coin.mean())) / st["check"] >= 2.5:     # 同じ場面・同じ向きなら適当に入っても勝てる
            st["verdict"], st["note"] = "見込みあり", "入り方ではなく、場面と向きの力 (相場全体の流れに乗っただけのことも)"
    return {k_: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k_, v in st.items()}


# ------------------------------------------------------------------ 合格の線 (試した全部の数で上がる)
def n_past() -> dict:
    """この仕組みの前に研究所が試した数 (同じ価格の歴史を見た回数)"""
    from . import lab_topics as lt
    rd = lambda p, **kw: pd.read_csv(p, low_memory=False, **kw) if os.path.exists(p) else pd.DataFrame()
    w, at, tp = rd(wl.TRIALS), rd(lt.TASKS), rd(lt.CSV)
    sc = sum(int(rd(J("journal", f)).get("R", pd.Series(dtype=float)).notna().sum()) for f in ("scalp_trials.csv", "scalp_weekly_trials.csv"))
    return {"総当たり": len(wl._uniq(w)) if len(w) else 0, "AIの課題": int(at.check.notna().sum()) if len(at) else 0,
            "お題の表": int(tp[tp.topic.isin((1, 7, 11, 13, 15, 17, 18, 19))].drop_duplicates(["topic", "item", "exit", "regime", "vol", "flow_dir"]).shape[0]) if len(tp) else 0,
            "スキャルピング": sc}


def trials() -> pd.DataFrame:
    return pd.read_csv(TRIALS) if os.path.exists(TRIALS) else pd.DataFrame(columns=["time_utc", "week", "qid", "key", "sig_id", "verdict", "t_ex", "check", "build"])


def line_for(n: int) -> float:
    return round(max(3.0, Z(1 - ALPHA / max(n, 1))), 2)


# ------------------------------------------------------------------ 封印した期間を開ける (合格の線を越えたものだけ・1つ1回)
def open_reserve(full: Ctx, k: str, qid: str, now) -> dict:
    """封印した期間の成績。開けるたびに求める力を上げる (全部合わせて、まぐれで通る確率が1割以内)。結果は AI にも、次の課題を作る仕組みにも渡さない"""
    from . import jlog
    old = pd.read_csv(RESERVE) if os.path.exists(RESERVE) else pd.DataFrame(columns=["key"])
    if k in set(old.key):
        return old[old.key == k].iloc[-1].to_dict()
    n_open = len(old) + 1
    need = round(Z(1 - ALPHA / (n_open * (n_open + 1))), 2)
    s = parse(k)
    d, x, up, dn = signal(full, s)
    x = np.where(d.index >= SEAL0, x, 0); up, dn = up & (d.index >= SEAL0), dn & (d.index >= SEAL0)
    tr = lambda sg: zoo.trades(d, sg, wl.EXITS[s["exit"]], miss=full.miss).R.values
    r = tr(x)
    row = {"time_utc": f"{now:%Y-%m-%d %H:%M}", "qid": qid, "key": k, "opened": n_open, "need_t": need, "n": len(r)}
    if len(r) < 30:
        row["verdict"] = "回数不足"
    else:
        cn, mt = _coin(x, 5), _matched(full.attrs(s["tf"]), x, up, dn, 6)
        base = max(0.0, float(np.mean([tr(cn()).mean() for _ in range(60)])), float(np.mean([tr(mt()).mean() for _ in range(60)])))
        t = _t(r) * (r.mean() - base) / r.mean() if r.mean() else 0.0
        row.update(R=round(float(r.mean()), 4), base=round(base, 4), t_ex=round(float(t), 2),
                   verdict="封印でも通過" if t >= need else ("封印で落ちた" if r.mean() <= base else "封印でははっきりしない"))
    jlog.append(RESERVE, row)
    return row


def words(k: str) -> str:
    s = parse(k)
    return key(s).split("|")[0] + f" {s['tf']}足・{s['win']}" + ("" if s["flt"] == "なし" else f"・{s['flt']}") + f"・{s['exit']}" + ("・" + "と".join(s["cond"]) if s["cond"] else "")


def menu(ctx: Ctx, doubt=False) -> list[str]:
    return [f for f in ctx.bars("5分")[1] if doubt or not f.startswith(DOUBT)]


if __name__ == "__main__":
    print(json.dumps(n_past(), ensure_ascii=False))
