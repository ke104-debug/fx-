"""短い取引の研究所 (2026-12-30 利用者『運を切り離して、割と短いスパンで取引して利益を出せるように。取引が行えない期間は研究を徹底的にして、報告』)。
市場が閉まっている間に、15分〜4時間で終わる取引を毎回新しく作り、23年で確かめ、Discord に報告する。AI は使わない。通知・売買の決まりは変えない。
合格の線 (結果を見る前に固定。ゆるめない):
  0. 2024年からの足は研究に見せない (2027-01-01)。合格したものだけが、とっておいた期間を1回だけ開ける (lab_tests.open_once)
  1. 〜2011 / 2012〜2019 / 2020〜2023 の3つすべてプラス   2. 上位5%の勝ちを除いてもプラス (大当たり頼みを落とす)   3. 勝った年が7割以上
  4. t が『これまでに試した数だけ偶然を引いた時の一番良い値』より上 (試すほど厳しくなる)   5. 五十日を除いた日だけでも t 2 以上 (今の F部の焼き直しを落とす)
  6. 200回以上
通ったものは紙の上で、その後の足だけで記録する (paper)。日本時間 8:00〜24:00 だけ (早朝は売値だけの足で幻が出る)。費用 往復 8時台 1.2pips・ほか 0.7pips"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

from . import jlog

ROOT = os.path.join(os.path.dirname(__file__), "..")
STATE, LOG, PAPER = (os.path.join(ROOT, "journal", x) for x in ("shortlab.json", "shortlab_log.csv", "shortlab_paper.csv"))
STEP = 15
SLOTS = np.arange(8 * 60, 24 * 60, STEP)
DAYS = ("毎日", "五十日", "五十日でない", "月末3日", "月初3日", "四半期末5日", "3連休の前", "月", "火", "水", "木", "金")
CONDS = ("なし", "なし", "前日が荒い", "前日が静か", "前日に上げた", "前日に下げた", "20日の流れが上", "20日の流れが下")
# 紙の上だけで先に見る手がかり (8,140通りから見つけたので、合格ではない)
SEEDS = [dict(a=600, hold=240, day="月末3日", cond="なし", how="売り", back=0, th=0), dict(a=1080, hold=240, day="月末3日", cond="なし", how="買い", back=0, th=0)]


def name(g):
    how = g["how"] if g["how"] in ("買い", "売り") else f"直前{g['back']}分が{g['th']:g}σ以上の動きに{g['how']}"
    return f"{g['a'] // 60}:{g['a'] % 60:02d}から{g['hold']}分・{g['day']}{'' if g['cond'] == 'なし' else '・' + g['cond']}・{how}"


def rand(rng):
    pick = lambda v: v[int(rng.integers(len(v)))]
    h = pick(("買い", "売り", "乗る", "逆らう"))
    g = dict(a=int(pick(SLOTS[:-1])), hold=int(pick((15, 30, 45, 60, 90, 120, 180, 240))), day=pick(DAYS), cond=pick(CONDS), how=h, back=0, th=0)
    if h in ("乗る", "逆らう"):
        g.update(back=int(pick((15, 30, 60, 120, 240))), th=float(pick((.5, 1., 1.5, 2.))))
    return g if g["a"] + g["hold"] < 1440 and g["a"] - g["back"] >= 480 else rand(rng)


class Table:
    """行 = 平日、列 = 日本時間 8:00〜23:45 の15分ごとの始値"""

    def __init__(self, raw):
        from . import gotobi_live as gl
        t = raw.index.tz_convert("Asia/Tokyo")
        m = t.hour * 60 + t.minute
        k = np.asarray((m >= 480) & (t.dayofweek < 5))
        x = pd.DataFrame({"d": t[k].tz_localize(None).normalize(), "m": m[k], "o": raw.Open.values[k]})
        self.P = x.pivot_table(index="d", columns="m", values="o", aggfunc="first").reindex(columns=SLOTS)
        D = self.D = self.P.index
        hol = _holidays(D)
        biz = np.array([gl._biz(d, hol) for d in D])
        nxt = lambda d: next(n for n in range(1, 15) if gl._biz(d + pd.Timedelta(days=n), hol))
        ym = pd.Series(np.arange(len(D))[biz], index=D[biz])
        g = ym.groupby([D[biz].year, D[biz].month])
        left = pd.Series([sum(gl._biz(t, hol) for t in pd.date_range(d, d + pd.offsets.MonthEnd(0))) for d in D], index=D).values
        done = np.zeros(len(D), int); done[biz] = g.cumcount().values + 1
        got = np.array([gl.is_gotobi(d, hol) for d in D])
        q = D.month % 3 == 0
        self.day = {"毎日": biz, "五十日": got, "五十日でない": biz & ~got, "月末3日": biz & (left <= 3), "月初3日": biz & (done <= 3) & (done > 0), "四半期末5日": biz & q & (left <= 5),
                    "3連休の前": biz & np.array([nxt(d) >= 4 for d in D]), **{w: biz & np.asarray(D.dayofweek == i) for i, w in enumerate("月火水木金")}}
        c = self.P.ffill(axis=1).iloc[:, -1]
        r = c.diff().shift(1)                               # どれも前の日までにわかること
        v = c.diff().abs().rolling(5).mean().shift(1); md = v.rolling(250, min_periods=60).median()
        f20 = c.shift(1) - c.shift(21)
        self.cond = {"なし": np.ones(len(D), bool), "前日が荒い": (v > md).values, "前日が静か": (v < md).values, "前日に上げた": (r > 0).values, "前日に下げた": (r < 0).values,
                     "20日の流れが上": (f20 > 0).values, "20日の流れが下": (f20 < 0).values}
        self.got, self._q = got, {}

    def pips(self, g):
        a, b = self.P[g["a"]].values, self.P[g["a"] + g["hold"]].values
        k = self.day[g["day"]] & self.cond[g["cond"]]
        if g["how"] in ("買い", "売り"):
            s = np.where(k, 1. if g["how"] == "買い" else -1., np.nan)
        else:
            i = (g["a"], g["back"])
            if i not in self._q:
                pre = pd.Series(a - self.P[g["a"] - g["back"]].values)
                self._q[i] = (pre / pre.rolling(60, min_periods=30).std().shift(1)).values
            z = self._q[i]
            s = np.where(k & (np.abs(z) >= g["th"]), np.sign(z) * (1 if g["how"] == "乗る" else -1), np.nan)
        return s, s * (b - a) * 100 - (1.2 if g["a"] < 540 else .7)


def _holidays(D):
    """config の祝日は 2026年からなので、過去は jpholiday で足す"""
    from . import gotobi_live as gl
    h = set(gl._holidays())
    try:
        import jpholiday
        for y in range(D[0].year, D[-1].year + 2):
            h |= {d for d, _ in jpholiday.year_holidays(y)}
    except ImportError:
        if D[0].year < 2026:
            raise
    return h


def tval(x):
    return float(x.mean() / x.std() * len(x) ** .5) if len(x) > 5 and x.std() > 0 else 0.


def line(tested):
    """試した数だけ偶然を引いた時の、一番良い t のおおよそ"""
    return math.sqrt(2 * math.log(max(tested, 100)))


def judge(x, D, got, need):
    """(通ったか, 落ちた理由, 数字)"""
    ok = np.isfinite(x); v, d = x[ok], D[ok]
    if len(v) < 200:
        return False, "回数", {}
    y = d.year; per = [v[y < 2012], v[(y >= 2012) & (y < 2020)], v[y >= 2020]]
    yr = pd.Series(v).groupby(np.asarray(y)).sum()
    s = dict(n=len(v), mean=round(float(v.mean()), 2), t=round(tval(v), 2), win=round(float((v > 0).mean()), 3), trim=round(float(np.sort(v)[:int(len(v) * .95)].mean()), 2),
             years=round(float((yr > 0).mean()), 2), t_other=round(tval(v[~got[ok]]), 2), per=[round(float(p.mean()), 2) if len(p) else 0. for p in per])
    why = [w for w, b in (("期間", min(s["per"]) <= 0), ("大当たり頼み", s["trim"] <= 0), ("年", s["years"] < .7), ("偶然の幅", s["t"] < need), ("五十日の焼き直し", s["t_other"] < 2)) if b]
    return not why, "・".join(why), s


def load():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {"run": 0, "tested": 8140, "paper": [{"id": f"S{i:03d}", "gene": g, "kind": "手がかり", "born": ""} for i, g in enumerate(SEEDS, 1)]}


def research(raw, n=20000, now=None):
    from . import lab_tests
    full, raw = raw, lab_tests.open_part(raw)      # 2027-01-01: 2024年からは封印。合格したものだけが1回ずつ開ける
    now = pd.Timestamp(now or pd.Timestamp.now(tz="UTC")); st = load(); st["run"] += 1; stamp = f"{now:%Y-%m-%d %H:%M}"
    T, rng, seen, res = Table(raw), np.random.default_rng(77000 + st["run"]), set(), []
    while len(seen) < n:
        g = rand(rng); k = name(g)
        if k in seen:
            continue
        seen.add(k); res.append((g, T.pips(g)[1]))
    st["tested"] += n; need = line(st["tested"]); why, near, new = {}, [], []
    for g, x in res:
        ok, w, s = judge(x, T.D, T.got, need)
        for u in (w or "合格").split("・"):
            why[u] = why.get(u, 0) + 1
        if s and w == "偶然の幅":
            near.append((s["t"], g, s))
        if ok and len([p for p in st["paper"] if p["kind"] == "合格"]) + len(new) < 12:
            new.append((g, s))
    if new:
        F = Table(full); sealed = np.asarray((F.D >= lab_tests.SEAL0.tz_localize(None)) & (F.D < lab_tests.SEAL1.tz_localize(None)))
        for g, s in new:
            s["封印"] = lab_tests.open_once("短い取引|" + name(g), "shortlab", F.pips(g)[1][sealed], now)["verdict"]
        new = [(g, s) for g, s in new if s["封印"] != "封印で落ちた"]
    for g, s in sorted(new, key=lambda v: -v[1]["t"]):
        st["paper"].append({"id": f"S{len(st['paper']) + 1:03d}", "gene": g, "kind": "合格", "born": stamp, "stat": s})
    near = [(name(g), s) for _, g, s in sorted(near, key=lambda v: -v[0])[:3]]
    for p in st["paper"]:
        p["born"] = p["born"] or stamp
    st["last"] = dict(time=stamp, n=n, need=round(need, 2), why=why, new=[[name(g), s] for g, s in new], near=near)
    json.dump(st, open(STATE, "w"), ensure_ascii=False, indent=1)
    jlog.append(LOG, pd.DataFrame([[stamp, st["run"], n, st["tested"], round(need, 2), len(new), near[0][0] if near else "", near[0][1]["t"] if near else ""]],
                                  columns=["time_utc", "run", "n", "tested", "t_line", "passed", "best_near", "best_near_t"]))
    return st


def paper(raw):
    """紙に載せた後の日だけを足す"""
    st = load()
    if not any(p["born"] for p in st["paper"]):
        return 0
    old = pd.read_csv(PAPER, dtype={"day": str}) if os.path.exists(PAPER) else pd.DataFrame(columns=["day", "id", "side", "pips"])
    have, T, add = set(zip(old.day, old.id)), Table(raw), []
    from .cutoff import ended
    off = ended()
    for p in st["paper"]:
        if p["id"] in off:
            continue
        g = p["gene"]; s, x = T.pips(g)
        for i in np.flatnonzero(np.isfinite(x)):
            at = (T.D[i] + pd.Timedelta(minutes=g["a"])).tz_localize("Asia/Tokyo")
            d = f"{T.D[i]:%Y-%m-%d}"
            if at > pd.Timestamp(p["born"], tz="UTC") and (d, p["id"]) not in have:
                add.append([d, p["id"], int(s[i]), round(float(x[i]), 1)])
    if add:
        jlog.append(PAPER, pd.DataFrame(sorted(add), columns=["day", "id", "side", "pips"]))
    return len(add)


def report():
    st = load(); u = st.get("last")
    if not u:
        return ["まだ研究していません"]
    f = lambda s: f"1回 {s['mean']:+.1f}pips・勝率{s['win']:.0%}・t {s['t']}・{s['n']}回・勝った年 {s['years']:.0%}・上位5%を除いて {s['trim']:+.2f}pips"
    out = [f"今回 {u['n']:,}通り (これまで {st['tested']:,}通り)。合格 **{len(u['new'])}個**。t の合格線 {u['need']} (試すほど上がる)"]
    out += [f"✅ {k}\n  {f(s)}" for k, s in u["new"]]
    drop = sorted(((k, v) for k, v in u["why"].items() if k not in ("合格", "回数")), key=lambda v: -v[1])
    out += ["・落ちた理由 (重なりあり): " + " / ".join(f"{k} {v:,}" for k, v in drop)]
    if u["near"]:
        out += ["・ほかの条件は全部通り、偶然の幅だけ越えられなかったもの:"] + [f"  {k}\n  {f(s)}" for k, s in u["near"]]
    q = pd.read_csv(PAPER) if os.path.exists(PAPER) else pd.DataFrame(columns=["id", "pips"])
    out += ["**紙の上の成績** (載せた後の日だけ)"]
    for p in st["paper"]:
        r = q[q.id == p["id"]].pips
        out.append(f"・{p['id']} [{p['kind']}] {name(p['gene'])}: {len(r)}回" + (f" {r.sum():+.1f}pips 勝{int((r > 0).sum())}" if len(r) else ""))
    return out


def main(cmd):
    from . import evolve, notify
    bars = pd.read_csv(evolve.BARS, index_col=0, parse_dates=True)
    if cmd == "research":
        from . import m1data
        m1 = m1data.load()
        if m1.empty:
            raise SystemExit("23年の1分足が無い (data-m1)")
        research(evolve.splice(m1data.resample(m1, "15min")[["Open", "High", "Low", "Close"]], bars))
    print("紙", paper(bars), "件")
    r = report(); print("\n".join(r))
    if cmd == "research":
        notify.send("🔬 休場中の研究の報告: 短い取引", "\n".join(r)[:3900], 10181046)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "paper")
