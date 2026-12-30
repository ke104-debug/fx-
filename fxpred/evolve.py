"""作戦の進化 (2026-12-30 利用者『ちゃんと進化型になるようにしてよ』『進化が遅すぎる。50回とか相場の環境変わるだろ』)。
作戦を部品 (遺伝子) の組として 2,000体持ち、毎週、直近の週までを含む過去5年の成績で 50体のチームを選び直す (人の手なし・個体の50回待ちなし)。
  毎週 generation(): 足をつなぎ足し、2,000体を採点し直してチームを入れ替える (前進検証では週に約4体)
  毎晩 paper()     : チームに入っていた間の合図だけ、紙の取引を付ける (後知恵なし)。本番の A部・B部と比べる
個体の良し悪しではなく『選び直すやり方』を19年の前進検証で確かめてある (reports/evolution_study.md)。過去1年だけで選ぶと今の A・B に負ける。5年が良い。
通知・売買の決まりは変えない。本番に使うのは利用者の承認後。"""
import json
import os
import sys

import numpy as np
import pandas as pd

from . import jlog

ROOT = os.path.join(os.path.dirname(__file__), "..")
POP = os.path.join(ROOT, "journal", "evolution.json")
LOG = os.path.join(ROOT, "journal", "evolution_trades.csv")
HIST = os.path.join(ROOT, "journal", "evolution_log.csv")
GENES = {"fam": ("FT", "FT", "FT", "MC", "MC4", "D1"), "big": (1.5, 2., 3., 4., 5., 7., 10., 20.), "mid": (.25, .5, 1.), "w": (2, 3, 4), "maxd": (30, 60),
         "sl": (.75, 1., 1.5, 2.), "trail": (2., 3., 4., 6.), "be": (0., 1., 2.), "hold": (48, 96, 192),
         "hours": ("10-25", "15-25", "10-20"), "adx": ("all", "strong", "weak")}      # 時間は利用者が通知を見られる 10〜25時の中だけ
_B = dict(fam="FT", w=3, maxd=30, sl=1., trail=4., be=2., hold=96, hours="10-25", adx="all")
BENCH = {"A部": {**_B, "big": 3., "mid": .5}, "B部": {**_B, "big": 5., "mid": 1.}}      # 本番と同じ決まり。比べる相手
BARS = os.path.join(ROOT, "journal", "evolution_bars.csv")      # data-m1 より後の15分足。Yahoo は60日しかさかのぼれないので、ためておく
TEAM, POOL, YEARS, COST = 50, 2000, 5, .005


def key(g):
    ft = g["fam"] == "FT"
    return repr(tuple(g[k] for k in GENES if ft or k not in ("big", "mid", "w", "maxd")))


def rand(rng):
    return {k: v[int(rng.integers(len(v)))] for k, v in GENES.items()}


def pool(n=POOL):
    """いつも同じ2,000体 (前進検証と同じ作り方)"""
    r, out = np.random.default_rng(20261230), {}
    while len(out) < n:
        g = rand(r)
        out.setdefault(key(g), g)
    return {f"T{i:04d}": g for i, g in enumerate(out.values())}


def prepare(raw):
    from . import explore as ex
    d = ex.bars(tf=None, src=raw.copy())
    return d[d.atr > 0]


def signal(d, g, cache):
    from . import breakout_live, flowtiming as ft, macd_live
    k = (g["fam"],) + ((g["big"], g["mid"], g["w"], g["maxd"]) if g["fam"] == "FT" else ())
    if k not in cache:
        if g["fam"] == "FT":
            s = ft.trendline_signal(d, w=g["w"], maxd=g["maxd"], big=g["big"], mid=g["mid"])
        else:
            s = (breakout_live.signals(d) if g["fam"] == "D1" else macd_live.signals(d))[g["fam"]]
        cache[k] = np.asarray(s).astype(np.int64)
    return cache[k]


def trades(d, g, cache, since=None):
    """1つの個体の取引。since より後に確定した合図だけ。まだ終わっていない取引は返さない"""
    from . import explore as ex
    s = signal(d, g, cache).copy()
    s[:2500] = 0
    if since is not None:
        s[np.asarray(d.index + pd.Timedelta(minutes=15) <= pd.Timestamp(since))] = 0
    O, H, L, C, A = (d[k].values.astype(np.float64) for k in ("Open", "High", "Low", "Close", "atr"))
    h = d.jst_h.values
    al = {"10-25": (h >= 10) | (h < 1), "15-25": (h >= 15) | (h < 1), "10-20": (h >= 10) & (h < 20)}[g["hours"]]
    if g["adx"] != "all":
        al = al & ((d.adx.values >= 20) if g["adx"] == "strong" else (d.adx.values < 20))
    e, x, sd, R = ex.run(O, H, L, C, np.maximum(A, .05), s, np.asarray(al), g["sl"], 0., g["trail"], g["be"], g["hold"], COST, False)
    e, x = np.asarray(e), np.asarray(x)
    t = pd.DataFrame({"time_utc": d.index[e], "exit_utc": d.index[x], "side": np.asarray(sd), "R": np.asarray(R)})
    return t[x < len(d) - 1]


def daily(t, idx):
    return t.groupby(t.exit_utc.dt.floor("D")).R.sum().reindex(idx).fillna(0).values


def load():
    st = json.load(open(POP)) if os.path.exists(POP) else {}
    return {"gen": st.get("gen", 0), "team": st.get("team", [])}


def save(st):
    st.setdefault("started", (json.load(open(POP)).get("started") if os.path.exists(POP) else None) or min((p["born"] for p in st["team"]), default=None))
    tmp = POP + ".tmp"
    json.dump(st, open(tmp, "w"), ensure_ascii=False, indent=1)
    os.replace(tmp, POP)


def _note(rows):
    if rows:
        jlog.append(HIST, pd.DataFrame(rows, columns=["time_utc", "gen", "id", "event", "detail"]))


def splice(old, new):
    """23年の足 (data-m1) に、ためた足をつなぐ"""
    if not len(old):
        return new
    return pd.concat([old, new[new.index > old.index[-1]]])


def keep_bars(raw, after):
    """data-m1 の終わりより後の確定した15分足をためる (足すだけ)。戻り値: ためた全部"""
    old = pd.read_csv(BARS, index_col=0, parse_dates=True) if os.path.exists(BARS) else pd.DataFrame(columns=["Open", "High", "Low", "Close"])
    last = old.index[-1] if len(old) else after
    new = raw.loc[raw.index > last, ["Open", "High", "Low", "Close"]].round(3)
    if len(new):
        x = new.reset_index(names="time_utc")
        x["time_utc"] = x.time_utc.dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
        jlog.append(BARS, x)
    return pd.concat([old, new]) if len(old) else new


def choose(d, genes, end, team=TEAM, years=YEARS):
    """end より前に終わった取引だけで、1日の平均÷ばらつきの上位を選ぶ"""
    idx = pd.date_range(end - pd.DateOffset(years=years), end, freq="B").floor("D")
    d = d[d.index >= idx[0] - pd.Timedelta(days=90)]          # 流れの計算が落ち着くまでの分を前に足す
    cache, sc = {}, {}
    for i, g in genes.items():
        x = daily(trades(d, g, cache), idx)
        if x.std() > 0:
            sc[i] = x.mean() / x.std()
    return sorted(sc, key=lambda i: (-sc[i], i))[:team]


def generation(raw, now=None, genes=None, team=TEAM):
    now = pd.Timestamp(now or pd.Timestamp.now(tz="UTC"))
    genes, st, stamp = genes or pool(), load(), f"{now:%Y-%m-%d %H:%M}"
    pick = choose(prepare(raw), genes, now, team)
    st["gen"] += 1
    cur = {p["id"] for p in st["team"] if not p["left"]}
    for p in st["team"]:
        if not p["left"] and p["id"] not in pick:
            p["left"] = stamp
    old = f"{now - pd.Timedelta(days=10):%Y-%m-%d %H:%M}"       # 抜けた後も、持っていた取引 (最長48時間分の足) が終わるまで残す
    st["team"] = [p for p in st["team"] if not p["left"] or p["left"] >= old]
    st["team"] += [{"id": i, "gene": genes[i], "born": stamp, "left": ""} for i in pick if i not in cur]
    save(st)
    _note([[stamp, st["gen"], i, "加入", describe(genes[i])] for i in pick if i not in cur]
          + [[stamp, st["gen"], i, "交代", ""] for i in sorted(cur - set(pick))]
          or [[stamp, st["gen"], "", "変化なし", ""]])
    return len(set(pick) - cur)


def _paper_log():
    if not os.path.exists(LOG):
        return pd.DataFrame(columns=["time_utc", "exit_utc", "id", "side", "R"])
    return pd.read_csv(LOG)


def paper(raw, now=None):
    """チームに入っていた間の合図を、終わったものから足すだけ"""
    st = load()
    if not st["team"]:
        return 0
    d, cache, old, add = prepare(raw), {}, _paper_log(), []
    first = json.load(open(POP)).get("started") or min(p["born"] for p in st["team"])
    for i, g, born, left in [(k, g, first, "") for k, g in BENCH.items()] + [(p["id"], p["gene"], p["born"], p["left"]) for p in st["team"]]:
        o = old[old.id == i]
        since = max([pd.Timestamp(born, tz="UTC")] + ([pd.Timestamp(o.exit_utc.max(), tz="UTC")] if len(o) else []))
        t = trades(d, g, cache, since)
        if left:
            t = t[t.time_utc + pd.Timedelta(minutes=15) <= pd.Timestamp(left, tz="UTC")]
        t = t[~t.time_utc.dt.strftime("%Y-%m-%d %H:%M").isin(o.time_utc)]
        for r in t.itertuples():
            add.append([f"{r.time_utc:%Y-%m-%d %H:%M}", f"{r.exit_utc:%Y-%m-%d %H:%M}", i, int(r.side), round(float(r.R), 3)])
    if add:
        jlog.append(LOG, pd.DataFrame(sorted(add), columns=["time_utc", "exit_utc", "id", "side", "R"]))
    return len(add)


def describe(g):
    n = {"FT": f"流れ {g['big']:g}日+{g['mid']:g}日", "MC": "MACD×流れ", "MC4": "MACD×4時間足", "D1": "もみ合い放れ"}[g["fam"]]
    a = {"all": "", "strong": "・トレンドが強い時だけ", "weak": "・トレンドが弱い時だけ"}[g["adx"]]
    return f"{n}・{g['hours']}時{a}・損切り{g['sl']:g}ATR・追いかけ{g['trail']:g}ATR"


def table():
    st, log = load(), _paper_log()
    if not st["team"]:
        return ["作戦の進化: まだ始まっていない"]
    now = [p for p in st["team"] if not p["left"]]
    t, ab = log[~log.id.isin(BENCH)], log[log.id.isin(BENCH)]
    h = pd.read_csv(HIST, dtype=str) if os.path.exists(HIST) else pd.DataFrame(columns=["gen", "event"])
    n_in = int(((h.gen == str(st["gen"])) & (h.event == "加入")).sum())
    fam = pd.Series([describe(p["gene"]).split("・")[0] for p in now]).value_counts()
    return [f"第{st['gen']}世代・チーム {len(now)}体 (今回の入れ替え {n_in}体)。過去{YEARS}年と直近の週で、毎週 {POOL}体から選び直す",
            f"・チーム: 紙 {len(t)}回・1体あたり合計 {t.R.sum() / TEAM:+.2f}R",
            f"・本番の A部・B部 (同じ付け方): {len(ab)}回・1部あたり合計 {ab.R.sum() / 2:+.2f}R",
            "・多い型: " + " / ".join(f"{k} {v}体" for k, v in fam.head(4).items())]


def main(cmd):
    from . import live_tl
    raw = live_tl._bars15()
    if raw is None or len(raw) < 2600:
        raise SystemExit("15分足を取れない")
    more = keep_bars(raw, pd.Timestamp("2026-11-24", tz="UTC"))
    if cmd == "generation":
        from . import m1data
        m1 = m1data.load(range(pd.Timestamp.now().year - YEARS - 1, 2100))
        if m1.empty:
            raise SystemExit("過去の1分足が無い (data-m1)")
        print("入れ替え", generation(splice(m1data.resample(m1, "15min"), more)), "体")
    print("紙の取引", paper(raw), "件を追加")
    print("\n".join(table()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "paper")
