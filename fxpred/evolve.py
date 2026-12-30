"""作戦の進化 (2026-12-30 利用者『ちゃんと進化型になるようにしてよ』)。
それまでは 研究 → 記録 → 人か Claude が直すまで何も変わらない、で止まっていた。ここは 生む → 選ぶ → 本番の相場で試す → 残す/落とす を人の手なしで回す。
  毎週 generation(): 作戦を部品 (遺伝子) の組として持ち、生き残りを変異・掛け合わせ + 新顔。23年の足で選び、紙の個体を入れ替える
  毎晩 paper()     : 生まれた後の15分足だけで紙の取引を付ける (後知恵なし)。本番の A部・B部も同じ方法で付けて比べる
  判定 judge()     : 紙の成績が悪いものは自動で引退。基準を越えたものは『昇格候補』として知らせる。通知・売買の決まりは変えない (昇格は利用者の承認)
やらないこと: 直近の成績で1位を選び直す方式。23年の前進検証で今の固定に負けた (reports/evolution_study.md)。
選抜には 2023年までの足だけを使う (2024年からは週末の研究所の封印)。本当の試験は紙の成績。"""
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
SIZE, KIDS, COST, SPLIT, SEAL = 8, 240, .005, 2016, 2024
JUDGE_N, RETIRE_T, PROMOTE_T = 50, -1.5, 2.0      # 評価は50回から (2026-12-08 の決まり)


def key(g):
    ft = g["fam"] == "FT"
    return repr(tuple(g[k] for k in GENES if ft or k not in ("big", "mid", "w", "maxd")))


def rand(rng):
    return {k: v[int(rng.integers(len(v)))] for k, v in GENES.items()}


def child(rng, a, b):
    """掛け合わせ + 1〜2か所の変異"""
    g = {k: (a if rng.random() < .5 else b)[k] for k in GENES}
    for k in rng.choice(list(GENES), int(rng.integers(1, 3)), replace=False):
        g[k] = GENES[k][int(rng.integers(len(GENES[k])))]
    return g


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


def _z(x):
    s = x.std()
    return float(x.mean() / s) if s > 0 else -9.


def fitness(x, team, first):
    """作る・確かめるの悪い方。単独でも両方プラスで、今のチームに足した時に両方で安定が上がるものだけが正の点になる"""
    out = []
    for m in (first, ~first):
        if x[m].mean() <= 0:
            return -1.
        out.append(_z(team[m] + x[m]) - _z(team[m]))
    return min(out)


def load():
    return json.load(open(POP)) if os.path.exists(POP) else {"gen": 0, "pop": [], "tested": 0}


def save(st):
    tmp = POP + ".tmp"
    json.dump(st, open(tmp, "w"), ensure_ascii=False, indent=1)
    os.replace(tmp, POP)


def _note(rows):
    if rows:
        jlog.append(HIST, pd.DataFrame(rows, columns=["time_utc", "gen", "id", "event", "detail"]))


def generation(raw, now=None, kids=KIDS):
    """1世代。raw は23年の15分足"""
    now = pd.Timestamp(now or pd.Timestamp.now(tz="UTC"))
    st = load()
    st["gen"] += 1
    rng = np.random.default_rng(1000 + st["gen"])
    d = prepare(raw[raw.index.year < SEAL])
    idx = pd.date_range(d.index[2500].floor("D"), d.index[-1].floor("D"), freq="B")
    first, cache = np.asarray(idx.year < SPLIT), {}
    team = sum(daily(trades(d, g, cache), idx) for g in BENCH.values())
    live = [p for p in st["pop"] if p["state"] != "引退"]
    dead = {key(p["gene"]) for p in st["pop"] if p["state"] == "引退"} | {key(g) for g in BENCH.values()}
    par = [p["gene"] for p in live] + list(BENCH.values())
    cand = {key(p["gene"]): (p["gene"], p) for p in live}
    for i in range(kids):
        g = rand(rng) if i % 3 == 0 else child(rng, par[int(rng.integers(len(par)))], par[int(rng.integers(len(par)))])
        if key(g) not in dead:
            cand.setdefault(key(g), (g, None))
    st["tested"] += sum(p is None for _, p in cand.values())
    xs = {}
    for k, (g, _) in sorted(cand.items(), key=lambda kv: repr(kv[1][0])):
        t = trades(d, g, cache)
        if len(t) >= 300:
            xs[k] = daily(t, idx)
    # 紙の試験の途中のものは、23年の順番だけでは落とさない (50回たまる前に入れ替え続けると、いつまでも答えが出ない)。空いた席に新しい子を入れる
    keep = [p for p in live]
    rows, acc = [], team + sum((xs[key(p["gene"])] for p in keep if key(p["gene"]) in xs), np.zeros(len(idx)))
    while len(keep) < SIZE:
        have = {key(p["gene"]) for p in keep}
        sc = {k: fitness(x, acc, first) for k, x in xs.items() if k not in have}
        if not sc or max(sc.values()) <= 0:
            break
        k = max(sc, key=sc.get)
        n = 1 + max([int(p["id"][1:]) for p in st["pop"]], default=0)
        p = {"id": f"E{n:03d}", "gene": cand[k][0], "born": f"{now:%Y-%m-%d %H:%M}", "gen": st["gen"], "state": "紙", "gain": round(sc[k], 5)}
        keep.append(p); st["pop"].append(p); acc = acc + xs[k]
        rows.append([p["born"], st["gen"], p["id"], "誕生", f"{describe(p['gene'])}・チームの安定 +{sc[k]:.4f}"])
    save(st)
    _note(rows or [[f"{now:%Y-%m-%d %H:%M}", st["gen"], "", "変化なし", f"席の空き {SIZE - len(keep)}・新しく試した {len(cand) - len(live)}"]])
    return rows


def _paper_log():
    if not os.path.exists(LOG):
        return pd.DataFrame(columns=["time_utc", "exit_utc", "id", "side", "R"])
    return pd.read_csv(LOG)


def paper(raw, now=None):
    """生まれた後の取引を足すだけ。最後に付けた決済の後から続ける"""
    st = load()
    if not st["pop"]:
        return 0
    d, cache, old, add = prepare(raw), {}, _paper_log(), []
    t0 = min(p["born"] for p in st["pop"])
    for i, g, born in [(k, g, t0) for k, g in BENCH.items()] + [(p["id"], p["gene"], p["born"]) for p in st["pop"] if p["state"] != "引退"]:
        o = old[old.id == i]
        since = max([pd.Timestamp(born, tz="UTC")] + ([pd.Timestamp(o.exit_utc.max(), tz="UTC")] if len(o) else []))
        t = trades(d, g, cache, since)
        t = t[~t.time_utc.dt.strftime("%Y-%m-%d %H:%M").isin(o.time_utc)]
        for r in t.itertuples():
            add.append([f"{r.time_utc:%Y-%m-%d %H:%M}", f"{r.exit_utc:%Y-%m-%d %H:%M}", i, int(r.side), round(float(r.R), 3)])
    if add:
        jlog.append(LOG, pd.DataFrame(sorted(add), columns=["time_utc", "exit_utc", "id", "side", "R"]))
    return len(add)


def _t(r):
    return float(r.mean() / r.std() * np.sqrt(len(r))) if len(r) > 1 and r.std() > 0 else 0.


def judge(now=None):
    """紙の成績で引退・昇格候補を決める。戻り値: 新しく候補になった個体"""
    now, st, log = pd.Timestamp(now or pd.Timestamp.now(tz="UTC")), load(), _paper_log()
    rows, new = [], []
    m = max(1, sum(p["state"] != "引退" for p in st["pop"]))
    for p in st["pop"]:
        if p["state"] == "引退":
            continue
        r = log[log.id == p["id"]].R
        if len(r) < JUDGE_N:
            continue
        t, bench = _t(r), log[log.id.isin(BENCH) & (log.time_utc >= p["born"])].R
        need = PROMOTE_T + .5 * np.log(m)        # 並べて試す数が多いほど、偶然の1位が出やすい分だけ厳しくする
        if t <= RETIRE_T or (len(r) >= 3 * JUDGE_N and r.mean() <= 0):
            p["state"] = "引退"; ev = "引退"
        elif p["state"] == "紙" and t >= need and r.mean() > (bench.mean() if len(bench) else 0):
            p["state"] = "昇格候補"; ev = "昇格候補"; new.append(p)
        else:
            continue
        rows.append([f"{now:%Y-%m-%d %H:%M}", st["gen"], p["id"], ev, f"紙 {len(r)}回 平均 {r.mean():+.2f}R t {t:.1f}"])
    save(st); _note(rows)
    return new


def describe(g):
    n = {"FT": f"流れ {g['big']:g}日+{g['mid']:g}日", "MC": "MACD×流れ", "MC4": "MACD×4時間足", "D1": "もみ合い放れ"}[g["fam"]]
    a = {"all": "", "strong": "・トレンドが強い時だけ", "weak": "・トレンドが弱い時だけ"}[g["adx"]]
    return f"{n}・{g['hours']}時{a}・損切り{g['sl']:g}ATR・追いかけ{g['trail']:g}ATR"


def table():
    st, log = load(), _paper_log()
    if not st["pop"]:
        return ["作戦の進化: まだ始まっていない"]
    f = lambda i: (lambda r: f"紙 {len(r)}回" + (f" 平均 {r.mean():+.2f}R 合計 {r.sum():+.1f}R" if len(r) else ""))(log[log.id == i].R)
    out = [f"第{st['gen']}世代・これまでに試した {st['tested']}通り。{JUDGE_N}回たまるまで良し悪しは決めない"]
    out += [f"・比べる相手 {k}: {f(k)}" for k in BENCH]
    out += [f"{'⭐' if p['state'] == '昇格候補' else '・'} {p['id']} {describe(p['gene'])}: {f(p['id'])}" for p in st["pop"] if p["state"] != "引退"]
    return out + [f"引退 {sum(p['state'] == '引退' for p in st['pop'])}体"]


def main(cmd):
    from . import live_tl, notify
    if cmd == "generation":
        from . import m1data
        m1 = m1data.load()
        if m1.empty:
            raise SystemExit("23年の1分足が無い (data-m1)")
        generation(m1data.resample(m1, "15min"))
    raw = live_tl._bars15()
    if raw is None or len(raw) < 2600:
        raise SystemExit("15分足を取れない")
    print("紙の取引", paper(raw), "件を追加")
    for p in judge():
        notify.send(f"⭐ 進化: 作戦 {p['id']} が昇格の基準を越えました", describe(p["gene"]) + "\n" + "\n".join(table()[1:3])
                    + "\n通知に加えるかどうかは、あなたの承認で決めます (自動では加えません)", 5763719)
    print("\n".join(table()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "paper")
