"""スキャルピングの毎週の研究と紙の運用 (2026-12-24 利用者『スキャルピングでの利益を徹底研究。これは毎週やろう』
『毎週研究をして、成果を上げられる見込みがある作戦は紙の上での採用をできるだけする』『一定期間運用して成果が出るようなら実際に採用』)。
AI は使わない (Python の計算だけ)。通知の合図・売買の決まり・重み・張りには一切つながらない。注文も出さない。

1. research: 毎週末、まだ試していない組み合わせ (fxpred/scalp_core.py の部品の組み合わせ) を 2000個、23年の1分足で確かめる → journal/scalp_weekly_trials.csv
   4割は、作る期間 (2015年まで) の成績が良かったものを1〜2か所変えた形。確かめる期間の成績では次に試すものを選ばない
2. add: 見込みのあるもの (config/scalp_paper.json の to_paper) を紙の運用に載せる → journal/scalp_paper_book.csv
3. record: 5分監視が取った1分足 (state/shared/bars1.pkl) を読み、載せた時刻より後の取引だけを記録 → journal/scalp_paper.csv。値段は取りに行かない
4. review: 決めた週 (13・26・52・104週目) に合格・終了を判定。合格しても何も始まらない。週末のまとめで利用者に聞くだけ
使い方: python -m fxpred.scalp_weekly weekly [--trials 2000] [--minutes 90] [--week 2026-12-26] / record / section"""
import argparse
import json
import os
import time
from statistics import NormalDist

import numpy as np
import pandas as pd

from . import jlog, scalp_core as sc

ROOT = os.path.join(os.path.dirname(__file__), "..")
J = lambda *p: os.path.join(ROOT, *p)
CFG, TRIALS, BOOK = J("config", "scalp_paper.json"), J("journal", "scalp_weekly_trials.csv"), J("journal", "scalp_paper_book.csv")
PAPER, LOG, REPORT = J("journal", "scalp_paper.csv"), J("journal", "scalp_weekly.csv"), J("reports", "scalp_weekly.md")
SHARED1 = J("state", "shared", "bars1.pkl")
ON = ("紙", "合格・返事待ち")
BEAT = "スキャルピングの紙の運用"
N_RAND, SETTLE = 200, pd.Timedelta(minutes=60)
BCOLS = ["id", "key", "status", "start_utc", "week", "lab_R", "lab_build", "lab_check", "lab_2022", "t_check", "p_rand", "lab_n_year", "lab_sd", "lab_n", "lab_t",
         "org4", "dd_limit", "strict", "looks_done", "ended_utc", "note"]
PCOLS = ["id", "time_utc", "side", "exit_utc", "R", "cost_R", "coin_R", "risk_pips", "price", "recorded_utc"]


def cfg() -> dict:
    return json.load(open(CFG, encoding="utf-8"))


def _read(p, cols=None):
    return pd.read_csv(p) if os.path.exists(p) and os.path.getsize(p) > 1 else pd.DataFrame(columns=cols or [])


def week_of(now: pd.Timestamp) -> str:
    """週の名前 = 直前の土曜 (UTC)"""
    return f"{(now - pd.Timedelta(days=(now.weekday() - 5) % 7)):%Y-%m-%d}"


# ------------------------------------------------------------------ 1. 研究
def _t(x):
    x = np.asarray(x, float)
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 and x.std() > 0 else 0.0


def max_dd(x) -> float:
    c = np.r_[0.0, np.cumsum(np.asarray(x, float))]
    return float((np.maximum.accumulate(c) - c).max())


def dd_limit(x, n, q, seed=1) -> float:
    """研究 (確かめる期間) の成績どおりに n回 続けた時の、最大下落の上位 (1-q) の深さ"""
    rng = np.random.default_rng(seed); x = np.asarray(x, float)
    return float(np.quantile([max_dd(rng.choice(x, n)) for _ in range(1000)], q))


def evaluate(B, sp, c, t_cut) -> tuple[dict, pd.DataFrame | None]:
    """1つの組み合わせの成績。c = to_paper の決まり"""
    s, pool = sc.signal(B, sp)
    st = {"sig_id": sc.sig_id(B, s, sp)}
    t = sc.trades(B, s, sc.EXITS[sp["exit"]])
    y = t.entry.dt.year.values
    b, k = y <= 2015, y >= 2016
    if b.sum() < 100 or k.sum() < 100:
        return {**st, "note": f"回数が少ない ({len(t)}回)"}, None
    R, net_coin = t.R.values, t.coin.values - t.cost_R.values
    yr = pd.Series(R).groupby(y).mean()
    f = lambda v: round(float(v), 4)
    st.update(n_year=round(len(t) / len(yr), 1), n_check=int(k.sum()), R=f(R.mean()), nocost_R=f(t.gross.mean()), build=f(R[b].mean()), check=f(R[k].mean()),
              t_build=round(_t(R[b]), 2), t_check=round(_t(R[k]), 2), r2022=f(R[y >= 2022].mean()) if (y >= 2022).any() else None,
              pos_years=f"{(yr > 0).sum()}/{len(yr)}", win_build=round(float((R[b] > 0).mean()), 3), win_check=round(float((R[k] > 0).mean()), 3),
              cost2_check=f((R - t.cost_R.values)[k].mean()), coin_check=f(net_coin[k].mean()), sd_check=f(R[k].std()), prospect=False, candidate=False)
    if not (st["build"] > 0 and st["check"] > 0 and (st["r2022"] or 0) > 0 and st["t_check"] >= c["t_check_min"] and st["n_year"] >= c["n_year_min"]
            and st["cost2_check"] > 0 and st["check"] > st["coin_check"]):
        return st, None
    d = sc.trades(B, s, sc.EXITS[sp["exit"]], delay=1, both=False)
    dy = d.entry.dt.year.values
    st["delay_build"], st["delay_check"] = f(d.R.values[dy <= 2015].mean()), f(d.R.values[dy >= 2016].mean())
    rr = sc.match_random(B, s, pool, sp, N_RAND, int(st["sig_id"][1:7], 16))
    st.update(random_build=f(rr[:, 0].mean()), random_check=f(rr[:, 1].mean()), n_rand=len(rr),
              p_rand=round((1 + int((rr[:, 1] >= R[k].mean()).sum())) / (len(rr) + 1), 4),
              t_excess=round(st["t_check"] * (st["check"] - rr[:, 1].mean()) / st["check"], 2))
    st["prospect"] = bool(st["delay_build"] > 0 and st["delay_check"] > 0 and st["p_rand"] <= c["p_rand_max"] and st["build"] > st["random_build"])
    st["candidate"] = bool(st["prospect"] and st["t_excess"] >= t_cut and st["check"] - st["random_check"] >= 0.05)      # 研究所の合格線も越えたか
    return st, t


def _t_cut(mine: pd.DataFrame) -> float:
    """合格線: 研究所・前のスキャルピング研究・この研究の全部の試行を合わせた多重検定 (FDR 10%)"""
    from . import scalp_lab
    old = _read(scalp_lab.CSV)
    keep = [c for c in ("key", "sig_id", "R", "build", "check", "n_year", "t_check") if c in old]
    return scalp_lab.t_cut_now(pd.concat([old[keep], mine[[c for c in keep if c in mine]]], ignore_index=True))


def draw(rng, tried: set, near: list[dict], share: float) -> dict:
    """まだ試していない組み合わせを1つ。near = 作る期間で良かったもの"""
    p_tf = [.1, .2, .4, .3]
    for _ in range(1000):
        if near and rng.random() < share:
            sp = dict(near[rng.integers(len(near))]); sp["how"] = "近く"
            for d in rng.choice(sc.DIMS, size=int(rng.integers(1, 3)), replace=False):
                sp[d] = str(rng.choice(sc.MENU[d]))
        else:
            sp = {d: str(rng.choice(sc.MENU[d], p=p_tf if d == "tf" else None)) for d in sc.DIMS}; sp["how"] = "新しい"
        if sc.key(sp) not in tried:
            return sp
    raise RuntimeError("試していない組み合わせが見つからない")


def research(m1, week: str, n: int, minutes: float, now, dry=False) -> dict:
    """戻り値 {key: 取引の表} (この回で見込みありになったもの)"""
    c, t0 = cfg(), time.time()
    old = _read(TRIALS, ["key", "sig_id", "week", "R", "t_build", "n_year"])
    done = int(old[old.week == week].R.notna().sum())
    if done >= n:
        print(f"(毎週のスキャルピング) {week} の週は済み ({done}個)"); return {}
    t_cut = _t_cut(old)
    tried, seen = set(old.key), set(old.sig_id.dropna())
    top = lambda a: [sc.parse(k) for k in a.dropna(subset=["t_build"])[lambda x: x.n_year >= 50].sort_values("t_build", ascending=False).key.head(40)]
    near = top(old)
    rng = np.random.default_rng(int(week.replace("-", "")) * 1000 + len(old) % 1000)
    BB, rows, hits, k = {}, [], {}, 0
    print(f"(毎週のスキャルピング) {week}: 済み {done} / {n}・合格線 t {t_cut}・これまで {len(old)}個", flush=True)
    while done + k < n and time.time() - t0 < minutes * 60 and len(rows) < 3 * n:
        if len(rows) % 100 == 99:                       # この週に試した分も、次の『近く』の元にする
            near = top(pd.concat([old, pd.DataFrame(rows)], ignore_index=True))
        sp = draw(rng, tried, near, c["research"]["near_share"])
        ky = sc.key(sp); tried.add(ky)
        if sp["tf"] not in BB:
            BB[sp["tf"]] = sc.Bars(m1, sp["tf"])
        st, t = evaluate(BB[sp["tf"]], sp, c["to_paper"], t_cut)
        if st["sig_id"] in seen:                        # 名前は違うが同じ取引。検定の数には入れない
            st = {"sig_id": st["sig_id"], "note": "同じ取引"}; t = None
        seen.add(st["sig_id"])
        k += "R" in st
        rows.append({"time_utc": f"{now:%Y-%m-%d %H:%M}", "week": week, "key": ky, "how": sp["how"], "t_cut": t_cut, **st})
        if st.get("prospect"):
            hits[ky] = t
            print(f"  見込み {ky}: 作る {st['build']:+.3f} / 確かめ {st['check']:+.3f} (t {st['t_check']}) / 適当 {st['random_check']:+.3f} (p {st['p_rand']})", flush=True)
    print(f"(毎週のスキャルピング) {len(rows)}個引いて {k}個を計算 ({time.time() - t0:.0f}秒)・見込み {len(hits)}個", flush=True)
    if not dry and rows:
        cols = ["time_utc", "week", "key", "how", "sig_id", "n_year", "n_check", "R", "nocost_R", "build", "check", "r2022", "t_build", "t_check", "pos_years", "win_build",
                "win_check", "cost2_check", "coin_check", "sd_check", "delay_build", "delay_check", "random_build", "random_check", "n_rand", "p_rand", "t_excess",
                "t_cut", "prospect", "candidate", "note"]
        jlog.append(TRIALS, pd.DataFrame(rows).reindex(columns=cols))
    return hits if not dry else {"rows": pd.DataFrame(rows), **hits}


# ------------------------------------------------------------------ 2. 紙の運用に載せる
def overlap(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """同じ向きで30分以内に入る取引の割合 (回数の少ない方から見て)。確かめる期間だけ"""
    a, b = (x[x.entry >= "2016-01-01"] for x in (a, b))
    if len(a) > len(b):
        a, b = b, a
    if not len(a):
        return 0.0
    hit = np.zeros(len(a), bool)
    for s in (1, -1):
        eb = np.sort(b.entry[b.side == s].values.astype("datetime64[s]").astype(np.int64)); m = (a.side == s).values
        ea = a.entry.values.astype("datetime64[s]").astype(np.int64)[m]
        if len(eb) and len(ea):
            i = np.clip(np.searchsorted(eb, ea), 1, len(eb) - 1) if len(eb) > 1 else np.zeros(len(ea), int)
            hit[m] = np.minimum(np.abs(eb[i] - ea), np.abs(eb[np.maximum(i - 1, 0)] - ea)) <= 1800
    return float(hit.mean())


def _org4(m1) -> list[pd.DataFrame]:
    """もう紙の上で動いている組織4 の2つの型。どれだけ重なるかを記録に書くため (別の枠なので、重なっても載せる)"""
    from .org import scalper
    d = scalper.bars5(m1)
    out = []
    for f in (scalper.tokyo, scalper.west):
        s = f(d); i = np.where(s != 0)[0]
        out.append(pd.DataFrame({"entry": d.index[i] + pd.Timedelta(minutes=5), "side": s[i]}))
    return out


def add(m1, week) -> list[str]:
    c = cfg()["to_paper"]; q = cfg()["drop"]["dd_quantile"]
    tr, book = _read(TRIALS), _read(BOOK, BCOLS)
    on = book[book.status.isin(ON)]
    room = c["max_new_per_week"] - int((book.week == week).sum())
    now = pd.Timestamp.now(tz="UTC")             # 計算の後の時刻。これより後に入る取引だけを数える
    w = tr[(tr.week == week) & (tr.prospect.astype(str) == "True") & ~tr.key.isin(book.key)] if len(tr) else tr
    w = w.sort_values("t_excess", ascending=False)
    if room <= 0 or not len(w):
        return []
    BB = {}
    def tab(k):
        sp = sc.parse(k)
        B = BB.setdefault(sp["tf"], None) or sc.Bars(m1, sp["tf"]); BB[sp["tf"]] = B
        return sc.trades(B, sc.signal(B, sp)[0], sc.EXITS[sp["exit"]], both=False)
    org4, have, p = _org4(m1), {r.id: tab(r.key) for r in on.itertuples()}, _read(PAPER, PCOLS)
    now_t = {r.id: pooled(r, stat(p[p.id == r.id], 1.0)) for r in on.itertuples() if r.status == "紙"}      # 今あるものの、研究と紙を合わせた t値
    new, out = [], {}
    for r in w.itertuples():
        if len(new) >= room:
            break
        t = tab(r.key)
        ov = max([overlap(t, h) for h in have.values()], default=0.0)
        if ov > c["overlap_max"]:
            print(f"  載せない (今あるものと {ov:.0%} 重なる): {r.key}"); continue
        pid = f"SP{len(book) + len(new) + 1:03d}"
        if len(have) >= c["max_on_paper"]:                          # 枠がいっぱい: 一番弱いものよりはっきり強い時だけ入れ替える
            weak = min(now_t, key=now_t.get) if now_t else None
            if weak is None or r.t_excess < now_t[weak] + c["swap_margin"]:
                break
            out[weak] = pid; have.pop(weak); now_t.pop(weak)
        x = t.R.values[t.entry.dt.year.values >= 2016]
        new.append({"id": pid, "key": r.key, "status": "紙", "start_utc": f"{now:%Y-%m-%d %H:%M}", "week": week, "lab_R": r.R,
                    "lab_build": r.build, "lab_check": r.check, "lab_2022": r.r2022, "t_check": r.t_check, "p_rand": r.p_rand, "lab_n_year": r.n_year,
                    "lab_sd": r.sd_check, "lab_n": len(x), "lab_t": r.t_excess, "org4": round(max(overlap(t, h) for h in org4), 2), "dd_limit": round(dd_limit(x, int(max(r.n_year, 100)), q), 1), "strict": bool(r.candidate), "looks_done": 0,
                    "ended_utc": "", "note": ""})
        have[pid] = t
    if out:
        for c_ in ("note", "ended_utc"):
            book[c_] = book[c_].fillna("").astype(object)
        for i in book.index[book.id.isin(out)]:
            book.loc[i, ["status", "ended_utc", "note"]] = ["終了", f"{now:%Y-%m-%d %H:%M}", f"{now:%Y-%m-%d} もっと強い {out[book.id[i]]} と入れ替え"]
        book[BCOLS].to_csv(BOOK, index=False)
    if new:
        jlog.append(BOOK, pd.DataFrame(new)[BCOLS])
    return [x["key"] for x in new]


# ------------------------------------------------------------------ 3. 紙の取引の記録 (5分監視から)
def record(now=None, m1=None, book=None, old=None, save=True) -> list[dict]:
    now = now or pd.Timestamp.now(tz="UTC")
    book = _read(BOOK, BCOLS) if book is None else book
    on = book[book.status.isin(ON)]
    if not len(on):
        return []
    if m1 is None:
        from . import org2plus
        m1 = org2plus.clean1(pd.read_pickle(SHARED1))      # 取得元の異常値を除く
    old = _read(PAPER, PCOLS) if old is None else old
    last = old.groupby("id").exit_utc.max().to_dict()
    BB, new = {}, []
    for r in on.itertuples():
        sp = sc.parse(r.key)
        if sp["tf"] not in BB:
            BB[sp["tf"]] = sc.Bars(m1, sp["tf"])
        B = BB[sp["tf"]]
        t = sc.trades(B, sc.signal(B, sp)[0], sc.EXITS[sp["exit"]])
        # 載せた時刻より後に入った取引だけ。遅れて届く足で結果が変わらないよう、決済から1時間たったものだけ記録する
        t = t[t.closed & (t.entry >= pd.Timestamp(r.start_utc, tz="UTC")) & (t.exit <= B.d.index[-1] - SETTLE)]
        for x in t.itertuples():
            en, ex = f"{x.entry:%Y-%m-%d %H:%M}", f"{x.exit:%Y-%m-%d %H:%M}"
            if en < last.get(r.id, ""):
                continue
            last[r.id] = ex
            new.append({"id": r.id, "time_utc": en, "side": int(x.side), "exit_utc": ex, "R": round(x.R, 3), "cost_R": round(x.cost_R, 3),
                        "coin_R": round(x.coin - x.cost_R, 3), "risk_pips": round(x.risk_pips, 1), "price": round(x.price, 3), "recorded_utc": f"{now:%Y-%m-%d %H:%M}"})
    if new and save:
        jlog.append(PAPER, pd.DataFrame(new)[PCOLS])
    return new


# ------------------------------------------------------------------ 4. 判定
def line(n_on: int, g: dict) -> float:
    """合格に要る t値。同時に載っている数 × 判定の回数 で割る"""
    return round(NormalDist().inv_cdf(1 - g["family_error"] / max(n_on, 1) / len(g["check_weeks"])), 2)


def stat(x: pd.DataFrame, cost_x: float) -> dict:
    if not len(x):
        return {"n": 0, "mean": 0.0, "sum": 0.0, "t": 0.0, "dd": 0.0, "cost": 0.0, "edge": 0.0}
    x = x.sort_values("exit_utc")
    return {"n": len(x), "mean": float(x.R.mean()), "sum": float(x.R.sum()), "t": _t(x.R), "dd": max_dd(x.R),
            "cost": float((x.R - (cost_x - 1) * x.cost_R).mean()), "edge": float((x.R - x.coin_R).mean())}


def pooled(r, s: dict) -> float:
    """研究の確かめる期間 (同じ時刻に適当に入る分を引いた t値) と紙の取引を合わせた t値"""
    a, b = float(r.lab_n), float(s["n"])
    return (float(r.lab_t) * a ** .5 + s["t"] * b ** .5) / max(a + b, 1) ** .5


def reach(r, z: float, t_cut: float, g: dict) -> int | None:
    """研究の成績どおりなら、どの判定の週で合格の線に届くか (届かなければ None)"""
    for w in g["check_weeks"]:
        n = float(r.lab_n_year) * w / 52
        t = float(r.lab_check) / float(r.lab_sd) * n ** .5
        if n >= g["min_trades"] and (t >= z or (t >= g["paper_t_min"] and pooled(r, {"n": n, "t": t}) >= t_cut)):
            return w
    return None


def decide(r, s: dict, weeks: float, n_on: int, C: dict, t_cut: float) -> tuple[str, int, str]:
    """(状態, 済んだ判定の数, 理由)"""
    g, d = C["graduate"], C["drop"]
    done = int(r.looks_done)
    if s["n"] >= d["min_trades"] and s["mean"] <= d["mean_R"]:
        return "終了", done, f"{s['n']}回で平均 {s['mean']:+.3f}R"
    if s["dd"] > float(r.dd_limit):
        return "終了", done, f"下落 {s['dd']:.1f}R が線 {float(r.dd_limit):.1f}R を超えた"
    due = sum(weeks >= w for w in g["check_weeks"])
    if r.status != "紙" or due <= done:
        return r.status, done, ""
    z = line(n_on, g)
    pt = pooled(r, s)
    a, b = s["t"] >= z, s["t"] >= g["paper_t_min"] and pt >= t_cut
    if s["n"] >= g["min_trades"] and s["cost"] > 0 and s["edge"] > 0 and (a or b):
        return "合格・返事待ち", due, f"{weeks:.0f}週・{s['n']}回・平均 {s['mean']:+.3f}R・紙だけの t {s['t']:.2f} (線 {z})・研究と合わせた t {pt:.2f} (線 {t_cut})"
    if due >= len(g["check_weeks"]):
        return "終了", due, f"{weeks:.0f}週で合格の線に届かなかった (紙だけ t {s['t']:.2f} / {z}・合わせて {pt:.2f} / {t_cut}・{s['n']}回)"
    return "紙", due, f"{weeks:.0f}週の判定: 継続 (紙だけ t {s['t']:.2f} / {z}・合わせて {pt:.2f} / {t_cut}・{s['n']}回)"


def review(now) -> None:
    book = _read(BOOK, BCOLS)
    if not len(book):
        return
    C, p = cfg(), _read(PAPER, PCOLS)
    t_cut = float(_read(TRIALS).t_cut.iloc[-1])
    for c in ("note", "ended_utc"):
        book[c] = book[c].fillna("").astype(object)
    n_on = int((book.status == "紙").sum())
    for i, r in book[book.status.isin(ON)].iterrows():
        weeks = (now - pd.Timestamp(r.start_utc, tz="UTC")).total_seconds() / 604800
        st, looks, why = decide(r, stat(p[p.id == r.id], C["graduate"]["cost_x"]), weeks, n_on, C, t_cut)
        book.loc[i, "looks_done"] = looks
        if why:
            book.loc[i, "note"] = f"{now:%Y-%m-%d} {why}"
        if st != r.status:
            book.loc[i, "status"] = st
            if st == "終了":
                book.loc[i, "ended_utc"] = f"{now:%Y-%m-%d %H:%M}"
    book[BCOLS].to_csv(BOOK, index=False)


def name(k: str) -> str:
    return " / ".join(x for x in k.split("|")[1:] if x not in ("なし", "両方", "付く"))


def section(now=None, short=True) -> list[str]:
    """週末のまとめに載せる行。short=False は reports 用に全部の作戦を出す"""
    now = now or pd.Timestamp.now(tz="UTC")
    tr, book, p, C = _read(TRIALS), _read(BOOK, BCOLS), _read(PAPER, PCOLS), cfg()
    if not len(tr):
        return []
    wk, g = week_of(now), C["graduate"]
    w = tr[tr.week >= wk]
    on, S = book[book.status.isin(ON)], {i: stat(p[p.id == i], g["cost_x"]) for i in book.id}
    L = [f"⏱ スキャルピングの毎週の研究: この週末 {int(w.R.notna().sum())}個を試した (これまで {int(tr.R.notna().sum())}個)・見込みあり {int((w.prospect.astype(str) == 'True').sum())}個・"
         f"紙に載せた {int((book.week >= wk).sum())}個・紙で運用中 {len(on)}個 (上限 {C['to_paper']['max_on_paper']})"]
    if len(on):
        x = p[p.id.isin(on.id)]; s = stat(x, 1.0)
        L.append(f"紙の成績 (コスト込み・まだ実力は未確認): 合わせて {s['n']}回・平均 {s['mean']:+.3f}R・合計 {s['sum']:+.1f}R" if s["n"] else "紙の成績: まだ取引なし")
        try:
            h = pd.read_csv(J("journal", "heartbeat.csv"), dtype=str, on_bad_lines="skip"); h = h[h.part == BEAT]
            L.append(f"紙の見張りが最後に動いた時刻: {h.time_utc.iloc[-1]} UTC{' (⚠ エラー)' if h.status.iloc[-1] != 'ok' else ''}" if len(h) else "⚠ 紙の見張りが動いた記録がまだ無い")
        except Exception as e:
            L.append(f"⚠ 紙の見張りの記録を読めない ({type(e).__name__})")
        z = line(int((on.status == "紙").sum()), g)
        tc = float(tr.t_cut.iloc[-1])
        rk = sorted(on.itertuples(), key=lambda r: -S[r.id]["t"])
        for r in rk[:4 if short else None]:
            q = S[r.id]
            L.append(f"・{r.id} {name(r.key)}: " + (f"{q['n']}回 平均 {q['mean']:+.3f}R・t {q['t']:.1f} (合格の線 {z})・研究と合わせた t {pooled(r, q):.1f} (線 {tc})・下落 {q['dd']:.1f}/{float(r.dd_limit):.0f}R" if q["n"] else "まだ取引なし"))
    for r in book[(book.status == "終了") & (book.ended_utc.fillna("").astype(str) >= wk)].itertuples():
        L.append(f"✖ 終えた {r.id} {name(r.key)}: {r.note}")
    for r in book[book.status == "合格・返事待ち"].itertuples():
        L.append(f"✅ 紙で合格の線を越えた {r.id} {name(r.key)}: {r.note}。採用するかを Claude に伝えてください (返事があるまで何も変えません)")
    return L


def write_report(now) -> None:
    tr, book, C = _read(TRIALS), _read(BOOK, BCOLS), cfg()
    if not len(tr):
        return
    ok = tr.dropna(subset=["R"])
    f = lambda x: f"{x:+.3f}" if pd.notna(x) else ""
    L = ["# スキャルピングの毎週の研究と紙の運用", "", f"更新 {now:%Y-%m-%d %H:%M} UTC。通知・売買の決まりには使っていない。紙の上の記録だけ", "", *[x + "  " for x in section(now, short=False)], "",
         "## 紙に載せた作戦", "", "| 番号 | 状態 | 作戦 | 載せた時刻 (UTC) | 研究 作る / 確かめ / 2022- | t値 | 適当でも勝つ割合 | 年の回数 | 研究どおりなら合格の線に届くか | 組織4 との重なり | メモ |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    tc = float(tr.t_cut.iloc[-1])
    z = line(int((book.status == "紙").sum()), C["graduate"])
    for r in book.itertuples():
        wk = reach(r, z, tc, C["graduate"])
        L.append(f"| {r.id} | {r.status} | {name(r.key)} | {r.start_utc} | {f(r.lab_build)} / {f(r.lab_check)} / {f(r.lab_2022)} | {r.t_check} (適当の分を引くと {r.lab_t}) | {r.p_rand:.1%} | {r.lab_n_year:.0f} | {f'{wk}週目' if wk else '104週では届かない'} | {r.org4:.0%} | {r.note if isinstance(r.note, str) else ''} |")
    L += ["", "研究の成績は、たくさん試した中から選んだものなので、本当の力は表の数字より低いと見る。", "", "## 週ごとの研究", "", "| 週 (土曜) | 試した数 | コスト前プラス | コスト後プラス | 両期間プラス | 見込みあり | 研究所の合格線も越えた |", "|---|---|---|---|---|---|---|"]
    yes = lambda s: int((s.astype(str) == "True").sum())
    for w, x in ok.groupby("week"):
        L.append(f"| {w} | {len(x)} | {int((x.nocost_R > 0).sum())} | {int((x.R > 0).sum())} | {int(((x.build > 0) & (x.check > 0)).sum())} | {yes(x.prospect)} | {yes(x.candidate)} |")
    L += ["", "## 部品ごとの平均 (コスト込み・全部の試行)", ""]
    pr = pd.DataFrame([sc.parse(k) for k in ok.key], index=ok.index)
    for d, nm in (("tf", "足"), ("sess", "時間帯"), ("filt", "絞り込み"), ("sign", "向き")):
        m = ok.R.groupby(pr[d]).agg(["size", "mean"]).sort_values("mean", ascending=False)
        L.append(f"- {nm}: " + "・".join(f"{k} {v['mean']:+.3f}R ({v['size']:.0f})" for k, v in m.iterrows()))
    L += ["", "## 決まり (config/scalp_paper.json)", ""] + [f"- {k}: {v['why']}" for k, v in C.items() if isinstance(v, dict)]
    L += [f"- 今の合格の線: 紙だけなら t {z}、研究と合わせるなら t {tc} (同時に {int((book.status == '紙').sum())}個・判定 {len(C['graduate']['check_weeks'])}回)", ""]
    open(REPORT, "w", encoding="utf-8").write("\n".join(L))


def weekly(n=None, minutes=90.0, week=None):
    from . import m1data
    now = pd.Timestamp.now(tz="UTC")
    week, n = week or week_of(now), n or cfg()["research"]["trials_per_week"]
    review(now)
    m1 = m1data.load()
    if m1.empty:
        raise SystemExit("1分足が無い")
    from . import lab_tests
    m1 = lab_tests.open_part(m1)      # 2027-01-01: 2024年からの足は研究に見せない。紙の運用の成績だけで判定する
    research(m1, week, n, minutes, now)
    added = add(m1, week)
    write_report(now)
    tr, book = _read(TRIALS), _read(BOOK, BCOLS)
    w = tr[tr.week == week]
    jlog.append(LOG, [{"time_utc": f"{now:%Y-%m-%d %H:%M}", "week": week, "tried": int(w.R.notna().sum()), "tried_total": int(tr.R.notna().sum()),
                       "prospects": int((w.prospect.astype(str) == "True").sum()), "added": len(added), "on_paper": int(book.status.isin(ON).sum()),
                       "ended": int((book.status == "終了").sum()), "waiting": int((book.status == "合格・返事待ち").sum())}])
    print("\n".join(section(now, short=False)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["weekly", "record", "section"])
    ap.add_argument("--trials", type=int); ap.add_argument("--minutes", type=float, default=90); ap.add_argument("--week")
    a = ap.parse_args()
    if a.what == "weekly":
        weekly(a.trials, a.minutes, a.week)
    elif a.what == "section":
        print("\n".join(section(short=False)))
    else:        # 5分監視の中。1時間に1回だけ計算する (1分足は5日分あるので、毎回でなくても抜けない)
        mark = J("state", "shared", "scalp_paper.done")
        if not os.path.exists(SHARED1) or (os.path.exists(mark) and time.time() - os.path.getmtime(mark) < 55 * 60):
            return
        from . import heartbeat
        try:
            print(f"(スキャルピングの紙の運用) 新しく記録 {len(record())}件")
            heartbeat.beat(BEAT)
        except Exception as e:                  # 5分監視に影響させない
            print("(スキャルピングの紙の運用) エラー:", type(e).__name__, e)
            heartbeat.beat(BEAT, False, f"{type(e).__name__} {e}")
        open(mark, "w").close()


if __name__ == "__main__":
    main()
