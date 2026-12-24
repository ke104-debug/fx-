"""組織3 あらゆる場面で買い・売りのタイミングを探す (2026-12-24 利用者『組織3はあらゆる場面で買いのタイミングを探す担当のはず』
『紙の上での運用だから、無理させて洗練させていけよ』)。旧3 (買い専門) と旧4 (売り専門) を統合したもの。通知しない・記録だけ。

- 場面6つ × 買い・売り = 12の持ち場。流れに逆らう場面も含めて全部探す
- 持ち場ごとに 8つの形 (条件のゆるい・きつい × 決済4種類) = 96の形を、いつも全部 紙の上で取引する (稽古)。journal/org3_forms.csv
- 毎週、23年の記録 (config/org3_prior.json) + 本番の稽古の記録で点数をつけ直し、持ち場ごとに一番良い形を『代表』にする
  点数 = Rの合計 / (回数 + 50)。回数が少ない形は0に寄せる。点数がプラスの代表だけが組織3の成績 (org2plus.csv の N3) になる
  本番で50回以上やって平均 -0.1R 以下の形は、23年の記録が良くても代表から外す
- 23年で後知恵なしに確かめた (毎週、その時までの記録だけで選ぶ): 確かめる期間 (2016年〜) は reports/org3_allround.md"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
PRIOR = os.path.join(ROOT, "config", "org3_prior.json")
FLOG = os.path.join(ROOT, "journal", "org3_forms.csv")
PICK = os.path.join(ROOT, "journal", "org3_pick.csv")
NAME = "組織3 あらゆる場面の売買"
COST = 0.003                       # 往復 0.3pips (原則固定スプレッド0.2 + 滑り0.1)
SHRINK, LIVE_N, LIVE_BAD = 50, 50, -0.10
EXITS = {"追いかけ": dict(sl=1.0, tp=0.0, trail=4.0, be=2.0, hold=96), "広め追いかけ": dict(sl=2.0, tp=0.0, trail=4.0, be=0.0, hold=96),
         "利確2倍": dict(sl=1.5, tp=3.0, trail=0.0, be=0.0, hold=96), "8時間": dict(sl=3.0, tp=0.0, trail=0.0, be=0.0, hold=32)}


def _p(x):
    return np.r_[np.nan, np.asarray(x, float)[:-1]]


def scenes(d: pd.DataFrame) -> dict:
    """(場面, ゆるい/きつい) → (買いの合図, 売りの合図)。d は explore.bars の15分足。確定した足だけを使う"""
    from .. import flowtiming as ft
    fl = ft.trend(d, 3.0, .5)
    c, H, L, a = d.Close, d.High, d.Low, d.atr
    C, bull, pc = c.values, (c > d.Open).values, _p(c)
    mh = np.sign(d.mh.fillna(0).values); pm = _p(mh)
    dist, rsi, up = (c - d.ema20) / a, d.rsi.values, d.up_d.values.astype(bool)
    pr, pf, e5 = _p(rsi), _p(fl), d.ema5.values
    m4 = (c - c.shift(4)) / a.shift(4)
    S = {}
    for k, q in (("ゆるい", .5), ("きつい", 1.0)):
        S["押し目・戻り", k] = ((fl == 1) & (dist.rolling(12).min() < -q).values & (pm <= 0) & (mh > 0),
                            (fl == -1) & (dist.rolling(12).max() > q).values & (pm >= 0) & (mh < 0))
    for k, n in (("ゆるい", 20), ("きつい", 80)):
        hh, ll = H.rolling(n).max().shift().values, L.rolling(n).min().shift().values
        S["高値・安値の抜け", k] = ((C > hh) & (pc <= _p(hh)), (C < ll) & (pc >= _p(ll)))
    hh, ll = H.rolling(96).max().shift().values, L.rolling(96).min().shift().values
    w = hh - ll
    for k, x in (("ゆるい", 25), ("きつい", 18)):
        quiet = d.adx.values < x
        S["レンジの端", k] = (quiet & (L.values <= ll + .15 * w) & bull & (C > ll), quiet & (H.values >= hh - .15 * w) & ~bull & (C < hh))
    for k, z in (("ゆるい", 3), ("きつい", 5)):
        S["急変の反動", k] = ((m4.rolling(8).min() < -z).values & (C > e5) & (pc <= _p(e5)), (m4.rolling(8).max() > z).values & (C < e5) & (pc >= _p(e5)))
    for k, strict in (("ゆるい", False), ("きつい", True)):
        S["流れの変わり目", k] = ((fl == 1) & (pf != 1) & (up | (not strict)), (fl == -1) & (pf != -1) & (~up | (not strict)))
    for k, v in (("ゆるい", 30), ("きつい", 22)):
        S["行き過ぎの戻り", k] = ((pr <= v) & (rsi > v), (pr >= 100 - v) & (rsi < 100 - v))
    return S


def trade_all(d: pd.DataFrame, warm: int, swap: float) -> pd.DataFrame:
    """96の形を全部取引した表 (形ごとに1つずつ持つ)"""
    from .. import million as mi
    jh = d.jst_h.values
    act = (jh >= 10) | (jh < 1)                # 1〜9時台は全部の組織で23年マイナス
    act[:warm] = False
    out = []
    for (sc, k), pair in scenes(d).items():
        for side, x in zip((1, -1), pair):
            pk = ("買い" if side == 1 else "売り") + "・" + sc
            for e, q in EXITS.items():
                t = mi.trades(d, np.where(x, side, 0), pk, cost=COST, act=act, **q)
                if side == -1 and len(t):
                    t["R"] -= swap * (t.exit_time - t.time).dt.total_seconds() / 86400 / t.risk_pips
                out.append(t.assign(post=pk, form=f"{k}/{e}", side=side))
    return pd.concat(out, ignore_index=True).drop(columns="key")


def score(prior: dict, live: pd.DataFrame) -> pd.DataFrame:
    """形ごとの点数。prior = {持ち場|形: [回数, Rの合計]}"""
    g = live.assign(k=live.post + "|" + live.form, R=live.R.astype(float)).groupby("k").R.agg(["size", "sum"]) if len(live) else pd.DataFrame(columns=["size", "sum"])
    rows = []
    for k, (n, s) in prior.items():
        ln, ls = (int(g.loc[k, "size"]), float(g.loc[k, "sum"])) if k in g.index else (0, 0.0)
        bad = ln >= LIVE_N and ls / ln <= LIVE_BAD
        rows.append({"post": k.split("|")[0], "form": k.split("|")[1], "score": -9.0 if bad else (s + ls) / (n + ln + SHRINK), "live_n": ln, "live_R": round(ls, 2)})
    return pd.DataFrame(rows)


def picks(live: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """今週の代表。週が変わった時だけ選び直し、履歴を journal/org3_pick.csv に残す"""
    wk = f"{(now - pd.Timedelta(days=now.weekday())):%Y-%m-%d}"
    old = pd.read_csv(PICK, dtype=str) if os.path.exists(PICK) else pd.DataFrame(columns=["week"])
    if (old.week == wk).any():
        return old[old.week == wk]
    s = score(json.load(open(PRIOR, encoding="utf-8"))["forms"], live)
    b = s.sort_values("score", ascending=False).drop_duplicates("post").copy()
    b["ok"] = b.score > 0
    b["score"] = b.score.round(4)
    b.insert(0, "week", wk)
    b.to_csv(PICK, mode="a", header=not len(old), index=False)
    return b.astype(str)


def record(d: pd.DataFrame, now: pd.Timestamp, start: pd.Timestamp, swap: float) -> list[dict]:
    """org2plus から5分ごとに呼ぶ。決済まで終わった稽古を全部 org3_forms.csv に足し、代表の取引だけを組織3の成績として返す"""
    cols = ["post", "form", "time_utc", "side", "exit_utc", "R", "risk_pips", "price"]
    old = pd.read_csv(FLOG, dtype=str) if os.path.exists(FLOG) else pd.DataFrame(columns=cols)
    pk = picks(old, now)
    rep = set(zip(pk[pk.ok == "True"].post, pk[pk.ok == "True"].form))
    last = old.groupby(["post", "form"]).exit_utc.max().to_dict() if len(old) else {}
    t = trade_all(d, 2000, swap)
    t = t[(t.time >= start) & (t.exit_time <= d.index[-1])].sort_values("time")
    new, official = [], []
    for r in t.itertuples():
        en, xt = f"{r.time:%Y-%m-%d %H:%M}", f"{r.exit_time:%Y-%m-%d %H:%M}"
        if en < last.get((r.post, r.form), ""):       # 記録済み・前の取引と重なるもの
            continue
        last[(r.post, r.form)] = xt
        row = {"time_utc": en, "side": int(r.side), "exit_utc": xt, "R": round(float(r.R), 3), "risk_pips": round(float(r.risk_pips), 1), "price": round(float(r.price), 3)}
        new.append({"post": r.post, "form": r.form, **row})
        if (r.post, r.form) in rep:
            official.append({"org": "N3", "name": NAME, **row, "recorded_utc": f"{now:%Y-%m-%d %H:%M}"})
    if new:
        pd.DataFrame(new)[cols].to_csv(FLOG, mode="a", header=not len(old), index=False)
    return official


def report() -> list[str]:
    """週次の見直し用: 今週の代表と、稽古の成績 (持ち場ごと)"""
    if not os.path.exists(PICK):
        return []
    p = pd.read_csv(PICK, dtype=str)
    p = p[p.week == p.week.max()]
    f = pd.read_csv(FLOG) if os.path.exists(FLOG) else pd.DataFrame(columns=["post", "R"])
    L = [f"組織3 今週の代表 ({p.week.iat[0]}〜): " + " / ".join(f"{r.post} {r.form}" for r in p[p.ok == "True"].itertuples())
         + "。稽古だけ (23年+本番でまだマイナス): " + ("・".join(p[p.ok != "True"].post) or "なし")]
    if len(f):
        L.append(f"組織3 稽古 (96の形・全部 紙の上) {len(f)}回: " + " / ".join(f"{k} {len(g)}回 平均{g.R.mean():+.2f}R" for k, g in f.groupby("post")))
    return L
