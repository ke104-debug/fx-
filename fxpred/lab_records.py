"""週末の研究所の『記録を調べる』課題 (2026-12-24)。合図・決済・AI の見通し・ニュースの記録と、封印していない23年の足から答えを出す。
課題の列 (fxpred/lab_agenda.py) から名前で呼ぶ。研究だけで、合図・通知・売買の決まりは変えない。

どの関数も R(...) を返す: done=False は『まだ答えられない』(あと何件いるかを書いて待つ)、n = 使った件数、words = 答え1行"""
import os

import numpy as np
import pandas as pd

from . import lab_tests as lt, weekend_lab as wl, zoo

J = lt.J
COST = 0.3          # 往復 pips
ORG = {"TL": "組織A", "TLB": "組織B", "MC": "組織C", "MC4": "組織C (4時間足)", "D1": "組織D", "GT": "仲値の後の売り", "GTB": "仲値までの買い", "OP": "市場の始まり"}


def R(done, words, n=0, need=0):
    return {"done": bool(done), "words": words, "n": int(n), "need": int(need)}


def wait(n, need, what):
    return R(False, f"{what}が{n}件。{need}件たまったら答えを出す", n, need)


def _csv(name):
    p = J("journal", name + ".csv")
    return pd.read_csv(p, on_bad_lines="skip", low_memory=False) if os.path.exists(p) else pd.DataFrame()


def _z(x, mu=0.0):
    x = np.asarray(x, float) - mu
    return lt._t(x)


def _luck(z):
    return "まぐれでは起きにくい差" if abs(z) >= 2.6 else ("まぐれでも時々起きる差" if abs(z) >= 1.64 else "まぐれの範囲")


def closed(org_only=True) -> pd.DataFrame:
    """決済した取引。R は手数料込み。組織Aと組織Bが同じ時に同じ向きで入ったものは1つに数える"""
    import json
    c = _csv("closed").copy()
    c["key"] = c.id.astype(str).str.split("-").str[0]
    c["t0"], c["t1"] = pd.to_datetime(c.opened, utc=True, errors="coerce"), pd.to_datetime(c.closed, utc=True, errors="coerce")
    c = c[c.risk_pips.notna() & (c.risk_pips > 0) & c.t1.notna() & ~c.result.astype(str).str.startswith("取り消し")]
    c["R"] = (c.pips - COST) / c.risk_pips
    st = json.load(open(J("config", "strategy_stats.json"), encoding="utf-8"))["stats"]
    c["mu"], c["sd"] = c.key.map(lambda k: st.get(k, {}).get("R")), c.key.map(lambda k: st.get(k, {}).get("sd") or 2.8)      # 組織C・D は幅の記録が無い。同じ決済の組織Aの幅を使う
    if org_only:
        c = c[c.key.isin(ORG)]
        c = c[~c.duplicated(["side", "opened"], keep="first")]
    return c.sort_values("t1")


def _week(now):
    return now - pd.Timedelta(days=7)


# ------------------------------------------------------------------ 1 スキャルピング (研究そのものは scalp_weekly.py。ここは結果を読むだけ)
def scalp_week(env):
    from . import scalp_weekly as sw
    tr, book, p = sw._read(sw.TRIALS), sw._read(sw.BOOK, sw.BCOLS), sw._read(sw.PAPER, sw.PCOLS)
    w = tr[tr.week >= env["week"]] if len(tr) else tr
    if not len(w):
        return R(False, "今週の計算がまだ終わっていない")
    on = book[book.status.isin(sw.ON)]
    x = p[p.id.isin(on.id)]
    pp = f"紙で動かしている{len(on)}個は合わせて{len(x)}回、平均 {x.R.mean():+.2f}R" if len(x) else f"紙で動かしている{len(on)}個は、まだ取引が無い"
    return R(True, f"新しい{int(w.R.notna().sum())}個のうち見込みありは{int((w.prospect.astype(str) == 'True').sum())}個。{pp}", len(w))


def _scalp_dim(dim, label):
    def f(env):
        from . import scalp_core as sc, scalp_weekly as sw
        t = sw._read(sw.TRIALS)
        t = t[t.build.notna() & t.check.notna()] if len(t) else t
        if len(t) < 1500:
            return wait(len(t), 1500, "試した作戦")
        sp = t.key.map(sc.parse)
        g = t.assign(v=[label(x) for x in sp]).groupby("v").agg(n=("key", "size"), b=("build", "mean"), c=("check", "mean"), plus=("check", lambda s: (s > 0).mean()))
        g = g[g.n >= 50].sort_values("b", ascending=False)         # 並べるのは作る期間の成績。確かめる期間は答え合わせ
        a, z = g.iloc[0], g.iloc[-1]
        same = "確かめる期間でも順番は同じ" if a.c > z.c else "ただし確かめる期間では逆転し、当てにならない"
        return R(True, f"一番良いのは『{g.index[0]}』で平均 {a.c:+.3f}R、悪いのは『{g.index[-1]}』で {z.c:+.3f}R。{same}"
                 + ("。一番良い形でも平均では手数料に負ける" if a.c <= 0 else ""), len(t))
    return f


def _exit_word(kind):
    def f(sp):
        from . import scalp_core as sc
        e = sc.EXITS[sp["exit"]]
        return f"損切り {e['sl']:g}ATR" if kind == "sl" else (f"最長 {e['minutes']}分" if kind == "min" else ("追いかける" if e["trail"] else ("利確を置く" if e["tp"] else "時間だけで切る")))
    return f


# ------------------------------------------------------------------ 2 合図の答え合わせ
def week_signals(env):
    c = closed(); w = c[(c.t1 >= _week(env["now"])) & c.mu.notna() & c.sd.notna()]
    if len(w) < 5:
        return R(False, f"今週決済した合図は{len(w)}回。少なすぎて比べられない", len(w), 5)
    z = float((w.R - w.mu).sum() / np.sqrt((w.sd ** 2).sum()))
    return R(True, f"決済{len(w)}回、手数料込みで平均 {w.R.mean():+.2f}R。23年の平均 {w.mu.mean():+.2f}R との差は{_luck(z)}", len(w))


def by_org(env):
    c = closed(); g = c[c.mu.notna() & c.sd.notna()].groupby("key")
    ok = {k: x for k, x in g if len(x) >= 30}
    if not ok:
        k, n = max(((k, len(x)) for k, x in g), key=lambda v: v[1], default=("", 0))
        return wait(n, 30, f"一番多い{ORG.get(k, k)}の決済")
    out = [f"{ORG[k]} {len(x)}回 {x.R.mean():+.2f}R、23年は {x.mu.iat[0]:+.2f}R、{_luck((x.R - x.mu).sum() / np.sqrt((x.sd ** 2).sum()))}" for k, x in ok.items()]
    return R(True, "。".join(out), sum(len(x) for x in ok.values()))


def fills(env):
    """本人の約定と、同じ向きの直前30分以内の合図の値段の差"""
    c, s = closed(org_only=False), _csv("signals")
    s["t"] = pd.to_datetime(s.time_utc, utc=True, errors="coerce"); s = s[s.t.notna() & s.key.isin(ORG)]
    d = []
    for r in c[c.key == "U"].itertuples():
        m = s[(s.side.astype(str).isin((str(r.side), f"{float(r.side)}"))) & (s.t <= r.t0) & (s.t >= r.t0 - pd.Timedelta(minutes=30))]
        if len(m):
            d.append(r.side * (r.entry - float(m.sort_values("t").entry.iat[-1])) * 100)
    if len(d) < 30:
        return wait(len(d), 30, "合図と結べた約定")
    d = np.asarray(d)
    return R(True, f"約定は合図の値段より平均 {d.mean():+.1f}pips 不利、真ん中は {np.median(d):+.1f}pips。{_luck(_z(d))}", len(d))


def sent_or_not(env):
    c, s = closed(), _csv("signals")
    s["t"] = pd.to_datetime(s.time_utc, utc=True, errors="coerce"); s = s[s.t.notna()]
    got = []
    for r in c.itertuples():
        m = s[(s.key == r.key) & ((s.t - r.t0).abs() <= pd.Timedelta(minutes=20))]
        got.append(str(m.sent.iloc[-1]) if len(m) else "")
    c = c.assign(sent=got); a, b = c[c.sent == "True"].R, c[c.sent == "False"].R
    if min(len(a), len(b)) < 30:
        return wait(min(len(a), len(b)), 30, "送った合図と送らなかった合図の少ない方")
    z = (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))
    return R(True, f"送った{len(a)}回は {a.mean():+.2f}R、送らなかった{len(b)}回は {b.mean():+.2f}R。{_luck(z)}", len(a) + len(b))


def delay_cost(env):
    """入るのが遅れると、23年の成績がどれだけ落ちるか (2023年まで・15分足の組織Aの形を1分足で遅らせる)"""
    ctx = env["ctx"]; d, f = ctx.bars("15分"); a = ctx.attrs("15分")
    x = np.where((d.jst_h.values >= 10) | (d.jst_h.values < 1), f["転換ライン3日+0.5日"], 0); x = np.where(a["rel"], 0, x)
    i = np.where(x != 0)[0]; i = i[i < len(d) - 2]
    m = ctx.m1.Open; t1 = d.index[i] + pd.Timedelta(minutes=15); at = d.atr.values[i]
    t = zoo.trades(d, x, wl.EXITS["損1・2Rで建値・追4"], stack=True, miss=ctx.miss); base = t.R[t.entry.dt.year >= 2016].mean()

    def px(mins):
        k = np.minimum(m.index.searchsorted(t1 + pd.Timedelta(minutes=mins)), len(m) - 1)
        return m.values[k]
    p0 = px(0); chk = np.asarray(t1.year) >= 2016
    loss = {n: float(np.nanmean((x[i] * (px(n) - p0) / at)[chk])) for n in (2, 5, 10, 15)}
    return R(True, f"組織Aの形は平均 {base:+.2f}R。入る値段は5分遅れで平均 {loss[5]:+.3f}R、10分で {loss[10]:+.3f}R、15分で {loss[15]:+.3f}R だけ不利。"
             + ("この程度なら成績はほとんど変わらない" if loss[10] < 0.03 else "遅れはそのまま損になる"), int(chk.sum()))


def dd_ok(env):
    """今の連敗・下落は、23年の成績なら起こる範囲か"""
    c = closed(); c = c[c.mu.notna() & c.sd.notna()]
    if len(c) < 30:
        return wait(len(c), 30, "決済した合図")
    e = np.r_[0, c.R.cumsum()]; dd = float((np.maximum.accumulate(e) - e).max())
    rng = np.random.default_rng(1); sim = []
    dev = ((c.R - c.R.mean()) / c.R.std()).values                    # ばらつきの形は実際の決済から、平均と幅は23年から
    for _ in range(4000):
        r = c.mu.values + c.sd.values * rng.permutation(rng.choice(dev, len(c)))
        q = np.r_[0, np.cumsum(r)]; sim.append((np.maximum.accumulate(q) - q).max())
    p = float((np.asarray(sim) >= dd).mean())
    return R(True, f"これまでの最大の下落は {dd:.1f}R。23年どおりの力なら{p:.0%}の確率でこれ以上落ちるので、" + ("想定の範囲" if p >= 0.05 else "想定より深い"), len(c))


# ------------------------------------------------------------------ 3 負けと取り逃し
def loss_week(env):
    c = closed(); w = c[(c.t1 >= _week(env["now"])) & (c.R < -0.1)]
    if not len(w):
        return R(True, "今週決済した合図に負けは無かった", 0)
    px = env["px"]()
    if not len(px) or px.index[-1] < w.t1.max():
        return R(False, "直近の値段が取れない。次の回にもう一度")
    fast, back, gave = 0, 0, 0
    for r in w.itertuples():
        a = px[(px.index > r.t0) & (px.index <= r.t1)]; b = px[(px.index > r.t1) & (px.index <= r.t1 + pd.Timedelta(hours=8))]
        rp = r.risk_pips / 100
        fast += (r.t1 - r.t0) <= pd.Timedelta(hours=1)
        gave += len(a) > 0 and (r.side * (a - r.entry)).max() >= rp
        back += len(b) > 0 and (r.side * (b - r.entry)).max() >= rp
    return R(True, f"負け{len(w)}回のうち、1時間以内の損切りが{fast}回、1R伸びてから戻されたのが{gave}回、損切りの後8時間以内に狙った向きへ1R進んだのが{back}回", len(w))


def _org_a(env, tf="5分"):
    from .lab_topics2 import _mfe, _trades_side
    ctx = env["ctx"]; d, f = ctx.bars(tf); a = ctx.attrs(tf)
    x = np.where(((d.jst_h.values >= 10) | (d.jst_h.values < 1)) & ~a["rel"], f["転換ライン3日+0.5日"], 0)
    t = _trades_side(d, x, wl.EXITS["損1・2Rで建値・追4"], ctx.miss); t["mfe"] = _mfe(d, t)
    return d, t


def loss_time(env):
    _, t = _org_a(env); c = t[t.entry.dt.year >= 2016]; lo = c[c.R < -0.1]
    m = (lo.exit - lo.entry).dt.total_seconds() / 60; w = c[c.R > 0.5]; mw = (w.exit - w.entry).dt.total_seconds() / 60
    return R(True, f"組織Aの形の負けの半分は{m.median():.0f}分以内、9割は{m.quantile(.9):.0f}分以内に決まる。大きく勝つ取引は真ん中で{mw.median():.0f}分かかる。"
             f"1R以上伸びてから負けたのは負けの{(lo.mfe >= 1).mean():.0%}", len(c))


def stop_back(env):
    """損切りの後に狙った向きへ進むか。同じ時刻に逆向きを狙った場合と比べる"""
    d, t = _org_a(env); c = t[(t.entry.dt.year >= 2016) & (t.R < -0.9)]
    H, L, O = d.High.values, d.Low.values, d.Open.values
    e = d.index.get_indexer(c.entry); x = d.index.get_indexer(c.exit - pd.Timedelta(minutes=5)); n = 96; k = (x >= 0) & (x + n < len(d)); e, x, s = e[k], x[k], c.side.values[k]
    risk = c.rk.values[k] * d.Close.values[e - 1]
    st = O[e] - s * risk                                     # 損切りの値
    go = lambda sg: np.mean([((H[i + 1:i + n].max() - p) if a > 0 else (p - L[i + 1:i + n].min())) >= 2 * r for i, p, a, r in zip(x, st, sg, risk)])
    a, b = go(s), go(-s)
    return R(True, f"損切りの後8時間で、損切りの値から元の向きへ2R進むのは{a:.0%}、反対の向きへ2R進むのは{b:.0%}。"
             + ("損切りが近すぎて振り落とされる分がある" if a - b > 0.04 else ("損切りは正しい向きに切れている" if b - a > 0.04 else "ほぼ同じで、振り落とされているとは言えない")), len(x))


def missed_why(env):
    m = _csv("missed")
    if len(m) < 30:
        return wait(len(m), 30, "取り逃した波の記録")
    sent = m.signals.astype(str).str.contains("送った")
    r = m[~sent].tl_reason.astype(str).str.split("。|\\(").str[0].str[:30].value_counts()
    pips = m[~sent].pips.abs().mean()
    return R(True, f"大きな波{len(m)}本のうち合図を送れたのは{int(sent.sum())}本。送れなかった理由の1位は『{r.index[0]}』で{int(r.iloc[0])}本。逃した波は平均{pips:.0f}pips", len(m))


def wave_scene(env):
    """大きな波の始まりに多い場面 (後から見た波なので、使える作戦かは別に試す)"""
    from .lab_topics import legs
    ctx = env["ctx"]; d, _ = ctx.bars("5分"); a = ctx.attrs("5分")
    w = legs(ctx.m1, 3.0); i = d.index.get_indexer(w.start, method="ffill"); i = i[i >= 0]
    y = a["year"]; ops = (a["h"] >= 9) | (a["h"] < 2)
    out = []
    for nm, m in (("東京", (a["h"] >= 9) & (a["h"] < 15)), ("ロンドン", (a["h"] >= 15) & (a["h"] < 21)), ("NY", (a["h"] >= 21) | (a["h"] < 2)), ("静かな相場", a["vol"] == "静か"), ("レンジ", a["regime"] == "レンジ"),
                  ("前日の値幅の外", ~a["in_prev"]), ("今日もう動いた後", a["moved"] >= 1), ("今日まだ動いていない時", a["moved"] < .5)):
        q = [m[i][per[i]].mean() / m[per & ops].mean() for per in (y <= 2015, y >= 2016)]
        out.append((min(q) if q[0] > 1 else max(q), nm, q))
    up, dn = max(out), min(out)
    return R(True, f"波の始まりに多いのは『{up[1]}』で普段の{up[2][1]:.1f}倍、少ないのは『{dn[1]}』で{dn[2][1]:.1f}倍。後から見た波なので、作戦になるかは別に試す", len(i))


# ------------------------------------------------------------------ 5 AIとニュース
def _views(env):
    q = _csv("quick_ai"); v = _csv("view_trial")
    a = pd.DataFrame({"t": pd.to_datetime(q.time_utc, utc=True, errors="coerce"), "v": pd.to_numeric(q.view30, errors="coerce"), "conf": pd.to_numeric(q.conf, errors="coerce"), "who": "Groq"})
    b = pd.DataFrame({"t": a.t, "v": pd.to_numeric(q.g_view30, errors="coerce"), "conf": pd.to_numeric(q.g_conf, errors="coerce"), "who": "Gemini"})
    c = pd.DataFrame({"t": pd.to_datetime(v.time_utc, utc=True, errors="coerce"), "v": pd.to_numeric(v.view30, errors="coerce"), "conf": pd.to_numeric(v.conf, errors="coerce"), "who": "会議を見せない試し"}) if len(v) else pd.DataFrame()
    x = pd.concat([a, b, c]).dropna(subset=["t", "v"]); x = x[x.v.abs() >= 0.3]
    return _moves(env, x, 30)


def _moves(env, x, minutes):
    from .lab_topics import _move
    px = env["px"]()
    x = x.assign(mv=[_move(px, t, minutes) for t in x.t]) if len(px) else x.assign(mv=np.nan)
    return x[x.mv.notna()]


def _hit(x):
    s = np.sign(x.v) * x.mv; s = s[s != 0]
    return len(s), float((s > 0).mean()) if len(s) else 0.0, float((np.sign(x.v) * x.mv).mean()) if len(x) else 0.0


def _bz(n, h):
    return (h - .5) / np.sqrt(.25 / max(n, 1))


def ai_dir(env):
    x = _views(env)
    if len(x) < 100:
        return wait(len(x), 100, "向きを答えた見通し")
    out = []
    for w, g in x.groupby("who"):
        n, h, m = _hit(g)
        if n >= 30:
            out.append(f"{w} {n}回で当たり{h:.0%}")
    n, h, m = _hit(x)
    return R(True, "、".join(out) + f"。全体は{h:.0%}で、当てずっぽうの50%と比べて{_luck(_bz(n, h))}。30分で平均 {m:+.1f}pips、手数料は0.3pips", n)


def ai_sure(env):
    x = _views(env); x = x[x.conf >= 0.7]
    if len(x) < 60:
        return wait(len(x), 60, "自信7割以上の見通し")
    n, h, m = _hit(x)
    return R(True, f"自信7割以上の{n}回で当たり{h:.0%}、平均 {m:+.1f}pips。{_luck(_bz(n, h))}。" + ("自信は当てにならない" if h < .55 else "自信の強い時は少し当たる"), n)


def ai_time(env):
    x = _views(env)
    if len(x) < 150:
        return wait(len(x), 150, "向きを答えた見通し")
    h = (x.t + pd.Timedelta(hours=9)).dt.hour
    x = x.assign(s=np.select([(h >= 9) & (h < 15), (h >= 15) & (h < 21)], ["東京", "ロンドン"], "NYと夜中"))
    q = {k: _hit(g) for k, g in x.groupby("s") if len(g) >= 40}
    if not q:
        return wait(int(x.s.value_counts().max()), 40, "1つの時間帯の見通し")
    k = max(q, key=lambda k: q[k][1]); n, hh, m = q[k]
    return R(True, f"一番当たるのは{k}の{hh:.0%}、{n}回。3つの時間帯から選んだことを引くと{_luck(_bz(n, hh) - .85)}", len(x))


def debate(env):
    b = _csv("debate"); x = pd.DataFrame({"t": pd.to_datetime(b.time_utc, utc=True, errors="coerce"), "v": np.where(b.winner == "買い派", 1, np.where(b.winner == "売り派", -1, 0))}).dropna()
    x = _moves(env, x[x.v != 0], 240)
    if len(x) < 100:
        return wait(len(x), 100, "4時間後まで見届けた議論")
    n, h, m = _hit(x)
    return R(True, f"議論の勝ち側は4時間後に{h:.0%}当たり、平均 {m:+.1f}pips、{n}回。{_luck(_bz(n, h) / 1.5)}", n)      # 4時間の重なりの分だけ割り引く


def news_dir(env):
    a = _csv("news_alerts"); t = pd.to_datetime(a.headline_utc, utc=True, errors="coerce")
    x = pd.DataFrame({"t": t, "v": pd.to_numeric(a.effect, errors="coerce"), "imp": pd.to_numeric(a.importance, errors="coerce"), "topic": a.topic}).dropna(subset=["t", "v"])
    x = x[(x.v != 0) & (x.imp >= 3)].sort_values("t")
    x = x[~x.duplicated("topic") | (x.groupby("topic").t.diff() > pd.Timedelta(hours=1))]       # 同じ話の続報は1時間に1つ
    x = _moves(env, x, 60)
    if len(x) < 80:
        return wait(len(x), 80, "向きの付いた大事なニュース")
    n, h, m = _hit(x)
    return R(True, f"一番大事としたニュース{n}本で、付けた向きに1時間後に動いていたのは{h:.0%}、平均 {m:+.1f}pips。{_luck(_bz(n, h))}", n)


def news_size(env):
    a = _csv("news_alerts"); x = pd.DataFrame({"t": pd.to_datetime(a.headline_utc, utc=True, errors="coerce"), "v": pd.to_numeric(a.importance, errors="coerce")}).dropna()
    x = _moves(env, x, 15)
    if len(x) < 300:
        return wait(len(x), 300, "15分後まで見届けたニュース")
    g = x.assign(a=x.mv.abs()).groupby("v").a.agg(["size", "median"]); g = g[g["size"] >= 30]
    c = x.v.corr(x.mv.abs(), method="spearman")
    return R(True, "15分の動きの真ん中は " + "、".join(f"重要度{int(k)}で{r['median']:.1f}pips" for k, r in g.iterrows()) + "。" +
             ("重要度は動きの大きさを表していない" if c < 0.1 else "重要度が高いほど大きく動く"), len(x))


def news_late(env):
    a = _csv("news_alerts"); d = (pd.to_datetime(a.time_utc, utc=True, errors="coerce") - pd.to_datetime(a.headline_utc, utc=True, errors="coerce")).dt.total_seconds() / 60
    x = pd.DataFrame({"s": a.source, "d": d}).dropna(); x = x[(x.d >= 0) & (x.d <= 180)]
    g = x.groupby("s").d.agg(["size", "median"]); g = g[g["size"] >= 15].sort_values("median")
    if len(g) < 3:
        return wait(len(x), 300, "時刻の分かるニュース")
    return R(True, f"記録までの遅れは真ん中で{x.d.median():.0f}分。一番速いのは{g.index[0]}の{g['median'].iloc[0]:.0f}分、遅いのは{g.index[-1]}の{g['median'].iloc[-1]:.0f}分", len(x))


def forecast(env):
    f = _csv("daily_forecast"); px = env["px"]()
    if not len(px):
        return R(False, "直近の値段が取れない。次の回にもう一度")
    k = []
    for r in f.itertuples():
        t = pd.Timestamp(r.time_utc, tz="UTC"); w = px[(px.index > t) & (px.index <= t + pd.Timedelta(hours=24))]
        if len(w) > 100 and px.index[-1] >= t + pd.Timedelta(hours=24) and pd.notna(r.support) and pd.notna(r.resistance):
            k.append((w.min() >= r.exp_low and w.max() <= r.exp_high, w.min() <= r.support, w.min() <= r.support and w.iloc[-1] > r.support, w.max() >= r.resistance, w.max() >= r.resistance and w.iloc[-1] < r.resistance))
    if len(k) < 30:
        return wait(len(k), 30, "答え合わせのできる朝の予想")
    k = np.asarray(k, float); hit, held = k[:, 1].sum() + k[:, 3].sum(), k[:, 2].sum() + k[:, 4].sum()
    return R(True, f"予想した値幅に1日収まったのは{k[:, 0].mean():.0%}。支持線か抵抗線まで来た{hit:.0f}回のうち、守られたのは{held / max(hit, 1):.0%}", len(k))


FUNCS = {"scalp_week": scalp_week, "scalp_sess": _scalp_dim("sess", lambda s: s["sess"]), "scalp_stop": _scalp_dim("exit", _exit_word("sl")), "scalp_hold": _scalp_dim("exit", _exit_word("min")),
         "scalp_out": _scalp_dim("exit", _exit_word("kind")), "scalp_tf": _scalp_dim("tf", lambda s: s["tf"] + "足"),
         **{f.__name__: f for f in (week_signals, by_org, fills, sent_or_not, delay_cost, dd_ok, loss_week, loss_time, stop_back, missed_why, wave_scene, ai_dir, ai_sure, ai_time, debate, news_dir,
                                    news_size, news_late, forecast)}}
