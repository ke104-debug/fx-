"""週末の研究所のお題 (2026-12-11 利用者の指示で追加。お題の一覧は config/lab_topics.json)。
週末の研究所 (weekend_lab.py) の最後に動き、結果を reports/lab_topics.md と journal/lab_topics.csv に残す。通知・売買の決まりは変えない。

決まり (CLAUDE.md):
- 23年の検証は 作る期間 (〜2015) と 確かめる期間 (2016〜) に分け、勝率を両方出す。手数料込み (zoo.trades と同じ)
- 相場の分け方 (相場環境) は、その足が閉じた時点までの値だけで決める (1時間足で計算し、閉じた後の足にだけ付ける)。
  分け方の境目も作る期間だけで決める (確かめる期間の値を使わない)
- 後から見た分析 (お題9) は見つけるためだけに使い、見つけた考えは23年で確かめるまで採用しない
- 新しいテクニカル (お題7) は、見つかっても通知しない。見つけた日より後の相場で『紙の上の記録』だけを続ける (journal/new_ta.csv)
"""
import json
import os
import time

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
J = lambda *p: os.path.join(ROOT, *p)
TOPICS = J("config", "lab_topics.json")
CSV = J("journal", "lab_topics.csv")
NEW_TA = J("journal", "new_ta.csv")
NEW_TA_LIVE = J("journal", "new_ta_paper.csv")
REPORT = J("reports", "lab_topics.md")
VER = 2                 # 23年の計算 (お題1・7・8) の中身を変えたら上げる。同じ版は計算し直さない
EXIT_MAIN = "損1・2Rで建値・追4"      # 本番 (組織A〜D) と同じ決済
EXIT_WIN = "損1・利1"                 # 勝率を見る形 (利確を近く)
REGIMES = ["上昇トレンド", "下降トレンド", "レンジ"]


def _now():
    return pd.Timestamp.now(tz="UTC")


def _rd(x, k=3):
    try:
        return None if x is None or not np.isfinite(x) else round(float(x), k)
    except Exception:
        return None


def _save_rows(rows):
    if not rows:
        return
    from . import jlog
    jlog.append(CSV, rows) if os.path.exists(CSV) else pd.DataFrame(rows).to_csv(CSV, index=False)


def _done(topic) -> bool:
    """この版の23年の計算が済んでいるか"""
    if not os.path.exists(CSV):
        return False
    d = pd.read_csv(CSV)
    return bool(((d.topic == topic) & (pd.to_numeric(d.get("ver"), errors="coerce") == VER)).any())


# ------------------------------------------------------------------ 値段 (23年の1分足 + 直近は Yahoo)
def recent_prices(interval="5m", rng="60d") -> pd.DataFrame:
    from .quick import chart
    try:
        r = chart(interval, rng)
        q = r["indicators"]["quote"][0]
        x = pd.DataFrame({"Open": q["open"], "High": q["high"], "Low": q["low"], "Close": q["close"]},
                         index=pd.to_datetime(r["timestamp"], unit="s", utc=True)).dropna()
        return x[~x.index.duplicated()].sort_index()
    except Exception as e:
        print("(お題) 直近の値段を取れませんでした:", e)
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])


def price_series(m1: pd.DataFrame) -> pd.Series:
    """答え合わせ用の終値 (1分足が無い直近は5分足・1分足で補う)"""
    parts = [m1.Close[m1.index >= _now() - pd.Timedelta(days=120)]] if len(m1) else []
    for iv, rg in (("5m", "60d"), ("1m", "7d")):
        x = recent_prices(iv, rg)
        if len(x):
            parts.append(x.Close)
    s = pd.concat(parts).sort_index() if parts else pd.Series(dtype=float)
    return s[~s.index.duplicated(keep="last")]


def _px(s: pd.Series, t, tol="20min"):
    """t の時点の値段 (t より前で一番近いもの。tol より古ければ無し)"""
    if not len(s):
        return np.nan
    i = s.index.searchsorted(t, side="right") - 1
    if i < 0 or t - s.index[i] > pd.Timedelta(tol):
        return np.nan
    return float(s.iat[i])


def _move(s, t0, minutes):
    a, b = _px(s, t0), _px(s, t0 + pd.Timedelta(minutes=minutes))
    return (b - a) * 100 if np.isfinite(a) and np.isfinite(b) and t0 + pd.Timedelta(minutes=minutes) <= s.index[-1] else np.nan


# ------------------------------------------------------------------ 相場の分け方 (その時点までの値だけ)
def regimes(d: pd.DataFrame, er_hi: float | None = None) -> pd.DataFrame:
    """5分足 d の各足に、閉じた1時間足で決めた相場 (上昇/下降トレンド・レンジ) と荒さ (高/低) を付ける。
    流れの強さ = 3日 (72本) の効率 (動いた幅 / 道のり)。境目は作る期間 (〜2015) の3等分の値"""
    h = d[["Close"]].resample("1h", label="left", closed="left").last().dropna()
    c = h.Close
    er = (c - c.shift(72)).abs() / c.diff().abs().rolling(72).sum()
    dirn = np.sign(c - c.shift(72))
    tr = d.atr.resample("1h", label="left", closed="left").last().reindex(h.index)
    vol = tr / tr.rolling(24 * 60, min_periods=24 * 20).median()        # 直近60日の中ほどと比べた荒さ
    b = h.index.year <= 2015
    hi = float(er_hi) if er_hi is not None else float(er[b].quantile(2 / 3))     # 直近だけの足では、23年で決めた境目を渡す
    lab = np.where(er >= hi, np.where(dirn > 0, "上昇トレンド", "下降トレンド"), "レンジ")
    lab = np.where(er.isna(), "", lab)
    v = np.where(vol.isna(), "", np.where(vol >= 1.0, "荒い", "静か"))
    r = pd.DataFrame({"regime": lab, "vol": v}, index=h.index + pd.Timedelta(hours=1))   # 1時間足が閉じた後から使う
    r = r.reindex(d.index, method="ffill")
    r.attrs["er_hi"] = hi
    return r


def _grp_stats(t: pd.DataFrame) -> dict:
    y = t.entry.dt.year
    b, c = t.R[y <= 2015], t.R[y >= 2016]
    win = lambda x: _rd((x > 0.05).mean()) if len(x) else None
    return {"n": len(t), "R": _rd(t.R.mean(), 4), "win": win(t.R), "build": _rd(b.mean(), 4) if len(b) else None,
            "check": _rd(c.mean(), 4) if len(c) else None, "win_build": win(b), "win_check": win(c)}


# ------------------------------------------------------------------ お題1・8: 相場ごとに相性のいいテクニカル / 相場ごとの勝ち方
def topic1(cache, m1, miss, budget_s=1500) -> list[dict]:
    from . import weekend_lab as wl, zoo
    d, fams = cache["5min"]
    rg = regimes(d)
    flow = d.flow.values
    rows, t0 = [], time.time()
    now = f"{_now():%Y-%m-%d %H:%M}"
    for fam in fams:
        if time.time() - t0 > budget_s:
            print("(お題1) 時間切れ。残りは次の回"); break
        s = np.sign(np.nan_to_num(np.asarray(fams[fam], float))).astype(int)
        for exn in (EXIT_MAIN, EXIT_WIN):
            t = zoo.trades(d, s, wl.EXITS[exn], miss=miss)
            if len(t) < 30:
                continue
            ix = d.index.get_indexer(t.entry) - 1      # zoo.trades は合図の次の足で入る。合図の足の状態を使う (2026-12-12 修正: 前は入った足で、向きがずれていた)
            t["regime"] = rg.regime.values[ix]; t["vol"] = rg.vol.values[ix]
            # 流れ (3日+半日) と同じ向きか (流れに付く / 逆らう)
            t["with"] = np.where(s[ix] == flow[ix], "流れに付く", np.where(flow[ix] == 0, "流れ無し", "流れに逆らう"))
            t = t[t.regime != ""]
            for (r, v), g in t.groupby(["regime", "vol"]):
                if len(g) < 30:
                    continue
                for w, gg in [("全部", g)] + list(g.groupby("with")):
                    if len(gg) < 30:
                        continue
                    rows.append({"time_utc": now, "topic": 1, "ver": VER, "item": fam, "exit": exn, "regime": r, "vol": v, "flow_dir": w,
                                 **_grp_stats(gg)})
    _save_rows(rows)
    return rows


def _t1_table() -> pd.DataFrame:
    if not os.path.exists(CSV):
        return pd.DataFrame()
    d = pd.read_csv(CSV)
    d = d[(d.topic == 1) & (pd.to_numeric(d.ver, errors="coerce") == VER)]
    return d[d.time_utc == d.time_utc.max()] if len(d) else d


def report1(d: pd.DataFrame) -> list[str]:
    L = ["## お題1: 相場ごとに相性のいいテクニカル", "",
         "相場 = 3日の流れの強さ (上位1/3 = トレンド) × 荒さ (60日の中ほどより上 = 荒い)。両方の期間 (作る〜2015・確かめる2016〜) で手数料込みプラス、"
         "1つの相場で年20回以上 (23年で460回以上) のものだけ。並びは確かめる期間の平均R", ""]
    if not len(d):
        return L + ["(まだ計算していない)", ""]
    g = d[(d["flow_dir"] == "全部") & (d.n >= 460) & (d.build > 0) & (d.check > 0)]
    for r in REGIMES:
        for v in ("荒い", "静か"):
            x = g[(g.regime == r) & (g.vol == v)].sort_values("check", ascending=False).head(5)
            L.append(f"**{r}・{v}**: " + ("、".join(f"{a.item} ({a.exit}) 確かめ {a.check:+.3f}R 勝率 {a.win_build:.0%}/{a.win_check:.0%} {a.n}回"
                                                 for a in x.itertuples()) or "両方プラスのものは無し"))
    # 相場によって成績が逆になるもの (相性がはっきりしているもの)
    a = d[(d["flow_dir"] == "全部") & (d.exit == EXIT_MAIN) & (d.n >= 200)]
    pv = a.pivot_table(index="item", columns="regime", values="check", aggfunc="mean")
    if len(pv) and set(REGIMES) <= set(pv.columns):
        pv["差"] = pv[["上昇トレンド", "下降トレンド"]].mean(axis=1) - pv["レンジ"]
        L += ["", "トレンドとレンジで成績の差が大きいもの (確かめる期間・本番の決済。+ はトレンドで良い):"]
        for nm, r in pv.sort_values("差").iloc[np.r_[0:3, -3:0]].iterrows():
            L.append(f"- {nm}: トレンド {np.nanmean([r['上昇トレンド'], r['下降トレンド']]):+.3f}R / レンジ {r['レンジ']:+.3f}R")
    return L + [""]


def report8(d: pd.DataFrame) -> list[str]:
    L = ["## お題8: それぞれの相場での勝ち方", "",
         "お題1の結果を『入り方の型 (流れに付く・抜けに付く・逆張り) × 3日+半日の流れに付くか逆らうか』でまとめた。"
         "本番の決済 (損1・2Rで建値・追4) と勝率を見る決済 (損1・利1)。平均は回数で重みづけ (23年・手数料込み)。5種類以上のテクニカルがある組だけ", ""]
    if not len(d):
        return L + ["(まだ計算していない)", ""]
    def kind(nm):
        if any(k in nm for k in ("逆張り", "跳ね返る", "押し目", "抜け戻り")):
            return "逆張り"
        if any(k in nm for k in ("ブレイク", "抜け", "抜ける", "スクイーズ", "大きな足")):
            return "抜けに付く"
        return "流れに付く"
    x = d[d["flow_dir"].isin(["流れに付く", "流れに逆らう"])].copy()
    x["型"] = x.item.map(kind)
    for c in ("build", "check", "win_check"):
        x[c + "_w"] = x[c] * x.n
    for r in REGIMES:
        for v in ("荒い", "静か"):
            g = x[(x.regime == r) & (x.vol == v)]
            if not len(g):
                continue
            ag = g.groupby(["型", "flow_dir", "exit"]).agg(n=("n", "sum"), k=("item", "nunique"), b=("build_w", "sum"), c=("check_w", "sum"), w=("win_check_w", "sum"))
            ag = ag[ag.k >= 5]
            ag["作る"], ag["確かめ"], ag["勝率"] = ag.b / ag.n, ag.c / ag.n, ag.w / ag.n
            good = ag[(ag.作る > 0) & (ag.確かめ > 0)].sort_values("確かめ", ascending=False)
            best = ag.sort_values("確かめ", ascending=False).head(1)
            txt = "、".join(f"{k[0]}・{k[1]}・{k[2]} 作る {b.作る:+.3f} / 確かめ {b.確かめ:+.3f}R 勝率 {b.勝率:.0%} ({int(b.n)}回)" for k, b in good.head(2).iterrows())
            if not txt and len(best):
                k, b = next(best.iterrows())
                txt = f"両方プラスの型は無し (一番ましなのは {k[0]}・{k[1]}・{k[2]} 確かめ {b.確かめ:+.3f}R)"
            L.append(f"**{r}・{v}**: {txt}")
    return L + ["", "型ごとの平均は弱い形も混ざるので低く出る。個別の強い形はお題1を見る", ""]


# ------------------------------------------------------------------ お題7: 新しいテクニカルを作って確かめる (見つかっても記録だけ)
def new_indicators(d: pd.DataFrame, fams: dict) -> dict:
    """既存のテクニカルを手本にした新しい形。どれもその足が閉じた時点までの値だけを使う"""
    c, hi, lo, a = d.Close, d.High, d.Low, d.atr
    out = {}
    # 1. 2つの合図の重なり: A が出た時、B が直前6本以内に同じ向きで出ていた (確認つき)
    names = ["MACDの0越え", "転換線を抜ける", "ブレイク20本", "RSI押し目", "スクイーズ抜け", "大台00・50を抜ける", "始まりの30分の勢い", "平均クロス10/50"]
    sig = {k: np.sign(np.nan_to_num(np.asarray(fams[k], float))) for k in names if k in fams}
    for ka in sig:
        for kb in sig:
            if ka == kb:
                continue
            b = pd.Series(sig[kb], index=d.index)
            recent_up = (b.shift(1) > 0).rolling(6).max().fillna(0).values > 0
            recent_dn = (b.shift(1) < 0).rolling(6).max().fillna(0).values > 0
            s = sig[ka]
            out[f"新: {ka} (直前に {kb})"] = np.where((s > 0) & recent_up, 1, np.where((s < 0) & recent_dn, -1, 0))
    # 2. 流れの効率が上がり始めた時の向き (効率の加速)
    er = (c - c.shift(48)).abs() / c.diff().abs().rolling(48).sum()
    acc = (er > 0.4) & (er.shift(1) <= 0.4)
    out["新: 効率の加速 (4時間)"] = np.where(acc, np.sign(c - c.shift(48)), 0)
    # 3. ATR で割った勢いの偏り (z) が大きく戻った時の逆張り
    z = (c - c.ewm(span=48).mean()) / a
    out["新: 平均からの離れ3ATRの戻り"] = np.where((z.shift(1) > 3) & (z < 3), -1, np.where((z.shift(1) < -3) & (z > -3), 1, 0))
    # 4. 平均足 (ローソクの平均) の色が3本続いた後の転換
    ho = ((d.Open + c) / 2).shift(1).ewm(alpha=0.5).mean()
    hc = (d.Open + hi + lo + c) / 4
    col = np.sign(hc - ho)
    run3 = (col.shift(1) == col.shift(2)) & (col.shift(2) == col.shift(3))
    out["新: 平均足の転換 (3本の後)"] = np.where(run3 & (col != col.shift(1)), col, 0)
    # 5. 値幅の縮み (ATRが60本の最小) の後、1ATRを超える足の向き
    sq = a.shift(1) <= a.shift(1).rolling(60).min() * 1.0001
    big = (c - d.Open).abs() > a
    out["新: 縮みの後の大きな足"] = np.where(sq.rolling(6).max().fillna(0).astype(bool) & big, np.sign(c - d.Open), 0)
    return {k: np.nan_to_num(np.asarray(v, float)).astype(int) for k, v in out.items()}


def topic7(cache, m1, miss, budget_s=1500) -> list[dict]:
    from . import weekend_lab as wl
    d, fams = cache["5min"]
    new = new_indicators(d, fams)
    fams.update(new)                       # 研究所の evaluate で同じ物差し (適当に入る場合との比較つき) で確かめる
    rows, found, t0 = [], [], time.time()
    now = f"{_now():%Y-%m-%d %H:%M}"
    for nm in new:
        if time.time() - t0 > budget_s:
            print("(お題7) 時間切れ"); break
        for exn in (EXIT_MAIN, EXIT_WIN):
            for flt in ("なし", "流れ3日+半日"):
                combo = {"種類": nm, "時間足": "5min", "時間帯": "運用時間 (日本時間10時〜翌1時)", "絞り込み": flt, "決済": exn}
                try:
                    st = wl.evaluate(combo, cache, m1, miss) or {}
                except Exception as e:
                    st = {"note": f"エラー {type(e).__name__}"}
                if "R" not in st:
                    continue
                r = {"time_utc": now, "topic": 7, "ver": VER, "item": nm, "exit": exn, "regime": "", "vol": "", "flow_dir": flt,
                     "n": int(st["n_year"] * 23), "R": st["R"], "win": st["win"], "build": st["build"], "check": st["check"],
                     "win_build": st["win_build"], "win_check": st["win_check"], "random_R": st.get("random_R"), "t_check": st.get("t_check"),
                     "candidate": st.get("candidate")}
                rows.append(r)
                if st.get("candidate"):
                    found.append(r)
    _save_rows(rows)
    if found:
        old = pd.read_csv(NEW_TA) if os.path.exists(NEW_TA) else pd.DataFrame(columns=["key"])
        have = set(old.key) if len(old) else set()
        add = [{"found_utc": now, "key": f"{r['item']}|{r['exit']}|{r['flow_dir']}", "item": r["item"], "exit": r["exit"], "filter": r["flow_dir"],
                "check_R": r["check"], "win_check": r["win_check"], "random_R": r["random_R"], "status": "記録だけ (通知しない)"}
               for r in found if f"{r['item']}|{r['exit']}|{r['flow_dir']}" not in have]
        if add:
            pd.concat([old, pd.DataFrame(add)]).to_csv(NEW_TA, index=False)
    return rows


def paper_new_ta(miss) -> list[dict]:
    """見つけた新しいテクニカルを、見つけた日より後の相場 (直近60日の5分足) で紙の上だけ動かして記録する"""
    if not os.path.exists(NEW_TA):
        return []
    from . import weekend_lab as wl, zoo
    lst = pd.read_csv(NEW_TA)
    x = recent_prices("5m", "60d")
    if len(x) < 2000 or not len(lst):
        return []
    try:
        d, fams = wl._bars(x, "5min")
    except Exception as e:
        print("(お題7 紙の上) 足を作れない:", e); return []
    new = new_indicators(d, fams)
    out = []
    for r in lst.itertuples():
        if r.item in new:
            sg = new[r.item]
        else:
            try:     # お題10 で見つけた課題 (相場で絞る・重なり)
                eh = getattr(r, "er_hi", None)
                sg = task_signal(r.key, d, fams, None if eh is None or not np.isfinite(eh) else float(eh))
            except Exception as e:
                print("(紙の上) 作れない:", r.key, e); sg = None
            if sg is None:
                continue
        s = wl._apply(d, sg, "運用時間 (日本時間10時〜翌1時)", r.filter)
        t = zoo.trades(d, s, wl.EXITS[r.exit])
        t = t[t.entry > pd.Timestamp(r.found_utc, tz="UTC")]
        out.append({"time_utc": f"{_now():%Y-%m-%d %H:%M}", "key": r.key, "n": len(t), "R": _rd(t.R.sum(), 3) if len(t) else 0.0,
                    "win": _rd((t.R > 0.05).mean()) if len(t) else None})
    if out:
        from . import jlog
        jlog.append(NEW_TA_LIVE, out) if os.path.exists(NEW_TA_LIVE) else pd.DataFrame(out).to_csv(NEW_TA_LIVE, index=False)
    return out


def report7() -> list[str]:
    L = ["## お題7: 新しいテクニカルを作って確かめる (見つかっても記録だけ・通知しない)", "",
         "既存の合図の重なり (A が出た時、直前6本に B も同じ向き) と、5つの新しい形を23年の5分足で確かめた。"
         "合格 = 研究所の候補と同じ物差し (fxpred/weekend_lab.py の evaluate。2026-12-13 から偶然の当たりの見分けつき: 同じ期間の適当に入る200回より良く、多重検定 FDR 10% の合格線を越える)", ""]
    if os.path.exists(CSV):
        d = pd.read_csv(CSV)
        d = d[(d.topic == 7) & (pd.to_numeric(d.ver, errors="coerce") == VER)]
        if len(d):
            d = d[d.time_utc == d.time_utc.max()]
            L.append(f"確かめた数 {len(d)}。両方プラス {int(((d.build > 0) & (d.check > 0)).sum())}。合格 {int(d.candidate.fillna(False).astype(bool).sum())}")
            for r in d.sort_values("check", ascending=False).head(6).itertuples():
                L.append(f"- {r.item} ({r.exit}・{r.flow_dir}) 作る {r.build:+.3f} / 確かめ {r.check:+.3f}R "
                         f"勝率 {r.win_build:.0%}/{r.win_check:.0%} 適当 {r.random_R:+.3f} {'★合格' if str(r.candidate) == 'True' else ''}")
    if os.path.exists(NEW_TA):
        n = pd.read_csv(NEW_TA)
        L += ["", f"見つかったもの (紙の上で記録中・通知しない): {len(n)}個"]
        L += [f"- {r.key.replace('|', ' / ')}: 確かめ {r.check_R:+.3f}R 勝率 {r.win_check:.0%} (適当に入ると {r.random_R:+.3f}R)・{r.found_utc} に発見" for r in n.itertuples()]
    if os.path.exists(NEW_TA_LIVE):
        p = pd.read_csv(NEW_TA_LIVE)
        p = p[p.time_utc == p.time_utc.max()]
        for r in p.itertuples():
            L.append(f"- 見つけた後の紙の上: {r.key} {r.n}回 合計 {r.R:+.2f}R")
    return L + [""]


# ------------------------------------------------------------------ お題2: AIの判断精度
def topic2(px: pd.Series) -> tuple[list[dict], list[str]]:
    rows, L = [], ["## お題2: AIの判断精度", "", "AI が向きを言った時、その後の値動きが同じ向きだった割合 (手数料は引かない。50% が当てずっぽう)", ""]
    now = f"{_now():%Y-%m-%d %H:%M}"

    def add(name, t, side, minutes):
        mv = np.array([_move(px, a, minutes) for a in t])
        ok = np.isfinite(mv) & (side != 0)
        if ok.sum() == 0:
            L.append(f"- {name}: 答え合わせできる回が無い"); return
        hit = float((np.sign(mv[ok]) == side[ok]).mean())
        avg = float(np.mean(mv[ok] * side[ok]))
        rows.append({"time_utc": now, "topic": 2, "item": name, "n": int(ok.sum()), "win": _rd(hit), "R": _rd(avg, 2)})
        L.append(f"- {name}: {int(ok.sum())}回 当たり {hit:.0%} 平均 {avg:+.1f} pips (向きの側から見た動き)"
                 + (" ※30回未満は偶然の可能性が高い" if ok.sum() < 30 else ""))

    try:
        q = pd.read_csv(J("journal", "quick_ai.csv"))
        t = pd.to_datetime(q.time_utc, utc=True)
        for col, nm in (("view30", "30分の見通し (Groq)"), ("g_view30", "30分の見通し (Gemini)")):
            v = pd.to_numeric(q.get(col), errors="coerce")
            m = v.abs() >= 0.3
            add(nm + " |強さ|≥0.3", t[m].tolist(), np.sign(v[m].values), 30)
    except Exception as e:
        L.append(f"- 30分の見通し: 読めない ({e})")
    try:
        b = pd.read_csv(J("journal", "debate.csv"))
        side = np.where(b.winner == "買い派", 1, np.where(b.winner == "売り派", -1, 0))
        add("買い派・売り派の議論の勝ち側 (4時間後)", pd.to_datetime(b.time_utc, utc=True).tolist(), side, 240)
    except Exception as e:
        L.append(f"- 議論: 読めない ({e})")
    try:
        f = pd.read_csv(J("journal", "daily_forecast.csv"))
        side = np.where(f.verdict.astype(str).str.contains("買い"), 1, np.where(f.verdict.astype(str).str.contains("売り"), -1, 0))
        add("朝の予想 (24時間後)", pd.to_datetime(f.time_utc, utc=True).tolist(), side, 1440)
    except Exception as e:
        L.append(f"- 朝の予想: 読めない ({e})")
    try:
        g = pd.read_csv(J("journal", "diagnoses.csv"))
        side = np.where(g.verdict == "BUY", 1, np.where(g.verdict == "SELL", -1, 0))
        add("Claude の診断 (4時間後)", pd.to_datetime(g.time, utc=True, format="mixed").tolist(), side, 240)
    except Exception as e:
        L.append(f"- 診断: 読めない ({e})")
    try:
        c = pd.read_csv(J("journal", "council.csv"))
        add("相談役が通した合図の向き (4時間後)", pd.to_datetime(c.time_utc, utc=True).tolist(), np.sign(pd.to_numeric(c.side, errors="coerce").fillna(0).values), 240)
    except Exception:
        pass
    _save_rows(rows)
    return rows, L + [""]


# ------------------------------------------------------------------ お題3・5: ニュースの影響 / ニュースを取る速さ
def topic3(px: pd.Series) -> tuple[list[dict], list[str]]:
    rows, now = [], f"{_now():%Y-%m-%d %H:%M}"
    L = ["## お題3: ニュースがチャートに与える影響", "",
         "速報の見出しの時刻からの動き。『ふだん』= 同じ時刻帯に何も無い時の15分の動きの大きさ (平均の絶対値)。向きの当たり = AI が付けた影響 (+ドル高) と同じ向きに動いた割合", ""]
    try:
        n = pd.read_csv(J("journal", "news_alerts.csv"))
    except Exception as e:
        return rows, L + [f"(読めない {e})", ""]
    n["t"] = pd.to_datetime(n.headline_utc.fillna(n.time_utc), utc=True, errors="coerce")
    n = n.dropna(subset=["t"])
    n["m15"] = [_move(px, t, 15) for t in n.t]
    n["m60"] = [_move(px, t, 60) for t in n.t]
    base = px.resample("15min").last().diff().abs().mul(100)
    bh = base.groupby(base.index.hour).mean()
    n["base"] = n.t.dt.hour.map(bh)
    n["eff"] = np.sign(pd.to_numeric(n.effect, errors="coerce").fillna(0))
    for key, g in [("全部", n)] + [(f"重要度{int(k)}", g) for k, g in n.groupby(pd.to_numeric(n.importance, errors="coerce"))] + \
                  [(f"話題: {k}", g) for k, g in n.groupby("topic") if len(g) >= 10]:
        g = g.dropna(subset=["m15"])
        if len(g) < 5:
            continue
        dirn = g[g.eff != 0]
        hit = float((np.sign(dirn.m60) == dirn.eff).mean()) if len(dirn.dropna(subset=["m60"])) else np.nan
        ratio = float(g.m15.abs().mean() / g.base.mean()) if g.base.mean() > 0 else np.nan
        rows.append({"time_utc": now, "topic": 3, "item": key, "n": len(g), "R": _rd(ratio, 2), "win": _rd(hit)})
        L.append(f"- {key}: {len(g)}本 15分の動き {g.m15.abs().mean():.1f} pips (ふだんの {ratio:.1f}倍) / 60分 {g.m60.abs().mean():.1f} pips / 向きの当たり "
                 + (f"{hit:.0%} ({len(dirn)}本)" if np.isfinite(hit) else "向きの付いた見出し無し"))
    try:
        e = pd.read_csv(J("journal", "events.csv"))
        e = e.dropna(subset=["surprise_x", "move15_pips"])
        if len(e) >= 5:
            cr = float(np.corrcoef(e.surprise_x, e.move15_pips)[0, 1])
            L.append(f"- 経済指標: {len(e)}回。予想との差と15分の動きの相関 {cr:+.2f} (1に近いほど予想を上回るとドル高)")
    except Exception:
        pass
    _save_rows(rows)
    return rows, L + [""]


def topic5() -> tuple[list[dict], list[str]]:
    rows, now = [], f"{_now():%Y-%m-%d %H:%M}"
    L = ["## お題5: ニュースを取る速さの改善案", "", "遅れ = 見出しの時刻 → システムが記録した時刻", ""]
    try:
        n = pd.read_csv(J("journal", "news_alerts.csv"))
        n["lag"] = (pd.to_datetime(n.time_utc, utc=True, errors="coerce") - pd.to_datetime(n.headline_utc, utc=True, errors="coerce")).dt.total_seconds() / 60
        n = n[n.lag.between(-5, 24 * 60)]
    except Exception as e:
        return rows, L + [f"(読めない {e})", ""]
    L.append(f"全体: {len(n)}本 中央 {n.lag.median():.0f}分 / 遅い1割 {n.lag.quantile(.9):.0f}分 / 10分より遅い {float((n.lag > 10).mean()):.0%}")
    rows.append({"time_utc": now, "topic": 5, "item": "全体", "n": len(n), "R": _rd(n.lag.median(), 1), "win": _rd((n.lag <= 10).mean())})
    by = n.groupby("source").lag.agg(["count", "median", lambda s: s.quantile(.9)]).rename(columns={"<lambda_0>": "p90"})
    by = by[by["count"] >= 5].sort_values("median")
    for s, r in by.iterrows():
        L.append(f"- {s}: {int(r['count'])}本 中央 {r['median']:.0f}分 / 遅い1割 {r['p90']:.0f}分")
        rows.append({"time_utc": now, "topic": 5, "item": f"出どころ: {s}", "n": int(r["count"]), "R": _rd(r["median"], 1)})
    hi = n[pd.to_numeric(n.importance, errors="coerce") >= 3]
    if len(hi):
        L.append(f"重要度3だけ: {len(hi)}本 中央 {hi.lag.median():.0f}分")
    _save_rows(rows)
    L += ["", "改善案 (数字から機械的に出したもの。実行は利用者に相談してから):"]
    if len(by):
        fast, slow = by.index[0], by.index[-1]
        L.append(f"- 一番速い出どころは {fast} (中央 {by['median'].iat[0]:.0f}分)。重要度の高い話題はここを先に読む順番にする")
        if by["median"].iat[-1] > 3 * max(by["median"].iat[0], 1):
            L.append(f"- {slow} は {by['median'].iat[-1]:.0f}分遅い。速報の判定には使わず、確認用に回す")
    if n.lag.median() > 5:
        L.append("- 中央が5分より遅い: 読みに行く間隔 (今は監視の回ごと) が遅れの大半。速報だけ1〜2分ごとに見る小さな見張りを分ける案")
    return rows, L + [""]


# ------------------------------------------------------------------ お題4: 相場環境の分析の精度
def topic4(px: pd.Series) -> tuple[list[dict], list[str]]:
    rows, now = [], f"{_now():%Y-%m-%d %H:%M}"
    L = ["## お題4: 相場環境の分析がどれだけうまくいっているか", ""]
    try:
        f = pd.read_csv(J("journal", "daily_forecast.csv"))
    except Exception as e:
        return rows, L + [f"(読めない {e})", ""]
    out = []
    for r in f.itertuples():
        t0 = pd.Timestamp(r.time_utc, tz="UTC")
        w = px[(px.index > t0) & (px.index <= t0 + pd.Timedelta(hours=24))]
        if len(w) < 50 or t0 + pd.Timedelta(hours=24) > px.index[-1]:
            continue
        hi, lo = float(w.max()), float(w.min())
        path = float(w.diff().abs().sum())
        er = abs(float(w.iat[-1]) - float(w.iat[0])) / path if path > 0 else 0
        out.append({"regime": r.regime, "in_range": lo >= r.exp_low - 0.05 and hi <= r.exp_high + 0.05,
                    "hit_hi": hi >= r.exp_high, "hit_lo": lo <= r.exp_low, "width_err": (hi - lo) - (r.exp_high - r.exp_low), "er": er,
                    "sup_hold": lo >= r.support - 0.05, "res_hold": hi <= r.resistance + 0.05})
    o = pd.DataFrame(out)
    if not len(o):
        return rows, L + ["(答え合わせできる日がまだ無い)", ""]
    L += [f"朝の予想 {len(o)}日分の答え合わせ (24時間):",
          f"- 予想した値幅の中に収まった日 {o.in_range.mean():.0%} / 予想高値に届いた {o.hit_hi.mean():.0%} / 予想安値に届いた {o.hit_lo.mean():.0%}",
          f"- 実際の値幅 − 予想の値幅: 平均 {o.width_err.mean() * 100:+.0f} pips (+ は予想より荒れた)",
          f"- 支持線が守られた {o.sup_hold.mean():.0%} / 抵抗線が守られた {o.res_hold.mean():.0%}"]
    for k, g in o.groupby("regime"):
        L.append(f"- 『{k}』と言った日: {len(g)}日 実際の流れの効率 {g.er.mean():.2f} (0.3より上ならトレンドらしい日)")
    rows.append({"time_utc": now, "topic": 4, "item": "朝の予想の値幅", "n": len(o), "win": _rd(o.in_range.mean()), "R": _rd(o.width_err.mean() * 100, 1)})
    _save_rows(rows)
    return rows, L + ["※日数が30未満のうちは偶然の可能性が高い", ""]


# ------------------------------------------------------------------ お題6: 通知の速さ
def topic6() -> tuple[list[dict], list[str]]:
    rows, now = [], f"{_now():%Y-%m-%d %H:%M}"
    L = ["## お題6: 通知の速さの改善案", ""]
    try:
        lt = pd.read_csv(J("journal", "latency.csv"))
        L.append(f"合図の通知の遅れ (足が閉じてから): {len(lt)}回 中央 {lt.delay_min.median():.1f}分 / 遅い1割 {lt.delay_min.quantile(.9):.1f}分")
        rows.append({"time_utc": now, "topic": 6, "item": "合図の通知", "n": len(lt), "R": _rd(lt.delay_min.median(), 2)})
    except Exception:
        pass
    # 決済の目安に届いてから通知までの遅れ (直近7日の1分足で、記録した決済の値に最初に届いた時刻を探す)
    try:
        c = pd.read_csv(J("journal", "closed.csv"))
        c["closed_t"] = pd.to_datetime(c.closed, utc=True, errors="coerce")
        c = c[c.closed_t >= _now() - pd.Timedelta(days=7)]
        m = recent_prices("1m", "7d")
        lags = []
        for r in c.itertuples():
            o = pd.Timestamp(r.opened, tz="UTC")
            w = m[(m.index >= max(o, r.closed_t - pd.Timedelta(minutes=30))) & (m.index <= r.closed_t)]   # 直前30分で最初に届いた時刻
            if not len(w) or not np.isfinite(r.exit):
                continue
            touch = w[(w.Low <= r.exit) & (w.High >= r.exit)]
            if len(touch) and str(r.result).startswith(("利確", "損切り", "追いかけの決済")):
                lags.append((r.closed_t - touch.index[0]).total_seconds() / 60)
        if lags:
            lg = np.array(lags)
            L.append(f"決済の値に届いてから記録・通知までの遅れ (直近7日 {len(lg)}回): 中央 {np.median(lg):.1f}分 / 遅い1割 {np.quantile(lg, .9):.1f}分")
            rows.append({"time_utc": now, "topic": 6, "item": "決済の通知", "n": len(lg), "R": _rd(float(np.median(lg)), 2)})
            if np.median(lg) > 2:
                L.append("- 改善案: 保有中の見張りを1分ごとにする (費用なし。提案済み・利用者の返事待ち)。遅れの大半は5分おきの見張りの間隔")
    except Exception as e:
        L.append(f"(決済の遅れは計算できない: {type(e).__name__})")
    _save_rows(rows)
    return rows, L + [""]


# ------------------------------------------------------------------ お題9: 取れたはずの相場と、取り方 (後から見た分析 → 23年で確かめる)
def legs(x: pd.DataFrame, k=3.0) -> pd.DataFrame:
    """1時間足のジグザグ: 1時間足 ATR の k 倍以上動いた波 (後から見た形。見つけるためだけに使う)"""
    h = x.resample("1h").agg({"High": "max", "Low": "min", "Close": "last"}).dropna()
    tr = pd.concat([h.High - h.Low, (h.High - h.Close.shift()).abs(), (h.Low - h.Close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(24).mean().bfill()
    out, piv, side, pi = [], float(h.Close.iat[0]), 0, h.index[0]
    ext, ei = piv, pi
    for t, hi, lo, a in zip(h.index, h.High, h.Low, atr):
        th = k * a
        if side >= 0:
            if hi > ext:
                ext, ei = hi, t
            if ext - lo > th and side == 1:
                out.append((pi, ei, 1, ext - piv)); piv, pi, side, ext, ei = ext, ei, -1, lo, t
            elif side == 0 and lo < piv - th:
                side, ext, ei = -1, lo, t
            elif side == 0 and hi > piv + th:
                side = 1
        else:
            if lo < ext:
                ext, ei = lo, t
            if hi - ext > th:
                out.append((pi, ei, -1, piv - ext)); piv, pi, side, ext, ei = ext, ei, 1, hi, t
    return pd.DataFrame(out, columns=["start", "end", "side", "size"])


def topic9(cache, m1, miss) -> tuple[list[dict], list[str]]:
    from . import weekend_lab as wl
    rows, now = [], f"{_now():%Y-%m-%d %H:%M}"
    L = ["## お題9: 利益を確保できたはずの相場と、どうすれば取れたか", "",
         "合図の記録がある期間 (11/24〜) の大きな波 (1時間足ATRの3倍以上) を後から探し、(a) システムが波の最初の1/3で同じ向きの合図を出したか、"
         "(b) 出していなければ、波の始まり2時間に同じ向きで出ていたテクニカルは何か、を調べた。後から見た分析なので、"
         "見つけた形は23年で『同じ形が出た時の成績』を確かめてから使う (下の表)", ""]
    x = recent_prices("5m", "60d")
    if len(x) < 2000:
        return rows, L + ["(直近の値段を取れない)", ""]
    try:
        sg = pd.read_csv(J("journal", "signals.csv"))
        sg["t"] = pd.to_datetime(sg.time_utc, utc=True)
        sg = sg[sg.sent.astype(str) == "True"]
    except Exception:
        sg = pd.DataFrame(columns=["t", "side"])
    lg = legs(x)
    t_sig0 = sg.t.min() if len(sg) else _now()
    lg = lg[(lg.end > lg.start) & (lg.start >= t_sig0)]          # 合図の記録がある期間だけ
    if not len(lg):
        return rows, L + ["(大きな波が無い)", ""]
    try:
        d, fams = wl._bars(x, "5min")
    except Exception as e:
        return rows, L + [f"(足を作れない {e})", ""]
    caught, missed_fams = 0, {}
    for r in lg.itertuples():
        third = r.start + (r.end - r.start) / 3
        s = sg[(sg.t >= r.start) & (sg.t <= third) & (pd.to_numeric(sg.side, errors="coerce") == r.side)]
        ok = len(s) > 0
        caught += ok
        L.append(f"- {(r.start + pd.Timedelta(hours=9)):%m/%d %H時} → {(r.end + pd.Timedelta(hours=9)):%m/%d %H時} "
                 f"{'上げ' if r.side == 1 else '下げ'} {r.size * 100:.0f} pips: " + ("合図あり ✅" if ok else "合図なし"))
        if not ok:
            m = (d.index >= r.start) & (d.index <= r.start + pd.Timedelta(hours=2))
            for nm, v in fams.items():
                if (np.asarray(v)[m] == r.side).any():
                    missed_fams[nm] = missed_fams.get(nm, 0) + 1
    nmiss = len(lg) - caught
    L += ["", f"波 {len(lg)}本のうち、最初の1/3で合図を出せたもの {caught}本 ({caught / len(lg):.0%})"]
    rows.append({"time_utc": now, "topic": 9, "item": "波を捕まえた割合", "n": len(lg), "win": _rd(caught / len(lg))})
    if missed_fams:
        top = sorted(missed_fams.items(), key=lambda z: -z[1])[:6]
        L += ["", f"取れなかった波 {nmiss}本の始まりに出ていたテクニカル と、その形の23年の成績 (運用時間・本番の決済。後知恵の確かめ):"]
        d23, f23 = cache["5min"]
        from . import zoo
        for nm, k in top:
            if nm not in f23:
                continue
            s = wl._apply(d23, np.asarray(f23[nm]), "運用時間 (日本時間10時〜翌1時)", "なし")
            t = zoo.trades(d23, s, wl.EXITS[EXIT_MAIN], miss=miss)
            st = _grp_stats(t) if len(t) >= 30 else {}
            L.append(f"- {nm}: {k}/{nmiss}本で出ていた。23年: {st.get('n', 0)}回 作る {st.get('build') or 0:+.3f} / 確かめ {st.get('check') or 0:+.3f}R "
                     f"勝率 {st.get('win_build') or 0:.0%}/{st.get('win_check') or 0:.0%}"
                     + (" → 両方プラス: お題1の相場の絞り込みと合わせて候補" if (st.get('build') or 0) > 0 and (st.get('check') or 0) > 0 else " → 23年ではマイナス: 後知恵 (使わない)"))
            rows.append({"time_utc": now, "topic": 9, "item": nm, "n": st.get("n"), "R": st.get("check"), "build": st.get("build"),
                         "check": st.get("check"), "win_build": st.get("win_build"), "win_check": st.get("win_check")})
    _save_rows(rows)
    return rows, L + [""]



# ------------------------------------------------------------------ お題10: システムが次の課題を考えて、その場で確かめる
# 2026-12-12 利用者『これ終わったら、課題システムに考えさせてやらせといて』。AI (Gemini → Groq、無料枠) がお題の結果を読み、
# 次に調べることを『計算できる形』で出す → その場で23年で確かめる。計算できない考えは journal/lab_ideas.csv へ (Claude が頼まれた時に形にする)。
# 見つかったものは通知しない (新テクニカルと同じく journal/new_ta.csv で記録だけ)
TASKS = J("journal", "lab_ai_tasks.csv")
MAX_TASKS = 8
ASK = """FX (ドル円) の週末の研究所。下は今週のお題の結果。これを読んで、次に確かめると利益につながりそうな課題を最大{k}個出す。
決まり: 23年の5分足で、作る期間 (〜2015) と確かめる期間 (2016〜) の両方で手数料込みプラス、適当に入るより良いものだけ採用。後知恵 (結果を見てから合わせる) は避ける。
すでに試したもの (同じものは出さない):
{tried}

出せる形 (この3つだけ。名前は下の一覧からそのまま写す):
1. {{"形": "相場で絞る", "種類": テクニカル, "相場": {regimes} のどれか, "荒さ": "荒い"/"静か"/"どちらも", "絞り込み": {flt} のどれか, "決済": {exits} のどれか, "理由": "40字"}}
2. {{"形": "重なり", "A": テクニカル, "B": テクニカル, "本数": 3〜24 (A の直前この本数以内に B が同じ向き), "絞り込み": 同上, "決済": 同上, "理由": "40字"}}
3. {{"形": "本番の組織", "組織": "A" か "B", "決済": {{"sl": 0.8〜2, "be": 0〜3 (0=建値に上げない), "trail": 0〜6}} (省略可), "出さない時間帯": "東京"/"ロンドン"/"NY"/"欧州の昼" (省略可), "出さない相場": {regimes} のどれか (省略可), "理由": "40字"}}
   (本番で通知している組織A・B を変える案。本番と同じ15分足・24時間で今の決まりと比べ、全部の物差しで勝った時だけ採用の候補)
4. {{"形": "考え", "名前": "30字", "計算の仕方": "150字 (上の3つで表せない新しい計算)", "理由": "40字"}}
これまでの記憶 (採用・不採用とその理由。不採用のものは同じ形で出さない):
{memory}
テクニカルの一覧: {fams}

今週の結果:
{report}

JSON だけ: {{"課題": [ ... ]}}"""


def _ai_tasks(report: str, fams: list, tried: set, k=MAX_TASKS):
    from . import weekend_lab as wl
    from .org import gem, groq
    from .lab_topics2 import memory_text
    prompt = ASK.format(k=k, memory=memory_text(), tried="\n".join(f"- {x}" for x in sorted(tried)[-40:]) or "まだ無い", regimes=REGIMES, flt=wl.FLT,
                        exits=list(wl.EXITS), fams="、".join(fams), report=report[:9000])
    r = gem.call("次の課題", prompt, quiet=True) or groq.call("次の課題", prompt)
    if not isinstance(r, dict) or not isinstance(r.get("課題"), list):
        if r is not None:
            from .org.ai_review import log as _rv
            _rv("次の課題", "gemini/groq", r, kind="形が違う出力")
        return []
    return [x for x in r["課題"] if isinstance(x, dict)][:k]


def _task_key(t):
    if t.get("形") == "相場で絞る":
        return f"相場|{t.get('種類')}|{t.get('相場')}|{t.get('荒さ')}|{t.get('絞り込み')}|{t.get('決済')}"
    if t.get("形") == "重なり":
        return f"重なり|{t.get('A')}|{t.get('B')}|{t.get('本数')}|{t.get('絞り込み')}|{t.get('決済')}"
    if t.get("形") == "本番の組織":
        return f"本番|{t.get('組織')}|{json.dumps(t.get('決済') or {}, ensure_ascii=False, sort_keys=True)}|{t.get('出さない時間帯') or ''}|{t.get('出さない相場') or ''}"
    return f"考え|{str(t.get('名前'))[:40]}"


def task_signal(key: str, d: pd.DataFrame, base: dict, er_hi: float | None = None):
    """お題10の課題の鍵 (相場|… / 重なり|…) から合図を作る。見つけた後の紙の上の記録でも使う"""
    p = key.split("|")
    if p[0] == "相場":
        _, fam, reg, vol, _f, _e = p
        rg = regimes(d, er_hi)
        m = rg.regime.values == reg
        if vol in ("荒い", "静か"):
            m &= rg.vol.values == vol
        return np.where(m, np.asarray(base[fam]), 0).astype(int)
    if p[0] == "重なり":
        _, a, b, n, _f, _e = p
        bs = pd.Series(np.sign(np.asarray(base[b], float)), index=d.index)
        up = (bs.shift(1) > 0).rolling(int(n)).max().fillna(0).values > 0
        dn = (bs.shift(1) < 0).rolling(int(n)).max().fillna(0).values > 0
        sa = np.sign(np.asarray(base[a], float))
        return np.where((sa > 0) & up, 1, np.where((sa < 0) & dn, -1, 0)).astype(int)
    return None


def topic10(cache, m1, miss, report: str) -> list[str]:
    from . import weekend_lab as wl, zoo, jlog
    d, fams = cache["5min"]
    base = {k: v for k, v in fams.items() if not k.startswith("新:") and not k.startswith("課題:")}
    old = pd.read_csv(TASKS) if os.path.exists(TASKS) else pd.DataFrame(columns=["key"])
    tried = set(old.key) if len(old) else set()
    # お題7で確かめ済みの重なり (直前6本) も『試したもの』に入れる (2026-12-12 最初の回は8個中6個がお題7のやり直しだった)
    if os.path.exists(CSV):
        import re
        t7 = pd.read_csv(CSV)
        for r in t7[t7.topic == 7].itertuples():
            m = re.match(r"新: (.+) \(直前に (.+)\)$", str(r.item))
            if m:
                tried.add(f"重なり|{m.group(1)}|{m.group(2)}|6|{r.flow_dir}|{r.exit}")
    from .lab_topics2 import CLAUDE_TASKS          # お題16: Claude が考えた課題を先に (2026-12-12 利用者『君の考えた課題をシステムに進めさせておこう』)
    mine = [dict(t, 理由="Claude: " + t.get("理由", "")) for t in CLAUDE_TASKS if _task_key(t) not in tried]
    tasks = mine + _ai_tasks(report, sorted(base), tried | {_task_key(t) for t in mine})
    L = ["## お題10: システムが考えた次の課題 (その場で確かめた)", "",
         "AI (Gemini → Groq の無料枠) が上の結果を読んで出した課題。計算できる形はその場で23年で確かめ、合格 (研究所と同じ物差し) しても通知せず記録だけ", ""]
    if not tasks:
        return L + ["(AI の答えが無く、Claude の課題も済んでいる。次の回にもう一度)", ""]
    er_hi = None
    now = f"{_now():%Y-%m-%d %H:%M}"
    rows, found = [], []
    for t in tasks:
        key = _task_key(t)
        if key in tried:
            continue
        tried.add(key)
        row = {"time_utc": now, "key": key, "kind": t.get("形"), "reason": str(t.get("理由", ""))[:80]}
        try:
            if t.get("形") == "本番の組織":
                from .lab_topics2 import live_check, remember
                if t.get("組織") not in ("A", "B"):
                    raise ValueError("組織は A か B")
                lc = live_check(t, m1, miss, cache)
                row.update({"build": lc["new"]["build"], "check": lc["new"]["check"], "R": lc["new"]["dayR"], "win_check": lc["new"]["win"],
                            "candidate": lc["full"], "note": "本番の形"})
                rows.append(row)
                L.append(f"- {'◎' if lc['full'] else '・'} {key.replace('|', ' / ')}: {lc['line']} — {row['reason']}")
                remember("お題10 本番の形", key, "採用の候補 (Claude が確かめて取り入れる)" if lc["full"] else "不採用", lc["line"])
                continue
            flt, exn = t.get("絞り込み", "なし"), t.get("決済", EXIT_MAIN)
            if flt not in wl.FLT or exn not in wl.EXITS:
                raise ValueError("絞り込み・決済が一覧に無い")
            if t.get("形") == "相場で絞る":
                if t.get("種類") not in base or t.get("相場") not in REGIMES:
                    raise ValueError("テクニカル・相場が一覧に無い")
                if er_hi is None:
                    er_hi = regimes(d).attrs["er_hi"]
                sig = task_signal(key, d, base, er_hi)
            elif t.get("形") == "重なり":
                if t.get("A") not in base or t.get("B") not in base or not 1 <= int(t.get("本数", 6)) <= 48:
                    raise ValueError("テクニカル・本数が一覧に無い")
                sig = task_signal(key, d, base)
            else:
                from . import jlog as _j
                _j.append(J("journal", "lab_ideas.csv"), [{"time_utc": now, "name": str(t.get("名前", ""))[:80], "how": str(t.get("計算の仕方", ""))[:400],
                                                          "from": "お題10 (システムが考えた課題)", "url": "", "by": "AI", "status": "未実装"}])
                row["note"] = "計算できない考え → journal/lab_ideas.csv"
                rows.append(row); L.append(f"- 💭 {t.get('名前')}: {str(t.get('計算の仕方', ''))[:100]} (考えとして記録)")
                continue
            nm = "課題: " + key
            fams[nm] = np.asarray(sig, int)
            st = wl.evaluate({"種類": nm, "時間足": "5min", "時間帯": "運用時間 (日本時間10時〜翌1時)", "絞り込み": flt, "決済": exn}, cache, m1, miss) or {}
            fams.pop(nm, None)
            row.update({k: st.get(k) for k in ("R", "build", "check", "win_build", "win_check", "random_R", "t_check", "n_year", "candidate", "note")})
            rows.append(row)
            if "R" in st:
                ok = bool(st.get("candidate"))
                L.append(f"- {'★合格' if ok else '・'} {key.replace('|', ' / ')}: 作る {st['build']:+.3f} / 確かめ {st['check']:+.3f}R 勝率 {st['win_build']:.0%}/{st['win_check']:.0%}"
                         f" 適当 {st['random_R']:+.3f} 年{st['n_year']:.0f}回 — {row['reason']}")
                from .lab_topics2 import remember
                remember("お題10", key, "合格 (紙の上で記録)" if ok else "不採用",
                         f"作る {st['build']:+.3f} / 確かめ {st['check']:+.3f}R 勝率 {st['win_check']:.0%} 適当 {st['random_R']:+.3f} t {st.get('t_check')} 年{st['n_year']:.0f}回")
                if ok:
                    found.append({"found_utc": now, "key": key, "item": key, "exit": exn, "filter": flt, "check_R": st["check"],
                                  "win_check": st["win_check"], "random_R": st["random_R"], "er_hi": er_hi, "status": "記録だけ (通知しない・お題10)"})
            else:
                L.append(f"- ・ {key.replace('|', ' / ')}: {st.get('note', '作れない')}")
        except Exception as e:
            row["note"] = f"作れない ({str(e)[:60]})"; rows.append(row)
            L.append(f"- × {key.replace('|', ' / ')}: {row['note']}")
    if rows:
        jlog.append(TASKS, rows) if os.path.exists(TASKS) else pd.DataFrame(rows).to_csv(TASKS, index=False)
    if found:
        nt = pd.read_csv(NEW_TA) if os.path.exists(NEW_TA) else pd.DataFrame()
        pd.concat([nt, pd.DataFrame(found)]).to_csv(NEW_TA, index=False)
    return L + ["", f"これまでにシステムが考えた課題: {len(tried)}個 (journal/lab_ai_tasks.csv)", ""]


def more_tasks(cache, m1, miss) -> str:
    """お題を計算しない回も、前回のお題の結果を読んで次の課題を考えて確かめる (AI の無料枠がある間だけ)。結果はレポートのお題10に足す"""
    rep = open(REPORT).read() if os.path.exists(REPORT) else ""
    if not rep:
        return ""
    sec = topic10(cache, m1, miss, rep)
    head = f"### {_now() + pd.Timedelta(hours=9):%m/%d %H:%M} の回"
    sec = [head] + sec[3:] if len(sec) > 3 else sec
    open(REPORT, "w").write(rep.rstrip("\n") + "\n\n" + "\n".join(sec) + "\n")
    return "\n".join(sec)


# ------------------------------------------------------------------ まとめ
def run(cache, m1, miss) -> str:
    try:
        topics = json.load(open(TOPICS))
    except Exception:
        topics = []
    on = {t["id"] for t in topics if t.get("status", "研究中") != "止める"}
    t0 = time.time()
    L = [f"# 週末の研究所: お題 ({_now() + pd.Timedelta(hours=9):%Y-%m-%d %H:%M} 日本時間)", "",
         "お題は config/lab_topics.json (2026-12-11 利用者の指示)。研究だけで、通知・売買の決まりは変えない。採用するかは利用者に相談する", ""]
    px = price_series(m1)
    steps = [
        (1, lambda: (None if _done(1) else topic1(cache, m1, miss), report1(_t1_table()))[1]),
        (8, lambda: report8(_t1_table())),
        (7, lambda: (None if _done(7) else topic7(cache, m1, miss), paper_new_ta(miss), report7())[2]),
        (2, lambda: topic2(px)[1]),
        (3, lambda: topic3(px)[1]),
        (4, lambda: topic4(px)[1]),
        (5, lambda: topic5()[1]),
        (6, lambda: topic6()[1]),
        (9, lambda: topic9(cache, m1, miss)[1]),
        (11, lambda: __import__("fxpred.lab_topics2", fromlist=["x"]).topic11(cache, miss)),
        (12, lambda: __import__("fxpred.lab_topics2", fromlist=["x"]).topic12(px)),
        (13, lambda: __import__("fxpred.lab_topics2", fromlist=["x"]).topic13(cache, m1, miss)),
        (14, lambda: __import__("fxpred.lab_topics2", fromlist=["x"]).topic14(cache)),
        (15, lambda: __import__("fxpred.lab_topics2", fromlist=["x"]).topic15(cache, miss)),
        (17, lambda: __import__("fxpred.lab_topics2", fromlist=["x"]).topic17(m1)),
        (18, lambda: __import__("fxpred.lab_topics2", fromlist=["x"]).topic18(m1)),
        (19, lambda: __import__("fxpred.lab_topics2", fromlist=["x"]).topic19(m1)),
    ]
    order = {k: i for i, k in enumerate((1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 18, 19))}
    body = {}
    for k, f in steps:
        if on and k not in on:
            continue
        s = time.time()
        try:
            body[k] = f()
        except Exception as e:
            import traceback; traceback.print_exc()
            body[k] = [f"## お題{k}: エラー ({type(e).__name__}: {str(e)[:120]})", ""]
        print(f"(お題{k}) {time.time() - s:.0f}秒", flush=True)
    for k in sorted(body, key=order.get):
        L += body[k]
    if not on or 10 in on:        # 9つのお題が終わったら、システムが次の課題を考えて確かめる
        s = time.time()
        try:
            L += topic10(cache, m1, miss, "\n".join(L))
        except Exception as e:
            import traceback; traceback.print_exc()
            L += [f"## お題10: エラー ({type(e).__name__}: {str(e)[:120]})", ""]
        print(f"(お題10) {time.time() - s:.0f}秒", flush=True)
    L.append(f"_計算 {time.time() - t0:.0f}秒_")
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    open(REPORT, "w").write("\n".join(L) + "\n")
    return "\n".join(L)


if __name__ == "__main__":
    from . import m1data, weekend_lab as wl, zoo
    m1 = m1data.load()
    cache = {"5min": wl._bars(m1, "5min")}
    print(run(cache, m1, zoo.missing_days()))
