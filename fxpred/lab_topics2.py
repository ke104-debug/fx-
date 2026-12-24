"""週末の研究所のお題 11〜16 (2026-12-12 利用者の指示)。lab_topics.run から呼ばれる。通知・売買の決まりは変えない。
利用者:『レンジの時になぜ利益が出せないかと、どうしたら出せるか』『重要度の見直しと遅延の対策』『支持線は83%、有効活用を考えよう』
『相場の状態の分析の正確さを上げられるか』『組織を止めるのは利益のチャンスをつぶす可能性がある。どうしたら利益を上げられたか』
『成果を上げられていないテクニカルは運用方法が間違っていないか。何を足せば、何をしなければ成果を上げられるか』
決まり: 23年は 作る (〜2015) / 確かめる (2016〜) に分け、勝率を両方出す。手数料込み。その時点までの値だけを使う。
採用の目安: 両方の期間でプラス。決まり (通知) を変えるかは利用者に相談する
"""
import json
import os

import numpy as np
import pandas as pd

from .lab_topics import CSV, EXIT_MAIN, REGIMES, VER, J, _grp_stats, _now, _rd, _save_rows, legs, regimes

ORGS = {"組織A (転換ライン3日+半日)": ("転換ライン3日+0.5日", "なし"), "組織B (転換ライン5日+1日)": ("転換ライン5日+1日", "なし"),
        "組織C (MACDの0越え・流れ)": ("MACDの0越え", "流れ3日+半日")}
OPS = "運用時間 (日本時間10時〜翌1時)"


def _done(topic) -> pd.DataFrame:
    if not os.path.exists(CSV):
        return pd.DataFrame()
    d = pd.read_csv(CSV)
    d = d[(d.topic == topic) & (pd.to_numeric(d.get("ver"), errors="coerce") == VER)]
    return d[d.time_utc == d.time_utc.max()] if len(d) else d


def _mfe(d, t):
    """取引ごとの、入ってから出るまでに一番伸びた幅 (R)。R = 損切り幅 (1ATR) で割る"""
    H, L, O, A = d.High.values, d.Low.values, d.Open.values, d.atr.values
    # zoo.trades は合図の足の次の足の始値で入り、損切り幅は合図の足の ATR
    i0 = d.index.get_indexer(t.entry); i1 = d.index.get_indexer(t.exit - (d.index[1] - d.index[0]))
    out = np.full(len(t), np.nan)
    for k, (a, b, sd) in enumerate(zip(i0, i1, t.side.values)):
        if a < 0 or b < a:
            continue
        e = O[a]
        mx = (H[a:b + 1].max() - e) if sd > 0 else (e - L[a:b + 1].min())
        out[k] = mx / A[a - 1] if a > 0 and A[a - 1] > 0 else np.nan
    return out


def _trades_side(d, s, ex, miss):
    from . import zoo
    t = zoo.trades(d, s, ex, miss=miss)
    if len(t):
        t["side"] = np.sign(np.asarray(s)[d.index.get_indexer(t.entry) - 1])     # 入るのは合図の次の足
    return t


def _attrs(d, t, rg):
    ix = d.index.get_indexer(t.entry) - 1          # 合図の足 (その時点で分かっていること)
    t["regime"], t["vol"] = rg.regime.values[ix], rg.vol.values[ix]
    fl = d.flow.values[ix]
    t["flow_dir"] = np.where(t.side.values == fl, "流れに付く", np.where(fl == 0, "流れ無し", "流れに逆らう"))
    jh = d.jst_h.values[ix]
    t["session"] = np.select([(jh >= 9) & (jh < 15), (jh >= 15) & (jh < 21), (jh >= 21) | (jh < 2)], ["東京", "ロンドン", "NY"], "早朝")
    return t


# ------------------------------------------------------------------ お題11: レンジでなぜ勝てないか・どうすれば勝てるか
def topic11(cache, miss) -> list[str]:
    from . import weekend_lab as wl
    d, fams = cache["5min"]
    L = ["## お題11: レンジの時になぜ利益が出ないか・どうすれば出せるか (組織を止めずに)", "",
         "組織A〜C と同じ形の合図 (5分足・運用時間) を23年で。レンジ = 3日の流れの効率が下位2/3。『伸び』= 入ってから一番伸びた幅 (損切り幅=1R で割る)。", ""]
    rows = _done(11)
    if not len(rows):
        rg = regimes(d)
        now = f"{_now():%Y-%m-%d %H:%M}"
        out = []
        for org, (fam, flt) in ORGS.items():
            s = wl._apply(d, np.asarray(fams[fam]), OPS, flt)
            for exn, ex in wl.EXITS.items():
                t = _trades_side(d, s, ex, miss)
                if len(t) < 30:
                    continue
                t = _attrs(d, t, rg)
                if exn == EXIT_MAIN:
                    t["mfe"] = _mfe(d, t)
                for r in ["トレンド", "レンジ"]:
                    g = t[(t.regime == "レンジ") if r == "レンジ" else t.regime.isin(["上昇トレンド", "下降トレンド"])]
                    if len(g) < 30:
                        continue
                    row = {"time_utc": now, "topic": 11, "ver": VER, "item": org, "exit": exn, "regime": r, **_grp_stats(g)}
                    if exn == EXIT_MAIN:
                        m = g.mfe.dropna()
                        row.update({"stop_rate": _rd((g.R < -0.5).mean()), "mfe_med": _rd(m.median(), 2), "mfe_05": _rd((m >= 0.5).mean()),
                                    "mfe_1": _rd((m >= 1).mean()), "mfe_2": _rd((m >= 2).mean())})
                        # レンジの中で、何をしなければ良いか (時間帯・荒さ・流れの向き)
                        for col in ("session", "vol", "flow_dir"):
                            for v, gg in g.groupby(col):
                                if len(gg) >= 30:
                                    out.append({"time_utc": now, "topic": 11, "ver": VER, "item": org, "exit": exn, "regime": r + "|" + col + "=" + str(v), **_grp_stats(gg)})
                    out.append(row)
        _save_rows(out)
        rows = pd.DataFrame(out)
    if not len(rows):
        return L + ["(計算できない)", ""]
    for org in ORGS:
        x = rows[rows.item == org]
        m = x[(x.exit == EXIT_MAIN) & x.regime.isin(["トレンド", "レンジ"])].set_index("regime")
        if not {"トレンド", "レンジ"} <= set(m.index):
            continue
        tr, rn = m.loc["トレンド"], m.loc["レンジ"]
        L.append(f"**{org}**")
        L.append(f"- 本番の決済: トレンド 確かめ {tr.check:+.3f}R 勝率 {tr.win_check:.0%} / レンジ 確かめ {rn.check:+.3f}R 勝率 {rn.win_check:.0%}")
        L.append(f"- なぜ負けるか (レンジ): 損切りまで行く割合 {rn.stop_rate:.0%}。伸びの中ほど {rn.mfe_med:.2f}R、"
                 f"+0.5R まで伸びた {rn.mfe_05:.0%}・+1R {rn.mfe_1:.0%}・+2R (建値に上げる所) {rn.mfe_2:.0%}"
                 f" (トレンドでは +2R {tr.mfe_2:.0%})。"
                 + ("→ レンジでは伸びが2Rに届く前に戻り、利益を残せない" if rn.mfe_2 < tr.mfe_2 - 0.05 else
                    f"→ 伸び方はトレンドとほぼ同じ。差は平均 {tr.check - rn.check:+.3f}R で、建値に上げた後に伸び続けるかどうか (レンジでは追いかけの途中で戻される)"))
        ex = x[(x.regime == "レンジ")].sort_values("check", ascending=False)
        best = ex[(ex.build > 0) & (ex.check > 0)].head(2)
        if len(best):
            L.append("- どうすれば (決済を変える): " + "、".join(f"{r.exit} 作る {r.build:+.3f} / 確かめ {r.check:+.3f}R 勝率 {r.win_build:.0%}/{r.win_check:.0%}" for r in best.itertuples()))
        else:
            b = ex.head(1)
            if len(b):
                L.append(f"- 決済を変えるだけでは両方プラスにならない (一番ましなのは {b.exit.iat[0]} 確かめ {b.check.iat[0]:+.3f}R)")
        sub = rows[(rows.item == org) & rows.regime.str.startswith("レンジ|")]
        bad = sub[(sub.build < 0) & (sub.check < 0)].sort_values("check").head(3)
        good = sub[(sub.build > 0) & (sub.check > 0)].sort_values("check", ascending=False).head(3)
        if len(good):
            L.append("- レンジでもプラスの場面 (ここだけ出す): " + "、".join(f"{r.regime.split('|')[1]} 確かめ {r.check:+.3f}R ({r.n}回)" for r in good.itertuples()))
        if len(bad):
            L.append("- レンジで負けている場面 (ここは出さない候補): " + "、".join(f"{r.regime.split('|')[1]} 確かめ {r.check:+.3f}R ({r.n}回)" for r in bad.itertuples()))
    return L + ["", "組織は止めず、レンジの時だけ決済の形や出す場面を変える案。採用は、止めた取引・変えた取引の23年の成績を見て利用者に相談する", ""]


# ------------------------------------------------------------------ お題12: ニュースの重要度の見直しと遅れの対策
def topic12(px) -> list[str]:
    from .lab_topics import _move
    L = ["## お題12: ニュースの重要度の見直しと遅れの対策", "",
         "見出しの記録 (journal/headline_db.csv) から、話し手 (主体)・種類・今の重要度ごとに、記録の時刻から15分の動きが『ふだん』の何倍かを測った。"
         "ふだんの2倍以上なら重要度を上げる、1倍未満なら下げる候補。※記録の時刻は見出しより遅れている (お題5) ので、本当の影響はこれより大きい", ""]
    try:
        h = pd.read_csv(J("journal", "headline_db.csv"))
    except Exception as e:
        return L + [f"(読めない {e})", ""]
    h["t"] = pd.to_datetime(h.time_utc, utc=True, errors="coerce")
    h = h.dropna(subset=["t"]).drop_duplicates("title")
    h["m15"] = [_move(px, t, 15) for t in h.t]
    h = h.dropna(subset=["m15"])
    base = px.resample("15min").last().diff().abs().mul(100)
    bh = base.groupby(base.index.hour).mean()
    h["ratio"] = h.m15.abs() / h.t.dt.hour.map(bh)
    if not len(h):
        return L + ["(答え合わせできる見出しが無い)", ""]
    rows, now = [], f"{_now():%Y-%m-%d %H:%M}"
    sug = {}
    for col in ("主体", "種類", "重要度"):
        L.append(f"**{col}ごと**")
        g = h.groupby(h[col].astype(str).str.split("|").str[0]).ratio.agg(["count", "mean", "median"])
        for k, r in g[g["count"] >= 8].sort_values("mean", ascending=False).iterrows():
            tag = " → 上げる候補" if r["mean"] >= 2 else " → 下げる候補" if r["mean"] < 1 else ""
            L.append(f"- {k}: {int(r['count'])}本 ふだんの {r['mean']:.1f}倍 (中ほど {r['median']:.1f}倍){tag if col != '重要度' else ''}")
            rows.append({"time_utc": now, "topic": 12, "item": f"{col}={k}", "n": int(r["count"]), "R": _rd(r["mean"], 2)})
            if col == "主体" and tag:
                sug[k] = "上げる" if r["mean"] >= 2 else "下げる"
    hi = h[pd.to_numeric(h.重要度, errors="coerce") >= 3]
    lo = h[pd.to_numeric(h.重要度, errors="coerce") <= 1]
    if len(hi) and len(lo):
        L.append(f"- 今の重要度3 は ふだんの {hi.ratio.mean():.1f}倍、重要度1以下 は {lo.ratio.mean():.1f}倍。"
                 + ("差がほとんど無い → 今の重要度は動きの大きさを表せていない" if hi.ratio.mean() < 1.3 * lo.ratio.mean() else "重要度は動きの大きさをある程度表せている"))
    _save_rows(rows)
    import json
    os.makedirs(J("config"), exist_ok=True)
    json.dump({"updated": now, "主体ごとの見直し案": sug, "note": "案だけ。通知の重要度にはまだ使っていない (利用者に相談してから)"},
              open(J("config", "news_importance_suggest.json"), "w"), ensure_ascii=False, indent=1)
    # 遅れの対策: 同じ話題を一番早く出した出どころ
    try:
        n = pd.read_csv(J("journal", "news_alerts.csv"))
        n["lag"] = (pd.to_datetime(n.time_utc, utc=True, errors="coerce") - pd.to_datetime(n.headline_utc, utc=True, errors="coerce")).dt.total_seconds() / 60
        n = n[n.lag.between(-5, 24 * 60)]
        n["imp"] = pd.to_numeric(n.importance, errors="coerce")
        big = n[n.imp >= 3]
        L += ["", "**遅れの対策**",
              f"- 重要度3の速報 {len(big)}本: 遅れの中ほど {big.lag.median():.0f}分。うち10分より遅いもの {float((big.lag > 10).mean()):.0%}"]
        fast = n.groupby("source").lag.median().sort_values()
        fast = fast[n.groupby("source").size().reindex(fast.index) >= 5]
        if len(fast):
            save = (big.lag - fast.iat[0]).clip(lower=0)
            L.append(f"- 一番速い {fast.index[0]} (中ほど {fast.iat[0]:.0f}分) と同じ速さで取れていれば、重要度3の速報は平均 {save.mean():.0f}分早く知らせられた")
        by_src = big.groupby("source").lag.agg(["count", "median"]).sort_values("count", ascending=False).head(5)
        L.append("- 重要度3を多く出している出どころ: " + "、".join(f"{s} {int(r['count'])}本 中ほど {r['median']:.0f}分" for s, r in by_src.iterrows()))
        L += ["- 対策案 (費用なし・利用者に相談してから): ① 速い出どころを毎回いちばん先に読む ② 速報だけを見る見張りを1〜2分ごとに分ける (今は監視の回ごと) "
              "③ 遅い出どころは速報の判定に使わず、内容の確認だけに使う"]
    except Exception as e:
        L.append(f"(遅れは計算できない {e})")
    return L + [""]


# ------------------------------------------------------------------ お題13: 支持線の使い方 (23年で確かめる)
def sr_levels(h: pd.DataFrame, w=5, bars=120, tol=0.15) -> pd.DataFrame:
    """毎日 21:00 日本時間 (朝の予想と同じ 12:00 UTC) の支持線・抵抗線を、レンジ担当 (specialists.range_view) と同じ作り方で。
    山と谷は w 本後に確定したものだけ (未来を見ない)"""
    lo_piv = (h.Low == h.Low.rolling(2 * w + 1).min().shift(-w))        # 中心の足が前後 w 本で一番安い (w 本後に分かる)
    hi_piv = (h.High == h.High.rolling(2 * w + 1).max().shift(-w))
    out = []
    times = h.index[(h.index.hour == 12)]
    pos = h.index.get_indexer(times)
    Lw, Hw, C = h.Low.values, h.High.values, h.Close.values
    lp, hp = lo_piv.values, hi_piv.values
    for t, i in zip(times, pos):
        a = max(0, i - bars + 1)
        k_end = i - w             # ここまでの山・谷は確定している
        if k_end <= a:
            continue
        c = C[i]

        def clus(vals):
            res = []
            for v in sorted(vals):
                if res and abs(v - res[-1][0]) <= tol:
                    p, k = res[-1]; res[-1] = ((p * k + v) / (k + 1), k + 1)
                else:
                    res.append((v, 1))
            return res
        lows = Lw[a:k_end + 1][lp[a:k_end + 1]]
        highs = Hw[a:k_end + 1][hp[a:k_end + 1]]
        sup = [x for x in clus(lows) if x[0] < c - 0.05]
        res = [x for x in clus(highs) if x[0] > c + 0.05]
        if not sup or not res:
            continue
        s = max([x for x in sup if x[1] >= 2] or sup, key=lambda x: x[0])
        r = min([x for x in res if x[1] >= 2] or res, key=lambda x: x[0])
        out.append((t + pd.Timedelta(hours=1), c, s[0], s[1], r[0], r[1]))
    return pd.DataFrame(out, columns=["t", "price", "sup", "sup_n", "res", "res_n"]).set_index("t")


def topic13(cache, m1, miss) -> list[str]:
    L = ["## お題13: 支持線 (83%守られた) の使い方を23年で確かめる", "",
         "朝の予想と同じ作り方の支持線・抵抗線を23年の毎日で作り、(1) 24時間のうちに支持線まで来た時に守られる割合 (来なかった日は数えない)、"
         "(2) 支持線で買う (指値は支持線の2銭上、損切りは20銭下、利確は抵抗線の10銭手前 / 損切り幅の1倍) を確かめた。手数料込み。流れ = 20日平均の向き", ""]
    rows = _done(13)
    if not len(rows):
        h = m1.resample("1h", label="left", closed="left").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
        lv = sr_levels(h)
        m5 = cache["5min"][0]
        up20 = m5.up.reindex(lv.index, method="ffill").values
        H, Lo, C = m5.High.values, m5.Low.values, m5.Close.values
        from . import costs
        out, now = [], f"{_now():%Y-%m-%d %H:%M}"
        rec = []
        for (t, r), u in zip(lv.iterrows(), up20):
            i0 = m5.index.searchsorted(t)
            i1 = m5.index.searchsorted(t + pd.Timedelta(hours=24))
            if i1 - i0 < 100:
                continue
            for side, lvl, other in ((1, r.sup, r.res), (-1, r.res, r.sup)):
                ent = lvl + side * 0.02
                hit = np.where((Lo[i0:i1] <= ent) if side == 1 else (H[i0:i1] >= ent))[0]
                if not len(hit):
                    continue
                k = i0 + hit[0]
                # 守られたか: 来た後24時間で 10銭より外で閉じなかった
                held = not ((C[k:i1] < lvl - 0.10).any() if side == 1 else (C[k:i1] > lvl + 0.10).any())
                stop = lvl - side * 0.20
                risk = abs(ent - stop)
                for tpn, tp in (("抵抗線の手前", other - side * 0.10), ("1R", ent + side * risk)):
                    if (tp - ent) * side <= 0.03:
                        continue
                    R = np.nan
                    for j in range(k, i1):
                        if (Lo[j] <= stop) if side == 1 else (H[j] >= stop):
                            R = -1.0; break
                        if (H[j] >= tp) if side == 1 else (Lo[j] <= tp):
                            R = abs(tp - ent) / risk; break
                    if np.isnan(R):
                        R = (C[i1 - 1] - ent) * side / risk
                    cost = (0.2 * costs.DEFAULT.get(int((m5.index[k] + pd.Timedelta(hours=9)).hour), 1.0) + 0.1) / 100
                    rec.append({"entry": m5.index[k], "side": side, "tp": tpn, "R": R - cost / risk, "held": held, "with": (side == 1) == bool(u),
                                "touches": r.sup_n if side == 1 else r.res_n})
        t = pd.DataFrame(rec)
        if len(t):
            for side in (1, -1):
                for flt in ("全部", "流れと同じ向き"):
                    for tpn in ("抵抗線の手前", "1R"):
                        g = t[(t.side == side) & (t.tp == tpn)]
                        if flt != "全部":
                            g = g[g["with"]]
                        if len(g) >= 30:
                            out.append({"time_utc": now, "topic": 13, "ver": VER, "item": ("支持線で買う" if side == 1 else "抵抗線で売る") + f"|{flt}|{tpn}",
                                        "held": _rd(g.held.mean()), **_grp_stats(g)})
                g = t[(t.side == side) & (t.tp == "1R")]
                for n2, gg in g.groupby(g.touches >= 2):
                    if len(gg) >= 30:
                        out.append({"time_utc": now, "topic": 13, "ver": VER, "item": ("支持線" if side == 1 else "抵抗線") + ("|2回以上反発" if n2 else "|1回だけ"),
                                    "held": _rd(gg.held.mean()), **_grp_stats(gg)})
        _save_rows(out)
        rows = pd.DataFrame(out)
    if not len(rows):
        return L + ["(計算できない)", ""]
    for r in rows.itertuples():
        L.append(f"- {r.item.replace('|', '・')}: {r.n}回 守られた {r.held:.0%} / 作る {r.build:+.3f} / 確かめ {r.check:+.3f}R 勝率 {r.win_build:.0%}/{r.win_check:.0%}"
                 + (" ← 両方プラス" if r.build > 0 and r.check > 0 else ""))
    return L + ["", "※83% は『支持線まで来なかった日』も含んだ数字。来た時に守られる割合はこの表の『守られた』", ""]


# ------------------------------------------------------------------ お題14: 相場の状態の見分けの正確さ
def topic14(cache) -> list[str]:
    L = ["## お題14: 相場の状態 (トレンド/レンジ) の見分けの正確さ", "",
         "1時間足で、今の見分け方が『この先24時間がトレンドになるか』をどれだけ当てるか (先の24時間の効率が作る期間の上位1/3 = トレンド)。"
         "AUC: 0.5 = 当てずっぽう、1 = 完全。向き = トレンドと見分けた時、その向きに24時間後動いていた割合", ""]
    rows = _done(14)
    if not len(rows):
        d = cache["5min"][0]
        h = d[["Open", "High", "Low", "Close"]].resample("1h", label="left", closed="left").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
        c = h.Close
        tr = pd.concat([h.High - h.Low, (h.High - c.shift()).abs(), (h.Low - c.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        fut = (c.shift(-24) - c).abs() / c.diff().abs().rolling(24).sum().shift(-24)      # 答え (先の24時間)
        fdir = np.sign(c.shift(-24) - c)
        b = h.index.year <= 2015
        y = (fut >= fut[b].quantile(2 / 3)).astype(float).where(fut.notna())
        feats = {}
        for n in (12, 24, 72, 120):
            feats[f"効率 {n}時間"] = ((c - c.shift(n)).abs() / c.diff().abs().rolling(n).sum(), np.sign(c - c.shift(n)))
        # ADX (14)
        up, dn = h.High.diff(), -h.Low.diff()
        pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0), index=h.index).rolling(14).mean()
        mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0), index=h.index).rolling(14).mean()
        pdi, mdi = 100 * pdm / atr, 100 * mdm / atr
        adx = (100 * (pdi - mdi).abs() / (pdi + mdi)).rolling(14).mean()
        feats["ADX 14"] = (adx, np.sign(pdi - mdi))
        e20 = c.ewm(span=20 * 24).mean()
        feats["20日平均の傾き/ATR"] = ((e20 - e20.shift(24)).abs() / atr, np.sign(e20 - e20.shift(24)))
        e = c.ewm(span=48).mean()
        feats["2日平均の傾き/ATR"] = ((e - e.shift(6)).abs() / atr, np.sign(e - e.shift(6)))
        feats["荒さ (ATR/60日)"] = (atr / atr.rolling(24 * 60).median(), np.sign(c - c.shift(24)))
        from . import regime as rgm
        try:
            hh = h.copy(); hh["atr"] = atr
            lab = rgm.label(hh)
            feats["今のシステム (regime.py のトレンド)"] = ((lab == "trend").astype(float), np.sign(e20 - e20.shift(24)))
        except Exception as ex:
            print("(お題14) regime.py:", ex)
        dd = d.flow.resample("1h", label="left", closed="left").last().reindex(h.index)
        feats["流れ3日+半日 (そろっている)"] = ((dd != 0).astype(float), dd)

        def auc(x, yy):
            m = x.notna() & yy.notna()
            x, yy = x[m].values, yy[m].values
            if len(np.unique(yy)) < 2:
                return np.nan
            r = pd.Series(x).rank().values
            n1 = yy.sum(); n0 = len(yy) - n1
            return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        out, now = [], f"{_now():%Y-%m-%d %H:%M}"
        for nm, (x, sg) in feats.items():
            x = x.shift(0)
            thr = x[b].quantile(2 / 3) if x[b].nunique() > 2 else 0.5
            pick = x >= thr
            dir_ok = (np.sign(sg) == fdir)[pick & fdir.notna() & (fdir != 0)]
            yrs = h.index.year
            row = {"time_utc": now, "topic": 14, "ver": VER, "item": nm, "n": int(pick.sum()),
                   "build": _rd(auc(x[b], y[b]), 3), "check": _rd(auc(x[~b], y[~b]), 3),
                   "win_build": _rd(dir_ok[yrs[pick & fdir.notna() & (fdir != 0)] <= 2015].mean()),
                   "win_check": _rd(dir_ok[yrs[pick & fdir.notna() & (fdir != 0)] >= 2016].mean()),
                   "R": _rd(float(y[pick].mean()), 3)}
            out.append(row)
        # 今トレンドなら次もトレンドか (続きやすさ)
        _save_rows(out)
        rows = pd.DataFrame(out)
    for r in rows.sort_values("check", ascending=False).itertuples():
        L.append(f"- {r.item}: AUC 作る {r.build:.2f} / 確かめ {r.check:.2f}・上位1/3 と見た時に本当にトレンドだった割合 {r.R:.0%} (当てずっぽう 33%)・向き {r.win_build:.0%}/{r.win_check:.0%}")
    best = rows.sort_values("check", ascending=False).iloc[0]
    L.append("")
    L.append(f"→ 一番当たるのは『{best['item']}』(AUC {best['check']:.2f})。0.6 未満なら、先の相場の状態はほとんど予想できていない。"
             "その場合は『状態を当てる』より『状態が変わった時にすぐ合わせる』(決済を状態で変える・お題11) の方が効く")
    return L + [""]


# ------------------------------------------------------------------ お題15: テクニカルの診断 (何を足せば・何をしなければ) と、取れたはずの相場の再分析 (23年)
def topic15(cache, miss) -> list[str]:
    from . import weekend_lab as wl
    d, fams = cache["5min"]
    L = ["## お題15: テクニカルの診断 — 何を足せば・何をしなければ成果が上がるか (23年)", "",
         "各テクニカルを運用時間・本番の決済で動かし、(a) 足す: 絞り込み (相場・荒さ・流れの向き・時間帯) で1つに絞ると両方の期間でプラスになるもの、"
         "(b) しない: 外すと良くなる場面 (両方の期間でマイナス)、(c) 決済を変えると良くなるか、(d) 大きな波 (1時間足ATRの3倍) の始まり2時間に出た割合 (捕まえる力) と、"
         "出した合図のうち波の始まりだった割合 (正確さ)。", ""]
    rows = _done(15)
    if not len(rows):
        rg = regimes(d)
        lg = legs(d[["Open", "High", "Low", "Close"]])
        starts = lg.start.values.astype("datetime64[ns]")
        sides = lg.side.values
        out, now = [], f"{_now():%Y-%m-%d %H:%M}"
        for fam in fams:
            if fam.startswith(("新:", "課題:")):
                continue
            s = wl._apply(d, np.asarray(fams[fam]), OPS, "なし")
            t = _trades_side(d, s, wl.EXITS[EXIT_MAIN], miss)
            if len(t) < 100:
                continue
            t = _attrs(d, t, rg)
            base = _grp_stats(t)
            out.append({"time_utc": now, "topic": 15, "ver": VER, "item": fam, "regime": "全体", "exit": EXIT_MAIN, **base})
            for col in ("regime", "vol", "flow_dir", "session"):
                for v, g in t.groupby(col):
                    if len(g) >= 100 and v != "":
                        out.append({"time_utc": now, "topic": 15, "ver": VER, "item": fam, "regime": f"{col}={v}", "exit": EXIT_MAIN, **_grp_stats(g)})
            for exn, ex in wl.EXITS.items():
                if exn == EXIT_MAIN:
                    continue
                tt = _trades_side(d, s, ex, miss)
                if len(tt) >= 100:
                    out.append({"time_utc": now, "topic": 15, "ver": VER, "item": fam, "regime": "決済", "exit": exn, **_grp_stats(tt)})
            # 捕まえる力・正確さ
            et = d.index[np.nonzero(s)[0]].values.astype("datetime64[ns]")
            es = np.asarray(s)[np.nonzero(s)[0]]
            k = np.searchsorted(starts, et, side="right") - 1
            ok = (k >= 0) & (et - starts[np.clip(k, 0, None)] <= np.timedelta64(2, "h")) & (es == sides[np.clip(k, 0, None)])
            caught = len(np.unique(k[ok]))
            out.append({"time_utc": now, "topic": 15, "ver": VER, "item": fam, "regime": "波", "exit": "", "n": int(len(es)),
                        "R": _rd(caught / max(len(lg), 1)), "win": _rd(ok.mean() if len(ok) else np.nan)})
        _save_rows(out)
        rows = pd.DataFrame(out)
    if not len(rows):
        return L + ["(計算できない)", ""]
    for fam, x in rows.groupby("item"):
        b = x[x.regime == "全体"]
        if not len(b):
            continue
        b = b.iloc[0]
        wv = x[x.regime == "波"]
        line = f"**{fam}**: 全体 作る {b.build:+.3f} / 確かめ {b.check:+.3f}R 勝率 {b.win_build:.0%}/{b.win_check:.0%} ({b.n}回)"
        if len(wv):
            line += f"・波を捕まえた {wv.R.iat[0]:.0%}・合図の正確さ {wv.win.iat[0]:.0%}"
        sub = x[x.regime.str.contains("=", na=False)]
        add = sub[(sub.build > 0) & (sub.check > 0)].sort_values("check", ascending=False).head(2)
        drop = sub[(sub.build < b.build) & (sub.check < b.check) & (sub.check < 0)].sort_values("check").head(2)
        ex = x[(x.regime == "決済") & (x.build > 0) & (x.check > 0)].sort_values("check", ascending=False).head(1)
        parts = []
        if len(add):
            parts.append("足す: " + "・".join(f"{r.regime.split('=')[1]}だけ {r.check:+.3f}R" for r in add.itertuples()))
        if len(drop):
            parts.append("しない: " + "・".join(f"{r.regime.split('=')[1]} ({r.check:+.3f}R)" for r in drop.itertuples()))
        if len(ex):
            parts.append(f"決済: {ex.exit.iat[0]} にすると 作る {ex.build.iat[0]:+.3f} / 確かめ {ex.check.iat[0]:+.3f}R 勝率 {ex.win_check.iat[0]:.0%}")
        L.append(line + ("\n  - " + "\n  - ".join(parts) if parts else "\n  - 絞り込み・決済のどれでも両方プラスにならない (このテクニカル単独では成果が出にくい)"))
    return L + ["", "※1つの条件で絞った結果。組み合わせは お題10 (システムが考える課題) と Claude の課題で確かめる", ""]


# ------------------------------------------------------------------ お題16: Claude が考えた課題 (システムがその場で確かめる。お題10と同じ物差し)
CLAUDE_TASKS = [
    # 組織A・B をレンジで止めずに、レンジの時の入り方を変える
    {"形": "相場で絞る", "種類": "転換ライン3日+0.5日", "相場": "上昇トレンド", "荒さ": "どちらも", "絞り込み": "なし", "決済": "損1・2Rで建値・追4", "理由": "組織A をトレンドの時だけ (上)"},
    {"形": "相場で絞る", "種類": "転換ライン3日+0.5日", "相場": "下降トレンド", "荒さ": "どちらも", "絞り込み": "なし", "決済": "損1・2Rで建値・追4", "理由": "組織A をトレンドの時だけ (下)"},
    {"形": "相場で絞る", "種類": "転換ライン3日+0.5日", "相場": "レンジ", "荒さ": "どちらも", "絞り込み": "なし", "決済": "損1・利1", "理由": "組織A のレンジの時は利確を近く"},
    {"形": "相場で絞る", "種類": "転換ライン5日+1日", "相場": "レンジ", "荒さ": "どちらも", "絞り込み": "なし", "決済": "損1.5・利1", "理由": "組織B のレンジの時は利確を近く"},
    {"形": "相場で絞る", "種類": "2σ逆張り", "相場": "レンジ", "荒さ": "静か", "絞り込み": "流れ20日", "決済": "損1・利1", "理由": "静かなレンジで端から戻す"},
    {"形": "相場で絞る", "種類": "大台00・50で跳ね返る", "相場": "レンジ", "荒さ": "静か", "絞り込み": "流れ20日", "決済": "損1・利1", "理由": "大台で跳ね返るのはレンジで効くか"},
    {"形": "重なり", "A": "転換ライン3日+0.5日", "B": "スクイーズ抜け", "本数": 12, "絞り込み": "なし", "決済": "損1・2Rで建値・追4", "理由": "組織A に縮みからの抜けの確認を足す"},
    {"形": "重なり", "A": "転換ライン3日+0.5日", "B": "大台00・50を抜ける", "本数": 6, "絞り込み": "なし", "決済": "損1・2Rで建値・追4", "理由": "組織A に大台抜けの確認を足す"},
    {"形": "重なり", "A": "MACDの0越え", "B": "始まりの30分の勢い", "本数": 12, "絞り込み": "流れ3日+半日", "決済": "損1・2Rで建値・追4", "理由": "組織C に市場の始まりの勢いを足す"},
    {"形": "重なり", "A": "RSI押し目", "B": "転換ライン3日+0.5日", "本数": 24, "絞り込み": "流れ3日+半日", "決済": "損1・2Rで建値・追4", "理由": "組織A の後の押し目で入り直す"},
    # 2026-12-15 利用者『上昇三角・対称三角どおりに動いた。チャートパターンを週末研究に』(5分足、weekend_lab._triangle_fams)
    {"形": "相場で絞る", "種類": "三角持ち合い(上昇・下降)の抜け", "相場": "レンジ", "荒さ": "どちらも", "絞り込み": "なし", "決済": "損1・利1", "理由": "利用者の案: 三角持ち合いの抜け (レンジ・勝率を見る)"},
    {"形": "相場で絞る", "種類": "三角持ち合い(上昇・下降)の抜け", "相場": "上昇トレンド", "荒さ": "どちらも", "絞り込み": "なし", "決済": "損1・2Rで建値・追4", "理由": "利用者の案: 三角持ち合いの抜け (上昇トレンド)"},
    {"形": "相場で絞る", "種類": "三角持ち合い(上昇・下降)の抜け", "相場": "下降トレンド", "荒さ": "どちらも", "絞り込み": "なし", "決済": "損1・2Rで建値・追4", "理由": "利用者の案: 三角持ち合いの抜け (下降トレンド)"},
    {"形": "相場で絞る", "種類": "三角持ち合い(対称)の抜け", "相場": "レンジ", "荒さ": "どちらも", "絞り込み": "なし", "決済": "損1・利1", "理由": "利用者の案: 三角持ち合いの抜け (レンジ・勝率を見る)"},
    {"形": "相場で絞る", "種類": "三角持ち合い(対称)の抜け", "相場": "上昇トレンド", "荒さ": "どちらも", "絞り込み": "なし", "決済": "損1・2Rで建値・追4", "理由": "利用者の案: 三角持ち合いの抜け (上昇トレンド)"},
    {"形": "相場で絞る", "種類": "三角持ち合い(対称)の抜け", "相場": "下降トレンド", "荒さ": "どちらも", "絞り込み": "なし", "決済": "損1・2Rで建値・追4", "理由": "利用者の案: 三角持ち合いの抜け (下降トレンド)"},
    # 2026-12-13: 本番の組織A・B の決まりを少しずつ動かして、今より全部の物差しで良いものが無いか (本番の形で確かめる)
    *[{"形": "本番の組織", "組織": o, "決済": e, "理由": "本番の決済の近く " + json.dumps(e)} for o in ("A", "B")
      for e in ({"be": 1.5}, {"be": 3.0}, {"trail": 3.0}, {"trail": 5.0}, {"trail": 6.0}, {"sl": 1.2}, {"sl": 0.8}, {"be": 2.0, "trail": 5.0, "sl": 1.2})],
    *[{"形": "本番の組織", "組織": o, "出さない時間帯": w, "理由": "本番で弱い時間帯を探す"} for o in ("A", "B") for w in ("東京", "ロンドン", "NY")],
]


# ------------------------------------------------------------------ 本番の形で確かめる (2026-12-13 利用者『完全に有益であると判断できた物は取り入れよう』)
# 研究所の5分足の代わりの形では良く見えても、本番 (15分足・24時間・重ね入り) では逆になることがあった (journal/lab_memory.csv)。
# 本番の組織A・B を変える案は、必ずこの形で今の決まりと比べる。『完全に有益』= 作る・確かめる・2022年以降・1日のR・手数料2倍・1本遅れの
# すべてで今より良く、23年のうち半分以上の年で良く、最大下落が深くならない。完全に有益なものだけ採用の候補にし、それ以外は記憶 (lab_memory.csv) に残す
MEMORY = J("journal", "lab_memory.csv")
LIVE_ORGS = {"A": (3.0, 0.5), "B": (5.0, 1.0)}
LIVE_NOW = dict(sl=1.0, be=2.0, trail=4.0, hold=96)


def _live_bars(m1):
    d = m1.resample("15min", label="left", closed="left").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    c, hi, lo = d.Close, d.High, d.Low
    tr = pd.concat([hi - lo, (hi - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean(); d = d[d.atr > 0]
    d["jst_h"] = (d.index + pd.Timedelta(hours=9)).hour
    return d


def live_check(task: dict, m1, miss, cache: dict) -> dict:
    """task = {"形": "本番の組織", "組織": "A"/"B", "決済": {sl, be, trail} (省略は今のまま), "出さない時間帯": "東京"/"ロンドン"/"NY"/"欧州の昼" (省略可), "出さない相場": "上昇トレンド"/"下降トレンド"/"レンジ" (省略可)}"""
    from . import flowtiming as ft, zoo
    if "live15" not in cache:
        cache["live15"] = _live_bars(m1)
    d = cache["live15"]
    big, mid = LIVE_ORGS[task["組織"]]
    sig = ft.trendline_signal(d, big=big, mid=mid)
    jh = d.jst_h.values
    base_s = np.where((jh >= 10) | (jh < 1), sig, 0)
    s = base_s.copy()
    sess = task.get("出さない時間帯")
    if sess:
        if sess == "欧州の昼":
            x = (d.index + pd.Timedelta(minutes=15)).tz_convert("Europe/London"); h = x.hour + x.minute / 60
            m = np.asarray((h > 10) & (h <= 13))
        else:
            m = {"東京": (jh >= 9) & (jh < 15), "ロンドン": (jh >= 15) & (jh < 21), "NY": (jh >= 21) | (jh < 2)}[sess]
        s = np.where(m, 0, s)
    reg = task.get("出さない相場")
    if reg:
        if "rg15" not in cache:
            cache["rg15"] = regimes(d)
        s = np.where(cache["rg15"].regime.values == reg, 0, s)
    ex = dict(LIVE_NOW, **{k: float(v) for k, v in (task.get("決済") or {}).items() if k in ("sl", "be", "trail")})
    ex["hold"] = 96

    def run(sg, e, **kw):
        t = zoo.trades(d, sg, e, stack=True, miss=miss, **kw)
        y = t.entry.dt.year
        eq = t.R.cumsum()
        return {"n": len(t), "build": t.R[y <= 2015].mean(), "check": t.R[y >= 2016].mean(), "r22": t.R[y >= 2022].mean(),
                "dayR": t.R.sum() / (y.nunique() * 250), "mdd": float((eq - eq.cummax()).min()), "win": (t.R > 0.05).mean(), "yr": t.groupby(y).R.sum()}
    now_, new = run(base_s, LIVE_NOW), run(s, ex)
    # flat_cost の単位は pips。2026-12-24 修正: 0.006 (= ほぼ手数料なし) を渡していて、『手数料2倍』の確かめになっていなかった
    c2n, c2 = run(base_s, LIVE_NOW, flat_cost=0.6)["dayR"], run(s, ex, flat_cost=0.6)["dayR"]
    dln, dl = run(np.r_[0, base_s[:-1]], LIVE_NOW)["dayR"], run(np.r_[0, s[:-1]], ex)["dayR"]
    yb = (new["yr"].reindex(now_["yr"].index).fillna(0) - now_["yr"])
    # 止める案は平均Rではなく『1日のR (合計)』で比べる (止めた分のチャンスを数に入れる)
    ok = {"作る": new["build"] * new["n"] >= now_["build"] * now_["n"] if (sess or reg) else new["build"] > now_["build"],
          "確かめ": new["check"] * new["n"] >= now_["check"] * now_["n"] if (sess or reg) else new["check"] > now_["check"],
          "2022-": new["r22"] > now_["r22"] if not (sess or reg) else True,
          "1日のR": new["dayR"] > now_["dayR"], "手数料2倍": c2 > c2n, "1本遅れ": dl > dln,
          "年": (yb > 0).sum() * 2 > len(yb), "最大下落": new["mdd"] >= now_["mdd"]}
    full = all(ok.values())
    return {"now": now_, "new": new, "ok": ok, "full": full,
            "line": (f"本番の組織{task['組織']}: 1日のR {now_['dayR']:+.3f}→{new['dayR']:+.3f}・作る {now_['build']:+.3f}→{new['build']:+.3f}・確かめ "
                     f"{now_['check']:+.3f}→{new['check']:+.3f}・勝率 {now_['win']:.0%}→{new['win']:.0%}・最大下落 {now_['mdd']:.0f}→{new['mdd']:.0f}R・"
                     f"良い年 {(yb > 0).sum()}/{len(yb)} → " + ("◎ 完全に有益 (採用の候補)" if full else "× " + "・".join(k for k, v in ok.items() if not v) + " で今に負ける"))}


def remember(source: str, item: str, verdict: str, why: str):
    from . import jlog
    row = [{"date": f"{_now() + pd.Timedelta(hours=9):%Y-%m-%d}", "source": source, "item": item[:120], "verdict": verdict, "why": why[:400]}]
    jlog.append(MEMORY, row) if os.path.exists(MEMORY) else pd.DataFrame(row).to_csv(MEMORY, index=False)


def memory_text(n=40) -> str:
    if not os.path.exists(MEMORY):
        return "まだ無い"
    m = pd.read_csv(MEMORY).tail(n)
    return "\n".join(f"- [{r.verdict}] {r.item}: {str(r.why)[:140]}" for r in m.itertuples())


# ---- お題17 (2026-12-16 利用者の指示: 朝8時に買うと、8時の1分足の高値を何分で上回るか。週末研究に追加) ----
# チャットで出した数字: 8時の高値を上回るまで 中央値3分・5分以内60%・1時間以内88% (2004〜2026, Bid)。
# ただし値がでたらめに動いても近くの高値はすぐ越えるので、他の時刻と比べないと有益かどうか分からない。
# 確かめること: (1) 各時刻 (日本時間 0〜23時の00分の足) で同じ数字 (2) 高値を越える前にどれだけ下がるか
# (3) 手数料込みで、次の足の始値で買い・その足の高値+1pipで利確・安値−1pipで損切り・60分で手じまい の成績
COST17 = 0.003          # 往復0.2pips + 滑り0.1pips (円)
PIP = 0.01


def topic17(m1) -> list[str]:
    x = m1.copy()
    x.index = x.index.tz_convert("Asia/Tokyo")
    t = x.index.values
    H, Lo, O, C = (x[k].values for k in ("High", "Low", "Open", "Close"))
    st = np.where(x.index.minute == 0)[0]
    st = st[st + 1 < len(x)]
    hrs = x.index.hour.values[st]
    rows_hit, trades = [], []
    for i in st:
        j = np.searchsorted(t, t[i] + np.timedelta64(240, "m"))
        w = H[i + 1:j]
        if len(w) < 30:
            continue
        hit = np.nonzero(w > H[i])[0]
        mins = (t[i + 1 + hit[0]] - t[i]) / np.timedelta64(1, "m") if len(hit) else np.nan
        e = O[i + 1]
        lo_before = Lo[i + 1:i + 2 + hit[0]].min() if len(hit) else Lo[i + 1:j].min()
        rows_hit.append((x.index[i], mins, (e - lo_before) / PIP))
        # 取引: 次の足の始値で買い (Bid + 手数料)、利確 高値+1pip・損切り 安値−1pip・60分で手じまい
        tp, sl = H[i] + PIP, Lo[i] - PIP
        risk = e + COST17 - sl
        if risk <= 0:
            continue
        k1 = min(i + 61, len(x))
        out = C[k1 - 1]
        for k in range(i + 1, k1):
            if Lo[k] <= sl:          # 同じ足で両方に触れたら損切りを先とする (甘く見ない)
                out = sl; break
            if H[k] >= tp:
                out = tp; break
        trades.append((x.index[i + 1], (out - e - COST17) / risk))
    hs = pd.DataFrame(rows_hit, columns=["entry", "mins", "mae"])
    hs["hour"] = hs.entry.dt.hour
    tr = pd.DataFrame(trades, columns=["entry", "R"])
    tr["hour"] = tr.entry.dt.hour
    tr["entry"] = tr.entry.dt.tz_convert("UTC")
    now = f"{_now():%Y-%m-%d %H:%M}"
    rows, tab = [], []
    for h in range(24):
        a, b = hs[hs.hour == h], tr[tr.hour == h]
        if len(a) < 200 or len(b) < 200:
            continue
        g = _grp_stats(b)
        r = {"time_utc": now, "topic": 17, "ver": VER, "item": f"{h}時の足の高値 (日本時間)", "exit": "利確 高値+1pip・損切り 安値−1pip・60分",
             **g, "mfe_med": _rd(a.mins.median(), 1), "mfe_05": _rd((a.mins <= 5).mean()), "mfe_1": _rd((a.mins <= 60).mean()),
             "stop_rate": _rd(a.mae.median(), 2)}
        rows.append(r)
        tab.append((h, r))
    _save_rows(rows)
    L = ["## お題17: 朝8時に買うと、8時の1分足の高値を何分で上回るか (他の時刻と比べる)", "",
         "各時刻の00分の1分足について: 高値を上回るまでの分 (中央値)・5分以内/1時間以内の割合・上回る前に入値から下がった幅 (中央値 pips)。",
         "取引は 次の足の始値で買い、その足の高値+1pipで利確・安値−1pipで損切り・60分で手じまい (手数料込み、R=損切り幅)。作る (〜2015) / 確かめる (2016〜)", "",
         "| 時刻 | 中央値(分) | 5分以内 | 1時間以内 | 越える前の下げ(pips) | 取引数 | 平均R 作る | 平均R 確かめ | 勝率 確かめ |",
         "|---|---|---|---|---|---|---|---|---|"]
    for h, r in tab:
        f = lambda v, p=False: "-" if v is None else (f"{v:.0%}" if p else f"{v:+.3f}")
        L.append(f"| {'**8時**' if h == 8 else f'{h}時'} | {r['mfe_med']} | {r['mfe_05']:.0%} | {r['mfe_1']:.0%} | {r['stop_rate']} | {r['n']} | "
                 f"{f(r['build'])} | {f(r['check'])} | {f(r['win_check'], True)} |")
    r8 = dict(tab).get(8)
    if r8:
        others = [r["check"] for h, r in tab if h != 8 and r["check"] is not None]
        good = (r8["build"] or -1) > 0 and (r8["check"] or -1) > 0 and r8["check"] > np.median(others)
        L += ["", f"判定: 8時は {'両方の期間でプラスで、他の時刻の真ん中より良い (候補。通知に使うかは利用者に相談)' if good else '他の時刻と比べて特別な有利さは確認できない'}"]
        remember("お題17 朝8時の高値越え", "8時の足の高値を越える買い", "採用の候補" if good else "不採用",
                 f"確かめ {r8['check']}R・作る {r8['build']}R・他の時刻の中央値 {np.median(others):+.3f}R")
    return L + [""]


# ---- お題18 (2026-12-16 利用者: 『どこかの時間で5pipsだけ利確目標とした場合の勝率が知りたい。8時がその日の最高値になることはほぼ無い。
# 最高値が出づらい時間に買い、最安値が出づらい時間に売ればいい説。その逆も』) ----
# 1日は日本時間7時 (NY の終わり) から翌7時。(1) その日の最高値・最安値が出た時刻の割合 (2) 各時刻の00分の次の足の始値で
# 買い/売り、利確5pips・損切り 5/10/20pips・8時間で手じまい の勝率と平均 pips (手数料込み)。作る (〜2015) / 確かめる (2016〜)
TP18, SLS18, HOLD18 = 5, (5, 10, 20), 480


def _first(mask):
    return int(np.argmax(mask)) if mask.any() else -1


def topic18(m1) -> list[str]:
    x = m1.copy()
    x.index = x.index.tz_convert("Asia/Tokyo")
    t, H, Lo, O, C = x.index.values, x.High.values, x.Low.values, x.Open.values, x.Close.values
    hr = x.index.hour.values
    # (1) 最高値・最安値が出た時刻
    day = (x.index - pd.Timedelta(hours=7)).normalize()
    g = pd.DataFrame({"h": H, "l": Lo, "hr": hr, "d": day})
    hi_hr = g.loc[g.groupby("d").h.idxmax(), "hr"].value_counts(normalize=True)
    lo_hr = g.loc[g.groupby("d").l.idxmin(), "hr"].value_counts(normalize=True)
    # (2) 5pips 利確の取引
    st = np.where(x.index.minute == 0)[0]
    st = st[st + 2 < len(x)]
    res = []
    for i in st:
        j = min(np.searchsorted(t, t[i] + np.timedelta64(HOLD18, "m")), len(x))
        e = O[i + 1]
        h, l = H[i + 1:j], Lo[i + 1:j]
        if len(h) < 60:
            continue
        for side in (1, -1):
            buy = side > 0
            ein = e + COST17 if buy else e - COST17           # 手数料を入値に乗せる
            k_tp = _first(h >= ein + TP18 * PIP) if buy else _first(l <= ein - TP18 * PIP)
            for sl in SLS18:
                k_sl = _first(l <= ein - sl * PIP) if buy else _first(h >= ein + sl * PIP)
                if k_tp >= 0 and (k_sl < 0 or k_tp < k_sl):   # 同じ足で両方なら損切りを先 (甘く見ない)
                    p = TP18
                elif k_sl >= 0:
                    p = -sl
                else:
                    p = (C[j - 1] - ein) / PIP * side
                res.append((x.index[i + 1], hr[i], side, sl, p))
    r = pd.DataFrame(res, columns=["entry", "hour", "side", "sl", "pips"])
    r["y"] = r.entry.dt.year
    now = f"{_now():%Y-%m-%d %H:%M}"
    rows, L = [], ["## お題18: 時刻ごとの 5pips 利確の勝率 (最高値・最安値の出にくい時刻に入る説)", "",
                   "1日は日本時間7時〜翌7時。各時刻の00分の次の足の始値で入り、利確5pips・損切り 5/10/20pips・8時間で手じまい。手数料・滑り 0.3pips 込み。"
                   "勝率と平均pipsを 作る (〜2015) / 確かめる (2016〜) で出す。損切り10pipsの表を載せ、全部は journal/lab_topics.csv", ""]
    best = []
    for sl in SLS18:
        for side in (1, -1):
            for h in range(24):
                a = r[(r.sl == sl) & (r.side == side) & (r.hour == h)]
                if len(a) < 300:
                    continue
                b, c = a[a.y <= 2015], a[a.y >= 2016]
                q = {"time_utc": now, "topic": 18, "ver": VER, "item": f"{h}時に{'買い' if side > 0 else '売り'}",
                     "exit": f"利確5pips・損切り{sl}pips・8時間", "n": len(a), "R": _rd(a.pips.mean(), 3),
                     "win": _rd((a.pips > 0).mean()), "build": _rd(b.pips.mean(), 3), "check": _rd(c.pips.mean(), 3),
                     "win_build": _rd((b.pips > 0).mean()), "win_check": _rd((c.pips > 0).mean()),
                     "mfe_05": _rd(hi_hr.get(h, 0.0)), "mfe_1": _rd(lo_hr.get(h, 0.0))}
                rows.append(q)
                if q["build"] > 0 and q["check"] > 0:
                    best.append(q)
    _save_rows(rows)
    L += ["| 時刻 | その日の最高値が出た割合 | 最安値が出た割合 | 買い 勝率 作る/確かめ | 買い 平均pips 確かめ | 売り 勝率 作る/確かめ | 売り 平均pips 確かめ |",
          "|---|---|---|---|---|---|---|"]
    for h in range(24):
        q = {s: next((z for z in rows if z["item"] == f"{h}時に{s}" and "損切り10pips" in z["exit"]), None) for s in ("買い", "売り")}
        if not all(q.values()):
            continue
        f = lambda z: f"{z['win_build']:.0%}/{z['win_check']:.0%} | {z['check']:+.2f}"
        L.append(f"| {h}時 | {hi_hr.get(h, 0):.1%} | {lo_hr.get(h, 0):.1%} | {f(q['買い'])} | {f(q['売り'])} |")
    L += ["", "両方の期間で平均pipsがプラスのもの (候補。本番の決まりに入れるかは『完全に有益』の物差しと利用者への相談で):"]
    L += [f"- {z['item']} {z['exit']}: 勝率 {z['win_build']:.0%}/{z['win_check']:.0%}・平均 {z['build']:+.2f}/{z['check']:+.2f} pips" for z in best] or ["- 無し"]
    remember("お題18 5pips利確×時刻", "最高値・最安値の出にくい時刻に入る", "保留 (候補あり、本番と同じ形で確かめる)" if best else "不採用",
             f"両期間プラス {len(best)}個 / {len(rows)}個")
    return L + [""]


# ---- お題19 (2026-12-16 利用者: 論文 Gu・Kelly・Xiu『Empirical Asset Pricing via Machine Learning』(RFS 2020) を見て
# 『正直怪しいけど、これも週末に追加しといて』) ----
# 論文の考え方 (単純な特徴量を木のモデルで組み合わせる・学習/調整/検証の3つに分ける) をドル円1時間足に当てる。
# 特徴量はその時点までの値だけ: 1〜120時間のリターン・荒さ・直近の高安の中の位置・時刻・曜日。
# 目的: 次の1時間 (次の足の始値→終値) が上か下か。学習 〜2012 / 調整 2013〜2015 (止める回数と入る強さを決める) / 確かめる 2016〜
# 取引: 確かめる期間で、調整で決めた強さ以上の時だけ1時間持つ。手数料・滑り 0.3pips 込み。適当に入る場合と比べる


def _feat19(h: pd.DataFrame) -> pd.DataFrame:
    c = h.Close
    r1 = np.log(c).diff()
    f = pd.DataFrame(index=h.index)
    for k in (1, 3, 6, 12, 24, 72, 120):
        f[f"ret{k}"] = np.log(c / c.shift(k))
    for k in (24, 120):
        f[f"vol{k}"] = r1.rolling(k).std()
        hi, lo = h.High.rolling(k).max(), h.Low.rolling(k).min()
        f[f"pos{k}"] = (c - lo) / (hi - lo).replace(0, np.nan)
    f["rng1"] = (h.High - h.Low) / (f.vol24 * c)
    f["ret_z"] = f.ret24 / (f.vol120 * np.sqrt(24))
    jst = h.index.tz_convert("Asia/Tokyo")
    f["hour"], f["dow"] = jst.hour, jst.dayofweek
    return f


def topic19(m1) -> list[str]:
    import lightgbm as lgb
    h = m1.resample("1h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    f = _feat19(h)
    nxt = (h.Close.shift(-1) - h.Open.shift(-1)) / PIP            # 次の足の始値で入り、その足の終値で出る (pips)
    d = f.assign(y=(nxt > 0).astype(int), pips=nxt).dropna()
    yr = d.index.year
    tr, va, te = d[yr <= 2012], d[(yr >= 2013) & (yr <= 2015)], d[yr >= 2016]
    X = list(f.columns)
    m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.02, num_leaves=15, min_child_samples=500, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)
    m.fit(tr[X], tr.y, eval_set=[(va[X], va.y)], callbacks=[lgb.early_stopping(100, verbose=False)])
    pv, pt = m.predict_proba(va[X])[:, 1], m.predict_proba(te[X])[:, 1]

    def pnl(p, s, th):
        side = np.where(p > 0.5 + th, 1, np.where(p < 0.5 - th, -1, 0))
        k = side != 0
        return side[k] * s.pips.values[k] - COST17 / PIP, s.index[k]

    # 入る強さは調整の期間だけで決める (確かめる期間は見ない)
    ths = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08]
    sc = {th: (pnl(pv, va, th)[0].mean() if len(pnl(pv, va, th)[0]) >= 300 else -np.inf) for th in ths}
    th = max(sc, key=sc.get)
    p_te, idx = pnl(pt, te, th)
    rng = np.random.default_rng(0)
    rnd = [np.mean(rng.choice([-1, 1], len(te)) * te.pips.values - COST17 / PIP) for _ in range(200)]
    acc = ((pt > 0.5) == (te.y.values == 1)).mean()
    by_y = pd.Series(p_te, index=idx).groupby(idx.year).mean()
    v_p = pnl(pv, va, th)[0]
    imp = pd.Series(m.feature_importances_, index=X).sort_values(ascending=False)
    good = len(p_te) >= 300 and p_te.mean() > 0 and v_p.mean() > 0 and p_te.mean() > np.percentile(rnd, 95)
    now = f"{_now():%Y-%m-%d %H:%M}"
    _save_rows([{"time_utc": now, "topic": 19, "ver": VER, "item": "勾配ブースティング 1時間足の向き", "exit": f"1時間・強さ{th}",
                 "n": len(p_te), "R": _rd(p_te.mean(), 3), "win": _rd((p_te > 0).mean()), "build": _rd(v_p.mean(), 3),
                 "check": _rd(p_te.mean(), 3), "win_build": _rd((v_p > 0).mean()), "win_check": _rd((p_te > 0).mean()),
                 "random_R": _rd(float(np.mean(rnd)), 3), "candidate": bool(good)}])
    remember("お題19 論文 Gu・Kelly・Xiu の機械学習", "勾配ブースティングで1時間足の向き", "保留 (候補、本番と同じ形で確かめる)" if good else "不採用",
             f"確かめ {p_te.mean():+.2f}pips/回・向きの正解率 {acc:.1%}・プラスの年 {(by_y > 0).sum()}/{len(by_y)}")
    return ["## お題19: 機械学習で1時間足の向き (論文 Gu・Kelly・Xiu 2020 の考え方をドル円に)", "",
            "特徴量 (リターン・荒さ・高安の中の位置・時刻・曜日) を勾配ブースティングで組み合わせ、次の1時間の上下を予測。学習 〜2012 / 調整 2013〜2015 / 確かめる 2016〜。手数料・滑り 0.3pips 込み", "",
            f"- 木の数 {m.best_iteration_}・入る強さ {th} (調整の期間で決めた)",
            f"- 確かめる期間の向きの正解率 {acc:.1%} (全部の時間)",
            f"- 取引: 調整 {len(v_p)}回 平均 {v_p.mean():+.2f}pips 勝率 {(v_p > 0).mean():.0%} / 確かめ {len(p_te)}回 平均 {p_te.mean():+.2f}pips 勝率 {(p_te > 0).mean():.0%}",
            f"- 適当に入った場合 平均 {np.mean(rnd):+.2f}pips (上位5% {np.percentile(rnd, 95):+.2f})・確かめる期間でプラスの年 {(by_y > 0).sum()}/{len(by_y)}",
            f"- 効いた特徴量: {', '.join(imp.index[:5])}",
            f"- 判定: {'候補 (本番と同じ形で確かめてから利用者に相談)' if good else '有利さは確認できない'}", ""]
