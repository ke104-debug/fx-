"""方向の会議の「逆に動いたら中立に戻す」案 (案B) を23年の日足で確かめる (2026-12-13、研究だけ)。
利用者『aifxにおいて、制度向上につながると判断されたなら許可する』。reports/meeting_bias.md の案Bを、本番に入れる前に長い期間で確かめる。
- 会議の向き: 毎日 日本時間10時に、今の重み (config/org_weights.json) と今の決め方 (fxpred/org/meeting.decide、根拠1つなら中立も含む) で出す。
  23年の履歴がある担当だけ (AI・ニュースなどの担当は入らない)
- ドル円: data-m1 ブランチの1分足から作った1時間足の、日本時間10時の値
- 当たり: 向きを出した日の、1日後・5日後 (営業日) の10時の値段で見る。平均の値幅 (pips) も見る
- 決まりの候補は先に決めた分だけ試す (逆に 20/30/50/100 pips 動いたら中立、3/5/10 日たったら中立)
- 作る期間 2004〜2015・確かめる期間 2016〜・2022〜 に分けて、どの期間でも良くなるものだけ「精度が上がる」とする
使い方: python tools/meeting_b_check.py  (data/m1 に data-m1 ブランチの1分足、ネットで Yahoo と FRED が必要) → reports/meeting_b_check.md"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fxpred import m1data  # noqa: E402
from fxpred.org import analysts as an, data as dt, meeting  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "reports", "meeting_b_check.md")
PERIODS = [("作る 2004〜2015", "2004-01-01", "2015-12-31"), ("確かめ 2016〜", "2016-01-01", "2100-01-01"),
           ("2022〜", "2022-01-01", "2100-01-01")]
RULES = [("今のまま", None, None)] + [(f"逆に{x}pips動いたら中立", x, None) for x in (20, 30, 50, 100)] + \
        [(f"{n}日たったら中立", None, n) for n in (3, 5, 10)]


def verdicts(b: pd.DataFrame):
    out, ov = [], []
    for _, r in b.iterrows():
        ops = [{"name": k, "bias": float(v)} for k, v in r.items() if pd.notna(v)]
        res = meeting.decide(ops)
        out.append({"買い寄り": 1, "売り寄り": -1}.get(res["verdict"], 0))
        ov.append(res["overall"])
    return pd.Series(out, index=b.index, dtype=float), ov


def apply_rule(s: np.ndarray, p: np.ndarray, x_pips, n_days) -> np.ndarray:
    sig = s.copy()
    cur, start, age, off = 0.0, None, 0, False
    for i in range(len(s)):
        if s[i] != cur:
            cur, start, age, off = s[i], p[i], 0, False
        else:
            age += 1
        if cur != 0 and not off:
            if x_pips is not None and (p[i] - start) * cur * 100 <= -x_pips:
                off = True
            if n_days is not None and age >= n_days:
                off = True
        if off:
            sig[i] = 0.0
    return sig


def stats(sig, p, f1, f5, mask) -> dict:
    k = (sig != 0) & mask
    d = {"days": int(k.sum())}
    for nm, f in (("1日", f1), ("5日", f5)):
        kk = k & ~np.isnan(f)
        mv = (f[kk] - p[kk]) * 100 * sig[kk]
        d[nm + "当たり"] = float((mv > 0).mean()) if kk.sum() else np.nan
        d[nm + "平均"] = float(mv.mean()) if kk.sum() else np.nan
    # 張り付きの回数と長さ (同じ向きが続いた日数)
    runs, cur, ln = [], 0, 0
    for v in sig[mask]:
        if v != 0 and v == cur:
            ln += 1
        else:
            if cur != 0:
                runs.append(ln)
            cur, ln = v, 1
    if cur != 0:
        runs.append(ln)
    d["回数"] = len(runs)
    d["長さ"] = float(np.mean(runs)) if runs else 0.0
    return d


def main():
    m1 = m1data.load()
    if m1.empty:
        sys.exit("data/m1 に1分足がない")
    h1 = m1data.resample(m1, "1h")
    uj = dt.usdjpy_jst10(h1)
    uj = uj[uj.index >= "2004-01-01"]
    raw = dt.fetch(start="2003-01-01", max_age_h=0)
    x = dt.at_jst10(raw, uj.index)
    b = an.features(x, uj, None)
    print("材料の列 (値のある日数):", {c: int(raw[c].notna().sum()) for c in raw.columns})
    print("担当の意見 (値のある日数):", {c: int(b[c].notna().sum()) for c in b.columns})
    s, ov = verdicts(b)
    print("総合点の分布:", pd.Series(ov).describe().round(3).to_dict())
    s = s.values
    ov = np.asarray(ov, dtype=float)
    # 総合点だけの向き (根拠1つで中立にする前)。保有中の見張り (fxpred/positions.py) は総合点 ±0.25 で「会議が逆向き」と知らせる
    s_raw = np.where(ov >= 0.25, 1.0, np.where(ov <= -0.25, -1.0, 0.0))
    p = uj.values
    f1 = np.r_[p[1:], [np.nan]]
    f5 = np.r_[p[5:], [np.nan] * 5]
    idx = uj.index
    rows = []
    for which, ss in (("会議の向き", s), ("総合点だけの向き", s_raw)):
        for nm, xp, nd in RULES:
            sig = apply_rule(ss, p, xp, nd)
            for pn, a, z in PERIODS:
                m = (idx >= a) & (idx <= z)
                rows.append({"向きの元": which, "決まり": nm, "期間": pn, **stats(sig, p, f1, f5, np.asarray(m))})
    allr = pd.DataFrame(rows)
    r = allr[allr.向きの元 == ("会議の向き" if (s != 0).sum() else "総合点だけの向き")].drop(columns="向きの元")
    base = r[r.決まり == "今のまま"].set_index("期間")
    good = []
    for nm in r.決まり.unique():
        if nm == "今のまま":
            continue
        t = r[r.決まり == nm].set_index("期間")
        ok = all((t.loc[pn, "5日平均"] > base.loc[pn, "5日平均"]) and (t.loc[pn, "1日平均"] >= base.loc[pn, "1日平均"] - 0.05)
                 for pn, _, _ in PERIODS)
        if ok:
            good.append(nm)
    L = ["# 方向の会議の「逆に動いたら中立に戻す」案を23年で確かめた", "",
         "利用者『aifxにおいて、制度向上につながると判断されたなら許可する』。reports/meeting_bias.md の案B。研究だけで、本番は変えていない。", "",
         f"- 期間 {idx[0]:%Y-%m-%d}〜{idx[-1]:%Y-%m-%d}、{len(idx)}日。毎日 日本時間10時に、今の重みと今の決め方で会議の向きを出した (23年の履歴がある担当だけ)",
         f"- 今のままの会議が向きを出した日 {int((s != 0).sum())}日 (買い {int((s > 0).sum())}・売り {int((s < 0).sum())})",
         "- 当たり = 向きを出した日の1日後・5日後の10時の値段がその向きに動いた割合。平均 = 向きに沿った動きの平均 (pips、+なら会議の向きに動いた)",
         "- 決まりの候補は先に決めた7つだけ。どの期間でも5日後の平均が今のままより良く、1日後も悪くならないものだけ「精度が上がる」とした", ""]
    L.append(f"- 今の重みで重みを持つ担当: {', '.join(k for k, v in meeting.weights().items() if v > 0)}")
    L.append(f"- 総合点が ±0.25 を超えた日 {int((s_raw != 0).sum())}日 (買い {int((s_raw > 0).sum())}・売り {int((s_raw < 0).sum())})")
    if not (s != 0).sum():
        L.append("- 今の重みでは、重みを持つ担当がどちらも米国の金利から作った材料なので『根拠が1つ』になり、会議の向きは23年間ずっと中立になる。"
                 "下の表は代わりに『総合点だけの向き』(根拠1つで中立にする前の向き。保有中の見張りが使う向き) で確かめたもの")
    L.append("")
    L.append("| 決まり | 期間 | 向きの日数 | 張り付きの回数 | 平均の長さ (日) | 1日後の当たり | 1日後の平均 | 5日後の当たり | 5日後の平均 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for _, q in r.iterrows():
        L.append(f"| {q.決まり} | {q.期間} | {q.days} | {q.回数} | {q.長さ:.1f} | {q['1日当たり']:.1%} | {q['1日平均']:+.1f} | {q['5日当たり']:.1%} | {q['5日平均']:+.1f} |")
    L += ["", "## 判定", ""]
    L.append("- どの期間でも良くなった決まり: " + ("・".join(good) if good else "なし"))
    bb = base.loc["確かめ 2016〜"]
    L.append(f"- 今のままの会議 (確かめ 2016〜): 5日後の当たり {bb['5日当たり']:.1%}・平均 {bb['5日平均']:+.1f}pips")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(L) + "\n")
    allr.to_csv(OUT.replace(".md", ".csv"), index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
