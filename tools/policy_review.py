"""過去の問題と対策・方針の振り返りに使った数字を、記録から出し直す (2026-12-13 利用者『現状のシステムに起こった問題や過去の問題を参照して解決法と方針があっていたのかのチェックを進めよう』)。
読むだけ。設定・ルールは変えない。結果は reports/policy_review.md の付録に貼る。
  python tools/policy_review.py
"""
import json
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
J = lambda *p: os.path.join(ROOT, *p)


def _org():
    d = pd.read_csv(J("journal", "org.csv"))
    d["time_utc"] = pd.to_datetime(d.time_utc, utc=True)
    d = d.sort_values("time_utc").reset_index(drop=True)
    u = d.drop_duplicates("time_utc", keep="last").set_index("time_utc").price
    for h in (4, 24):
        fut = u.reindex(d.time_utc + pd.Timedelta(hours=h), method="nearest", tolerance=pd.Timedelta(minutes=45)).values
        d[f"r{h}"] = (fut - d.price.values) * 100
    return d


def meeting_periods(d):
    cuts = [("11/24〜11/30 08:30 (修正前)", "2026-11-24", "2026-11-30 08:30"),
            ("11/30 08:30〜12/04 (根拠2つ未満は中立)", "2026-11-30 08:30", "2026-12-05"),
            ("12/05〜12/07 (重みの自動変更の後)", "2026-12-05", "2026-12-08"),
            ("12/08〜", "2026-12-08", "2027-01-01")]
    print("| 期間 | 記録 | 売り寄り | 買い寄り | 中立 | 全体の点の平均 | 向きを出した時の当たり 4時間後 / 24時間後 | 値段 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, a, b in cuts:
        s = d[(d.time_utc >= pd.Timestamp(a, tz="UTC")) & (d.time_utc < pd.Timestamp(b, tz="UTC"))]
        if s.empty:
            continue
        v = s.verdict.value_counts()
        side = s.verdict.map({"買い寄り": 1, "売り寄り": -1}).fillna(0)
        hits = []
        for h in (4, 24):
            k = (side != 0) & s[f"r{h}"].notna()
            hits.append(f"{(np.sign(s[f'r{h}'][k]) == side[k]).mean():.0%} ({int(k.sum())}回)" if k.sum() else "—")
        print(f"| {name} | {len(s)} | {v.get('売り寄り', 0)} | {v.get('買い寄り', 0)} | {v.get('中立', 0)} | {s.overall.mean():+.2f} | "
              f"{' / '.join(hits)} | {s.price.iloc[0]:.2f}→{s.price.iloc[-1]:.2f} |")


def reweight_check(d):
    """review.py の重みの自動変更を、重ならない数え方 (1日1回) と変更後の記録で確かめ直す"""
    dec = pd.read_csv(J("journal", "org_decisions.csv"))

    def st(sub, c):
        a = pd.to_numeric(sub[c], errors="coerce")
        k = a.notna() & sub.r24.notna() & (a != 0)
        n = int(k.sum())
        if not n:
            return 0, np.nan, np.nan
        return n, (np.sign(a[k]) == np.sign(sub.r24[k])).mean(), (np.sign(a[k]) * sub.r24[k]).mean()

    print("| 日 | 担当 | 変更 | 変更前の記録 (毎時で数えた) | 1日1回で数えると | 偶然で出る確率 | 変更後の記録 |")
    print("|---|---|---|---|---|---|---|")
    for x in dec.itertuples():
        cut = pd.Timestamp(x.date + " 00:00", tz="Asia/Tokyo").tz_convert("UTC")
        pre, post = d[d.time_utc < cut], d[d.time_utc >= cut]
        n, h, p = st(pre, x.name)
        daily = pre[(pre.time_utc.dt.hour == 1) & (pre.time_utc.dt.minute < 30)].drop_duplicates("time_utc")
        dn, dh, _ = st(daily, x.name)
        hit = int(round(dh * dn)) if dn else 0
        pb = sum(math.comb(dn, k) for k in range(hit, dn + 1)) / 2 ** dn if dn else 1.0
        pn, ph, pp = st(post, x.name)
        after = f"{pn}回 {ph:.0%} {pp:+.1f}pips" if pn else "まだ無し"
        print(f"| {x.date} | {x.name.split('|')[-1]} | {x.before}→{x.after} | {n}回 {h:.0%} {p:+.1f}pips | {dn}回 {dh:.0%} | {pb:.0%} | {after} |")


def groq_fail():
    g = pd.read_csv(J("journal", "groq_usage.csv"))
    g["d"] = g.time_utc.str[:10]
    t = g.assign(fail=g.outcome != "ok").groupby("d").fail.agg(["size", "sum"]).tail(14)
    print("| 日 (UTC) | 呼んだ | 失敗 |")
    print("|---|---|---|")
    for dd, r in t.iterrows():
        print(f"| {dd} | {r['size']} | {r['sum']} |")


def issues():
    i = pd.read_csv(J("journal", "issues.csv"))
    a = i[i.check.str.startswith("AI の全体")]
    print(f"- 台帳の行: {len(i)}。うち『AI の全体の見直し』{len(a)} (そのうち『AI を呼べなかった』{int(a.detail.str.contains('呼べなかった').sum())})")
    print("- 多い点検: " + "、".join(f"{k} {v}" for k, v in i.check.value_counts().head(6).items()))
    km = json.load(open(J("config", "known_mistakes.json")))
    print(f"- 過去のミスの一覧: {len(km)}件、最後は {km[-1]['id']} ({km[-1]['date']})")


def live():
    c = pd.read_csv(J("journal", "closed.csv"))
    c["org"] = c.id.str.split("-").str[0]
    c["R"] = c.pips / c.risk_pips
    s = c[~c.org.isin(["U", "H4", "GT", "GTB", "TLB"])].dropna(subset=["R"])
    print("| 部 (記録の名前) | 回数 (送った + 仮・紙の上) | 合計R | 平均R | 勝ち |")
    print("|---|---|---|---|---|")
    for o, g in s.groupby("org"):
        print(f"| {o} | {len(g)} | {g.R.sum():+.2f} | {g.R.mean():+.2f} | {(g.R > 0).mean():.0%} |")


if __name__ == "__main__":
    d = _org()
    print("## 方向の会議の期間ごとの結論\n")
    meeting_periods(d)
    print("\n## 重みの自動変更 (fxpred/org/review.py) の確かめ直し\n")
    reweight_check(d)
    print("\n## Groq の失敗の数\n")
    groq_fail()
    print("\n## 台帳とミスの一覧\n")
    issues()
    print("\n## 決済済みの取引 (組織B は A と同じ取引なので除く)\n")
    live()
