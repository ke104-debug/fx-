"""三角持ち合いの抜けは、どのくらい当たるか (2026-12-15 利用者『システムにさっきのチャートパターンはどのくらい当たってるのか調べさせて』)。
23年の1分足 (data-m1) を 5分足・15分足・1時間足にまとめ、weekend_lab._triangle_fams の合図を数える。

- 入り: 合図の足の次の足の始値。1R = 合図の足の ATR(14)
- 当たり: 抜けた向きに 1R 進むのが、逆に 1R 進むより先 (同じ足で両方なら外れ)。期限までにどちらも無ければ引き分け
- 利益: 『損1・利1』と『損1・利2』で、期限 (下の HOLD 本) には終値で決済。手数料と滑り込み 0.4pips を引く
- 比べる相手: 同じ数・同じ向きで、適当な足で入った場合 (5回の平均)
- 期間: 作る 2004-2015 / 確かめる 2016- / 2022年以降
通知・売買の決まりは変えない。結果は reports/triangle_check.md と journal/lab_memory.csv に残す"""
import os
import sys

import numpy as np
import pandas as pd

from . import m1data
from .weekend_lab import _triangle_fams

ROOT = os.path.join(os.path.dirname(__file__), "..")
REPORT = os.path.join(ROOT, "reports", "triangle_check.md")
MEMORY = os.path.join(ROOT, "journal", "lab_memory.csv")
HOLD = {"5min": 72, "15min": 48, "1h": 48}          # 6時間 / 12時間 / 2日
HOLD_1M = 120                                        # 1分足は2時間 (2026-12-15 利用者『1分足だけに絞ったら』)
COST = 0.004                                         # 0.4pips


def _trades(o, h, l, c, atr, idx, side, hold):
    """idx の各足で side に入った時の (当たり 1/0/-1, 損1・利1 の R, 損1・利2 の R)"""
    n = len(c)
    hit, r11, r12 = [], [], []
    for i, s in zip(idx, side):
        j = i + 1
        if j >= n or not atr[i] > 0:
            continue
        e, R = o[j], atr[i]
        end = min(j + hold, n)
        hh, ll = h[j:end], l[j:end]
        fav = (hh - e) / R if s > 0 else (e - ll) / R
        adv = (e - ll) / R if s > 0 else (hh - e) / R
        k1 = np.argmax(fav >= 1) if (fav >= 1).any() else 10 ** 9
        s1 = np.argmax(adv >= 1) if (adv >= 1).any() else 10 ** 9
        k2 = np.argmax(fav >= 2) if (fav >= 2).any() else 10 ** 9
        last = s * (c[end - 1] - e) / R
        if k1 == s1 == 10 ** 9:
            hit.append(0); r11.append(last)
        elif k1 < s1:
            hit.append(1); r11.append(1.0)
        else:
            hit.append(-1); r11.append(-1.0)
        if s1 <= k2 and s1 < 10 ** 9:
            r12.append(-1.0)
        elif k2 < 10 ** 9:
            r12.append(2.0)
        else:
            r12.append(last)
        cr = COST / R
        r11[-1] -= cr; r12[-1] -= cr
    return np.array(hit), np.array(r11), np.array(r12)


def _stats(hit, r11, r12):
    n = len(hit)
    if n == 0:
        return dict(n=0, win=np.nan, r11=np.nan, r12=np.nan)
    dec = (hit != 0).sum()
    return dict(n=n, win=(hit == 1).sum() / dec if dec else np.nan, r11=r11.mean(), r12=r12.mean())


def run(tfs=None):
    m1 = m1data.load()
    print("1分足", len(m1), m1.index[0], m1.index[-1], flush=True)
    rng = np.random.default_rng(15)
    rows, yearly = [], []
    plan = {"1min": HOLD_1M} if tfs == ["1min"] else {k: v for k, v in HOLD.items() if not tfs or k in tfs}
    for tf, hold in plan.items():
        d = m1.copy() if tf == "1min" else m1data.resample(m1, tf)
        tr = pd.concat([d.High - d.Low, (d.High - d.Close.shift()).abs(), (d.Low - d.Close.shift()).abs()], axis=1).max(axis=1)
        d["atr"] = tr.rolling(14).mean()
        d = d[d.atr > 0]
        o, h, l, c, atr = (d[k].values for k in ("Open", "High", "Low", "Close", "atr"))
        yr = d.index.year.values
        for name, sig in _triangle_fams(d).items():
            sig = np.asarray(sig)
            idx = np.flatnonzero(sig != 0); side = sig[idx]
            for per, m in (("作る 2004-2015", (yr[idx] <= 2015)), ("確かめる 2016-", yr[idx] >= 2016), ("2022年以降", yr[idx] >= 2022)):
                for dirn, md in (("両方", side != 0), ("買い", side > 0), ("売り", side < 0)):
                    sel = m & md
                    st = _stats(*_trades(o, h, l, c, atr, idx[sel], side[sel], hold))
                    # 適当に入った場合 (同じ年の範囲・同じ数・同じ向き)
                    pool = np.flatnonzero((yr <= 2015) if per.startswith("作る") else (yr >= (2016 if per.startswith("確") else 2022)))
                    rs = [_stats(*_trades(o, h, l, c, atr, np.sort(rng.choice(pool, size=sel.sum(), replace=False)), side[sel], hold))
                          for _ in range(5)] if sel.sum() and len(pool) > sel.sum() else []
                    rows.append(dict(足=tf, 形=name, 期間=per, 向き=dirn, **st,
                                     rand_win=np.nanmean([x["win"] for x in rs]) if rs else np.nan,
                                     rand_r11=np.nanmean([x["r11"] for x in rs]) if rs else np.nan,
                                     rand_r12=np.nanmean([x["r12"] for x in rs]) if rs else np.nan))
            hit, r11, r12 = _trades(o, h, l, c, atr, idx, side, hold)
            ys = yr[idx][: len(r11)] if len(r11) == len(idx) else None
            if ys is not None:
                g = pd.DataFrame({"y": ys, "r": r11}).groupby("y").r.mean()
                yearly.append(dict(足=tf, 形=name, プラスの年=f"{(g > 0).sum()}/{len(g)}"))
            print(tf, name, len(idx), flush=True)
    return pd.DataFrame(rows), pd.DataFrame(yearly)


def write(t: pd.DataFrame, y: pd.DataFrame, report: str = REPORT, label: str = "5分・15分・1時間足"):
    f = lambda v, k=3: "" if pd.isna(v) else (f"{v:.0%}" if k == "%" else f"{v:+.{k}f}")
    L = ["# 三角持ち合いの抜けは当たるか (23年・1分足から)", "",
         f"作成: {pd.Timestamp.now(tz='Asia/Tokyo'):%Y-%m-%d %H:%M} (日本時間)。利用者の案 (2026-12-15)。作り方は `fxpred/tri_check.py` の冒頭", "",
         "当たり = 抜けた向きに1R (ATR) 進むのが逆に1R進むより先。勝率は決着した取引のうち。R は手数料0.4pips込みの1回平均。"
         "『適当』は同じ数・同じ向きで適当な足に入った場合", "",
         "| 足 | 形 | 期間 | 向き | 回数 | 勝率 | 適当の勝率 | 損1・利1のR | 適当 | 損1・利2のR | 適当 |", "|" + "---|" * 11]
    for r in t.itertuples():
        L.append(f"| {r.足} | {r.形} | {r.期間} | {r.向き} | {r.n} | {f(r.win, '%')} | {f(r.rand_win, '%')} | {f(r.r11)} | {f(r.rand_r11)} | {f(r.r12)} | {f(r.rand_r12)} |")
    L += ["", "## 損1・利1 で1回平均Rがプラスだった年 (全期間・両方の向き)", "", "| 足 | 形 | プラスの年 |", "|---|---|---|"]
    L += [f"| {r.足} | {r.形} | {r.プラスの年} |" for r in y.itertuples()]
    os.makedirs(os.path.dirname(report), exist_ok=True)
    open(report, "w").write("\n".join(L) + "\n")
    # 記憶: 確かめる期間・2022年以降の両方で、適当より良く、手数料込みでプラスなものがあるか
    both = t[t.向き == "両方"]
    good = []
    for (tf, nm), g in both.groupby(["足", "形"]):
        ok = all(r.n >= 100 and (r.r11 > 0 or r.r12 > 0) and r.win > r.rand_win for r in g[g.期間 != "作る 2004-2015"].itertuples()) and \
            all((r.r11 > 0 or r.r12 > 0) for r in g.itertuples())
        if ok:
            good.append(f"{tf} {nm}")
    chk = both[both.期間 == "確かめる 2016-"]
    why = "; ".join(f"{r.足} {r.形.replace('三角持ち合い', '')}: 勝率{f(r.win, '%')} (適当{f(r.rand_win, '%')}) 利1 {f(r.r11)}R 利2 {f(r.r12)}R" for r in chk.itertuples())
    verdict = "保留 (候補あり: " + "・".join(good) + ")" if good else "不採用"
    line = pd.DataFrame([dict(date=pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d"), source="三角持ち合いの検証 (tri_check)",
                              item="三角持ち合い (上昇・下降/対称) の抜けに付く (" + label + ")", verdict=verdict,
                              why="確かめる期間 2016-: " + why)])
    line.to_csv(MEMORY, mode="a", header=not os.path.exists(MEMORY), index=False)
    print(verdict)


if __name__ == "__main__":
    if "--1min" in sys.argv:
        t, y = run(["1min"])
        write(t, y, REPORT.replace(".md", "_1min.md"), "1分足")
    else:
        t, y = run()
        write(t, y)
    sys.exit(0)
