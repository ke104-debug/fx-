"""新しい無料AI (fxpred/org/gemma.py) の30分の見立てを、過去の場面で研究所と同じ基準で確かめる (2026-12-13)。
利用者『ほかにもAI詰めないか。というか進めて呉れね』『aifxにおいて、制度向上につながると判断されたなら許可する』。
- 場面: data-m1 の1分足から、平日の日本時間 9〜24時台 (本番の試しと同じ時間帯) を無作為に選ぶ。作る期間 = 2024〜2025年、確かめる期間 = 2026年
- 材料: 本番の試し (fxpred/org/view_trial.py) と同じ文。ただし調査班・指標の予定・下値上値は入れない (過去の場面では今の情報が混ざるため)
- 取引: 向き |向き30分| >= 0.3 の時だけ、その向きに入って30分後に手じまい。手数料+滑り 往復0.4 pips を引く (研究所の event_studies と同じ)
- 比べる相手: 同じ場面で向きを適当に決めた場合 (200回)、直前30分の動きについていく決まり、逆らう決まり。
  採用の目安は研究所と同じ: 作る・確かめるの両方で適当より上、確かめる期間の t値が多重検定の合格線 (fxpred/weekend_lab.fdr_t_cut) 以上。
  加えて、直前30分についていく決まりより良いこと (AI がただの勢いの後追いなら、AI を呼ぶ意味がない)
- 記録: journal/ai_replay.csv (1場面1行)・reports/ai_replay.md。通知・売買・本番の設定には使わない
使い方: python -m fxpred.org.ai_replay --n 150 --models gemma-4-26b-a4b-it,gemma-4-31b-it [--score だけ]"""
import argparse
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from fxpred import jlog as _jlog

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
PATH = os.path.join(ROOT, "journal", "ai_replay.csv")
REPORT = os.path.join(ROOT, "reports", "ai_replay.md")
COST = 0.4
MIN_VIEW = 0.3
_lock = threading.Lock()


def scenes(m1: pd.DataFrame, years, n, seed) -> list[dict]:
    d = m1[m1.index.year.isin(years)]
    t = ((d.index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy().astype(np.int64)
    hi, lo, c = d.High.values, d.Low.values, d.Close.values
    o = d.Open.values
    jh = (d.index + pd.Timedelta(hours=9)).hour
    wd = d.index.weekday
    ok = np.where((jh >= 9) & (wd < 5) & (d.index.minute % 5 == 0))[0]
    ok = ok[(ok >= 61) & (ok < len(d) - 40)]
    rng = np.random.default_rng(seed)
    out = []
    for i in rng.permutation(ok):
        if t[i] - t[i - 60] > 75 * 60:          # 直前60本が途切れている (週明け・休み明け) 場面は使わない
            continue
        j = np.searchsorted(t, t[i] + 1800)
        if j >= len(t) or t[j] - (t[i] + 1800) > 300:
            continue
        bars = [[int(t[k]), o[k], hi[k], lo[k], c[k]] for k in range(i - 60, i + 1)]
        out.append(dict(time_utc=f"{d.index[i]:%Y-%m-%d %H:%M}", bars=bars, price=round(float(c[i]), 3),
                        p30=round(float(c[j]), 3), move30_before=round(float((c[i] - c[i - 30]) * 100), 1)))
        if len(out) >= n:
            break
    return out


def run(models, n, seed=13):
    from . import gemma
    from .view_trial import prompt_for
    from .. import m1data
    m1 = m1data.load(years=[2024, 2025, 2026])
    print(f"1分足 {len(m1)}本 ({m1.index[0]:%Y-%m-%d} 〜 {m1.index[-1]:%Y-%m-%d})")
    sc = [dict(s, period="作る") for s in scenes(m1, [2024, 2025], n, seed)] + \
         [dict(s, period="確かめる") for s in scenes(m1, [2026], n, seed + 1)]
    print(f"場面 {len(sc)}個")
    run_id = os.getenv("GITHUB_RUN_ID", time.strftime("%Y%m%d%H%M"))

    def one_model(model):
        stop = {"day": False}
        done = [0]

        def work(s):
            if stop["day"]:
                return
            p = prompt_for(s["bars"], {}, live=False)
            g, err = None, ""
            for k in range(4):
                try:
                    g = gemma.ask(model, p, job="過去の場面の再現", log=False)
                    break
                except gemma.Quota as e:
                    if e.kind == "day":
                        stop["day"] = True
                        err = "429day"
                        print(f"{model}: 1日の上限 ({done[0]}回目のあと): {str(e)[:200]}")
                        return
                    err = "429minute"
                    time.sleep(20 + 10 * k)
                except Exception as e:
                    err = str(e)[:40]
                    time.sleep(3)
            try:
                v = max(-1.0, min(1.0, float(g.get("向き30分", 0)))) if isinstance(g, dict) else None
                conf = max(0.0, min(1.0, float(g.get("確かさ", 0)))) if isinstance(g, dict) else None
            except Exception:
                v, conf = None, None
            row = dict(run=run_id, model=model, period=s["period"], time_utc=s["time_utc"], price=s["price"], p30=s["p30"],
                       move30_before=s["move30_before"], view30="" if v is None else round(v, 2),
                       conf="" if conf is None else round(conf, 2), error="" if v is not None else (err or "読めない答え"))
            with _lock:
                _jlog.append(PATH, row)
                done[0] += 1
                if done[0] % 25 == 0:
                    print(f"{model}: {done[0]}/{len(sc)}")

        with ThreadPoolExecutor(2) as ex:
            list(ex.map(work, sc))
        print(f"{model}: 終わり {done[0]}回")

    with ThreadPoolExecutor(len(models)) as ex:
        list(ex.map(one_model, models))


def _t(x):
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 2 and x.std(ddof=1) > 0 else 0.0


def score_model(d: pd.DataFrame, seed=7) -> dict:
    d = d[pd.to_numeric(d.view30, errors="coerce").notna()].copy()
    d["view30"] = d.view30.astype(float)
    move = (d.p30 - d.price) * 100
    k = d.view30.abs() >= MIN_VIEW
    r = {"n": len(d), "n_trade": int(k.sum()), "sell_share": float((d.view30[k] < 0).mean()) if k.any() else np.nan}
    rng = np.random.default_rng(seed)
    for per in ("作る", "確かめる"):
        m = k & (d.period == per)
        mv = move[m].values
        ai = np.sign(d.view30[m].values) * mv - COST
        mom = np.sign(d.move30_before[m].values) * mv - COST
        rand = np.array([(rng.choice([-1, 1], len(mv)) * mv - COST).mean() for _ in range(200)]) if len(mv) else np.array([np.nan])
        follow = (np.sign(d.view30[m].values) == np.sign(d.move30_before[m].values)).mean() if len(mv) else np.nan
        r[per] = dict(n=len(mv), pips=float(ai.mean()) if len(mv) else np.nan, t=_t(ai), hit=float((ai + COST > 0).mean()) if len(mv) else np.nan,
                      random=float(np.nanmean(rand)), random_p95=float(np.nanquantile(rand, 0.95)), p_rand=float((rand >= ai.mean()).mean()) if len(mv) else np.nan,
                      momentum=float(mom.mean()) if len(mv) else np.nan, reversal=float((-np.sign(d.move30_before[m].values) * mv - COST).mean()) if len(mv) else np.nan,
                      follow=float(follow))
    try:
        from .. import weekend_lab
        cut = float(weekend_lab.fdr_t_cut())
    except Exception:
        cut = 3.0
    b, c = r["作る"], r["確かめる"]
    r["t_cut"] = cut
    r["pass"] = bool(b["n"] >= 30 and c["n"] >= 30 and b["pips"] > b["random"] and c["pips"] > c["random"] and c["t"] >= cut
                     and b["pips"] > b["momentum"] and c["pips"] > c["momentum"])
    return r


def report() -> list[str]:
    if not os.path.exists(PATH):
        return ["まだ記録なし"]
    d = pd.read_csv(PATH)
    L = ["# 新しい無料AIの30分の見立て: 過去の場面での確かめ", "",
         f"作成 {pd.Timestamp.now(tz='Asia/Tokyo'):%Y-%m-%d %H:%M} JST。fxpred/org/ai_replay.py。通知・売買・本番の設定には使っていない。",
         f"取引は |向き| >= {MIN_VIEW} の時だけ、30分後に手じまい、往復 {COST} pips を引く。作る期間 = 2024〜2025年、確かめる期間 = 2026年。", ""]
    for model, g in d.groupby("model"):
        r = score_model(g)
        L.append(f"## {model}")
        L.append(f"答えられた場面 {r['n']}個 (失敗 {len(g) - r['n']}個)、向きを出した {r['n_trade']}回、そのうち売り {r['sell_share']:.0%}")
        L.append("")
        L.append("| 期間 | 回数 | AI (pips/回) | t値 | 当たり | 適当 (平均 / 上位5%) | 直前30分についていく | 逆らう | AI が直前30分と同じ向き |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for per in ("作る", "確かめる"):
            x = r[per]
            L.append(f"| {per} | {x['n']} | {x['pips']:+.2f} | {x['t']:.2f} | {x['hit']:.0%} | {x['random']:+.2f} / {x['random_p95']:+.2f} | "
                     f"{x['momentum']:+.2f} | {x['reversal']:+.2f} | {x['follow']:.0%} |")
        L.append("")
        L.append(f"研究所の基準 (両方の期間で適当より上・確かめる期間の t値 {r['t_cut']:.2f} 以上・直前30分についていく決まりより上): "
                 + ("**合格**" if r["pass"] else "不合格"))
        L.append("")
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--models", default="gemma-4-26b-a4b-it,gemma-4-31b-it")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if not a.score:
        run([m for m in a.models.split(",") if m], a.n)
    L = report()
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    open(REPORT, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
