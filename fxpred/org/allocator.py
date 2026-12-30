"""配分を自動で決める (2026-12-30 利用者『配分とか条件の設定が怠い。最大許容リスク -3R 超えないように、自分で配分とか調整しろ』)。人にも AI にも聞かない。
  1R = 資金の 0.5% (1回の損の上限)。1日の損は 3R = 1.5% まで (sizing.render_size が、直近24時間の損 + 持っている取引の損を引いた残りに収まるよう量を減らす)
  毎週、作戦の組ごとに 平均 (全期間と過去5年の真ん中から、まぐれの分を引く) ÷ ばらつきの2乗 で並べ、一番良い組を 1R、ほかはその比にする。1週間に動かすのは 0.2R まで
前進検証 (tools/study_alloc.py、2007〜2026): 今までの配分 最大下落37%・1日の最悪 -7.2R・赤字の年 3/20 → 自動 15%・-2.65R・0/20。年の利益は +32% → +14.5% に下がる。
履歴 journal/alloc_history.csv (〜2026-11-24 は23年の計算、その後は本番の記録 closed.csv)、結果 journal/allocation.json"""
import json
import os

import numpy as np
import pandas as pd

J = os.path.join(os.path.dirname(__file__), "..", "..", "journal")
HIST, OUT, CLOSED = os.path.join(J, "alloc_history.csv"), os.path.join(J, "allocation.json"), os.path.join(J, "closed.csv")
UNIT_PCT, DAY_R, SLIP_R, STEP = .5, 3., .4, .2
SLEEVE = {"TL": "AB", "TLB": "AB", "GT": "F", "GTB": "F"}
START = {"AB": .09, "F": 1.}                                   # 2026-11-24 までの前進検証の最後の値
COST = {"GT": .4, "GTB": .7}                                   # 記録は売値だけなので、買値・売値の差で足りない分 (pips)


def history(now=None) -> pd.DataFrame:
    now = pd.Timestamp(now or pd.Timestamp.now(tz="UTC").tz_localize(None))
    h = pd.read_csv(HIST, index_col=0, parse_dates=True)[["AB", "F"]]
    c = pd.read_csv(CLOSED, dtype=str)
    c["k"] = c.id.str.split("-").str[0]
    c = c[c.k.isin(SLEEVE)]
    c["day"] = pd.to_datetime(c.closed, errors="coerce").dt.floor("D")
    c["R"] = (pd.to_numeric(c.pips, errors="coerce") - c.k.map(COST).fillna(0)) / pd.to_numeric(c.risk_pips, errors="coerce")
    c = c[(c.day > h.index[-1]) & (c.day <= now) & np.isfinite(c.R)]
    n = c.assign(s=c.k.map(SLEEVE)).groupby(["day", "s"]).R.sum().unstack() if len(c) else pd.DataFrame()
    days = pd.date_range(h.index[-1] + pd.offsets.BDay(1), now.floor("D"), freq="B")
    return pd.concat([h, n.reindex(index=days, columns=["AB", "F"]).fillna(0)])


def target(h: pd.DataFrame) -> dict:
    x = h.to_numpy(float); r = x[-1305:]
    mu = np.maximum((x.mean(0) + r.mean(0)) / 2 - .5 * x.std(0) / np.sqrt(len(x)), 0)
    k = mu / np.maximum(x.var(0), 1e-9)
    n = k / k.max() if k.max() > 0 else np.zeros(len(k))
    return dict(zip(h.columns, n))


def load() -> dict:
    try:
        d = json.load(open(OUT))
        if all(0 <= float(d["R"][s]) <= 1 for s in ("AB", "F")):
            return d
    except Exception:
        pass
    return {"R": dict(START), "time": "", "why": "初期値"}


def update(now=None) -> dict:
    old, t = load(), target(history(now))
    new = {s: round(float(np.clip(old["R"][s] + np.clip(t[s] - old["R"][s], -STEP, STEP), 0, 1)), 3) for s in t}
    d = {"R": new, "time": f"{pd.Timestamp(now or pd.Timestamp.now(tz='UTC')):%Y-%m-%d %H:%M}", "target": {s: round(float(v), 3) for s, v in t.items()}, "before": old["R"]}
    tmp = OUT + ".tmp"
    json.dump(d, open(tmp, "w"), ensure_ascii=False, indent=1)
    os.replace(tmp, OUT)
    return d


def size_R(key) -> float | None:
    """その作戦の1回の張り (R)。配分の対象でない作戦は None (今までどおり)。A部は B部と同じ合図を1通にまとめるので2つ分"""
    s = SLEEVE.get(key or "")
    return None if s is None else min(1., load()["R"][s] * (2 if key == "TL" else 1))


def in_R(key, fallback_pct: float) -> float:
    """1日の損を数える時の重み: その作戦の損切り1回が、資金の 0.5% (1R) の何倍か"""
    v = size_R(key)
    return fallback_pct / UNIT_PCT if v is None else v


def line() -> str:
    r = load()["R"]
    return f"配分は自動 (毎週): 五十日 {r['F'] * UNIT_PCT:.2f}%・A部/B部 {r['AB'] * UNIT_PCT:.3f}%。1日の損は {DAY_R:.0f}R = 資金の {DAY_R * UNIT_PCT:.1f}% まで"


if __name__ == "__main__":
    print(update()); print(line())
