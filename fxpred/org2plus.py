"""組織2以降 (2026-12-03 利用者の承認: 既存のものに影響が無ければ実装)。
組織1 (今の作戦・通知) とは違う考え方の作戦を、記録だけで動かして成績を競わせる。
- 読むのは共有の情報だけ: state/shared/bars15.pkl (5分監視が取った15分足をそのまま書き出したもの)。
  値段を取りに行かない・AI を呼ばない・組織1の判断の記録 (signals.csv・positions.json・boss.csv・org.csv など) を読まない
- 通知しない。結果は journal/org2plus.csv だけ。5分監視とは別のプロセスで動き、失敗しても組織1は止まらない
- 毎回、60日分の15分足で同じ計算をやり直し (再現)、決済まで終わった取引だけを記録に足す (状態を持たない)

研究室の作戦 (旧 組織2。2026-12-08 名前を変更。記録の org 列は互換のため「組織2」のまま): 前日の高値・安値抜け (流れの方向)。日本時間7時区切りの前日の高値を15分足の終値で上に抜けたら買い (安値なら売り)、
       大きな流れ (20日平均の向き) と同じ向きだけ。損切り 2ATR・1R 進んだら建値・最も伸びた値から 4ATR 後ろで追いかけ・24時間。
       23年 (2004-2026、15分足・往復0.2pips): 3599回 平均 +0.061R (作る +0.068 / 確かめ +0.054 / 2022年以降 +0.022)。
       設定を変えると (損切り1〜2ATR・追いかけ2〜4ATR・利確固定) -0.02〜+0.07R で、追いかけ 4ATR の時だけはっきりプラス → 根拠は弱い。記録で確かめる
検証して入れなかった案: 週明けの窓埋め (手数料0.2pipsなら +0.1R だが、週明けの実際の手数料2pipsでは -0.14〜-0.16R)"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
SHARED = os.path.join(ROOT, "state", "shared", "bars15.pkl")
LOG = os.path.join(ROOT, "journal", "org2plus.csv")
START = pd.Timestamp("2026-12-03 00:00", tz="UTC")   # この時刻より後に入った取引だけ記録 (それより前は作る時に見た期間)
COLS = ["org", "name", "time_utc", "side", "exit_utc", "R", "risk_pips", "price", "recorded_utc"]


def _org2(d: pd.DataFrame) -> np.ndarray:
    c = d.Close
    up = (c.ewm(span=1920).mean().diff(96) > 0).values
    day = (d.index + pd.Timedelta(hours=2)).normalize()          # 日本時間7時区切り
    dh, dl = d.High.groupby(day).max(), d.Low.groupby(day).min()
    s_day = pd.Series(day, index=d.index)
    pH, pL = s_day.map(dh.shift(1)).values, s_day.map(dl.shift(1)).values
    cv = c.values; cp = np.r_[np.nan, cv[:-1]]
    bu = (cv > pH) & (cp <= pH) & up
    bd = (cv < pL) & (cp >= pL) & ~up
    return np.where(bu, 1, np.where(bd, -1, 0))


ORGS = {"組織2": dict(name="前日の高値・安値抜け (流れの方向)", signal=_org2, sl=2.0, tp=0.0, trail=4.0, be=1.0, hold=96)}


def run(now: pd.Timestamp | None = None) -> list[dict]:
    from . import million as mi
    now = now or pd.Timestamp.now(tz="UTC")
    if not os.path.exists(SHARED):
        print("(組織2以降) 共有の15分足がまだ無い"); return []
    d = pd.read_pickle(SHARED)
    d = d[d.atr > 0]
    if len(d) < 2000:
        return []
    jst = d.index + pd.Timedelta(hours=9)
    act = (jst.hour >= 10) | (jst.hour < 1)
    old = pd.read_csv(LOG, dtype=str) if os.path.exists(LOG) else pd.DataFrame(columns=COLS)
    seen = set(zip(old.org, old.time_utc))
    new = []
    bar = pd.Timedelta(minutes=15)
    for org, o in ORGS.items():
        sig = o["signal"](d)
        sig[:2000] = 0                                     # 20日平均が落ち着くまで (60日の窓の最初) は使わない
        t = mi.trades(d, sig, org, sl=o["sl"], tp=o["tp"], trail=o["trail"], be=o["be"], hold=o["hold"], act=act)
        sides = sig[d.index.get_indexer(t.time - bar)]
        mine = old[old.org == org]
        last_exit = pd.Timestamp(mine.exit_utc.max(), tz="UTC") if len(mine) else None   # 1つずつ: 前の取引の決済より後に入ったものだけ
        for r, sd in zip(t.itertuples(), sides):
            key = (org, f"{r.time:%Y-%m-%d %H:%M}")
            if r.time < START or key in seen or r.exit_time > d.index[-1]:   # 記録済み、またはまだ決済していない
                continue
            if last_exit is not None and r.time < last_exit:   # 窓がずれて計算し直した時の、前の取引と重なるもの
                continue
            last_exit = r.exit_time
            new.append({"org": org, "name": o["name"], "time_utc": key[1], "side": int(sd), "exit_utc": f"{r.exit_time:%Y-%m-%d %H:%M}",
                        "R": round(float(r.R), 3), "risk_pips": round(float(r.risk_pips), 1), "price": round(float(r.price), 3),
                        "recorded_utc": f"{now:%Y-%m-%d %H:%M}"})
    if new:
        pd.concat([old, pd.DataFrame(new)], ignore_index=True)[COLS].to_csv(LOG, index=False)
    print(f"(組織2以降) 新しく記録 {len(new)}件")
    __import__("fxpred.heartbeat", fromlist=["beat"]).beat("組織2以降")
    return new


def score() -> pd.DataFrame:
    """組織ごとの記録の成績 (検証部屋・週次の見直し用)"""
    if not os.path.exists(LOG):
        return pd.DataFrame()
    x = pd.read_csv(LOG)
    return x.groupby(["org", "name"]).R.agg(回数="size", 平均R="mean", 合計R="sum").round(3).reset_index()


if __name__ == "__main__":
    import sys
    try:
        run()
    except Exception as e:      # 組織1 (5分監視) に影響させない
        print("(組織2以降) エラー:", e)
        __import__("fxpred.heartbeat", fromlist=["beat"]).beat("組織2以降", False, f"{type(e).__name__} {e}")
    sys.exit(0)
