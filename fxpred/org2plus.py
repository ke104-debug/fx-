"""組織2以降 (2026-12-03 利用者の承認: 既存のものに影響が無ければ実装)。
組織1 (今の作戦・通知) とは違う考え方の作戦を、記録だけで動かして成績を競わせる。
- 読むのは共有の情報だけ: state/shared/bars15.pkl・bars1.pkl (5分監視が取った15分足・1分足をそのまま書き出したもの)。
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
SHARED1 = os.path.join(ROOT, "state", "shared", "bars1.pkl")     # 5分監視が取った1分足 (5日分)。組織4 が5分足にまとめて使う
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


_NU = {}
N_START = pd.Timestamp("2026-12-08 10:00", tz="UTC")   # 組織2 はこの時刻より後に入った取引だけ記録


def _nu(d: pd.DataFrame, k: str) -> np.ndarray:
    """組織2 (数字の議論型。fxpred/org/numeric.py)。同じ足の表で1回だけ計算"""
    from .org import numeric
    if _NU.get("id") != (len(d), d.index[-1]):
        _NU.clear(); _NU.update(id=(len(d), d.index[-1]), r=numeric.decide(d))
    return _NU["r"][k].copy()


def _sc(d: pd.DataFrame, k: str) -> np.ndarray:
    from .org import scalper
    return getattr(scalper, k)(d)


# 2026-12-08 組織2 (利用者『2の無料で数値の形いいね。2と3と4も一度動かしてみよう』)。記録の org 列は 組織2 (旧・研究室の作戦) と重ならないよう N2〜
#  23年: 組織2 平均 +0.028R (作る +0.001 / 確かめ +0.058)・1日2.2回、適当に入る場合と差が無い。優位性は確認できず、紙の上で確かめる
# 2026-12-24 利用者『組織3と4をいい感じに統合して、組織4をスキャルピングを極める組織にして』:
#  N3 = 旧3 (買い専門)・旧4 (売り専門) を統合し、あらゆる場面で売買のタイミングを探す組織 (fxpred/org/allround.py。下の run から呼ぶ) / N4T・N4W = 組織4 スキャルピング (5分足。東京の型・欧米の型)
#  旧の記録 (N3『組織3 買い専門』1回・N4 0回) は名前が違うので成績は混ざらない
NEW_START = pd.Timestamp("2026-12-24 03:00", tz="UTC")
_SC = dict(sl=3.0, tp=0.0, trail=0.0, be=0.0, hold=24, cost=0.003, tf="5min", start=NEW_START)     # scalper.EXIT・COST と同じ (下で確かめる)
ORGS = {"組織2": dict(name="前日の高値・安値抜け (流れの方向)", signal=_org2, sl=2.0, tp=0.0, trail=4.0, be=1.0, hold=96),
        "N4T": dict(name="組織4 スキャルピング・東京の型", signal=lambda d: _sc(d, "tokyo"), **_SC),
        "N4W": dict(name="組織4 スキャルピング・欧米の型", signal=lambda d: _sc(d, "west"), **_SC)}
# 2027-01-01 組織2 (N2) を止めた (利用者『成果あげられてないし、リソース食うならいらなくね？』)。29回 -8.0R・23年でも適当に入る場合と差が無い。
# 記録と fxpred/org/numeric.py は残す。戻すには STOPPED を空にして ORGS に次の行を足す:
#"N2": dict(name="組織2 数字の議論型", signal=lambda d: _nu(d, "O2"), sl=1.0, tp=0.0, trail=4.0, be=2.0, hold=96, swap=True, start=N_START),
STOPPED = {"N2": "2027-01-01"}
SWAP_SELL = 1.5    # 売りが払うスワップ (pips/日)。買いの受け取りは0とみなす (控えめ)


def clean1(m1: pd.DataFrame, d15: pd.DataFrame | None = None) -> pd.DataFrame:
    """15分足の高値・安値から 0.3円より外にある1分足を除く (2026-12-24〜25 に、取得元の1分足だけが約2円低い値を返した)。
    本当の急変は同じ取得元の15分足にも出るので残る。15分足が無い時刻の足も残す。紙の記録だけで使う"""
    try:
        d15 = pd.read_pickle(SHARED) if d15 is None else d15
        k = m1.index.floor("15min")
        hi, lo = d15.High.reindex(k).values, d15.Low.reindex(k).values
        bad = (m1.High.values > hi + 0.3) | (m1.Low.values < lo - 0.3)
    except Exception as e:
        print("(1分足の確かめ) できない:", type(e).__name__, e)
        return m1
    if bad.any():
        print(f"(1分足の確かめ) 15分足と合わない {int(bad.sum())}本を除いた")
    return m1[~bad]


def _bars5() -> pd.DataFrame | None:
    """組織4 用の5分足。共有の1分足が無い・足りない・古い時は None (他の組織は続ける)"""
    try:
        from .org import scalper
        d = scalper.bars5(clean1(pd.read_pickle(SHARED1)))
        return d if len(d) > scalper.WARM + 50 else None
    except Exception as e:
        print("(組織4) 5分足を作れない:", type(e).__name__, e)
        return None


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
    d15, d5 = d, _bars5()
    for org, o in ORGS.items():
        five = o.get("tf") == "5min"
        if five and d5 is None:
            continue
        d = d5 if five else d15
        bar = pd.Timedelta(minutes=5 if five else 15)
        sig = np.array(o["signal"](d))
        sig[:900 if five else 2000] = 0                    # 流れ・20日平均が落ち着くまで (窓の最初) は使わない
        t = mi.trades(d, sig, org, sl=o["sl"], tp=o["tp"], trail=o["trail"], be=o["be"], hold=o["hold"], cost=o.get("cost", 0.002),
                      act=None if five else act)           # 組織4 の時間帯は合図の中で決めている
        sides = sig[d.index.get_indexer(t.time - bar)]
        mine = old[old.org == org]
        last_exit = pd.Timestamp(mine.exit_utc.max(), tz="UTC") if len(mine) else None   # 1つずつ: 前の取引の決済より後に入ったものだけ
        for r, sd in zip(t.itertuples(), sides):
            key = (org, f"{r.time:%Y-%m-%d %H:%M}")
            if r.time < o.get("start", START) or key in seen or r.exit_time > d.index[-1]:   # 記録済み、またはまだ決済していない
                continue
            if last_exit is not None and r.time < last_exit:   # 窓がずれて計算し直した時の、前の取引と重なるもの
                continue
            last_exit = r.exit_time
            R = float(r.R)
            if o.get("swap") and int(sd) == -1 and r.risk_pips > 0:     # スワップ込み (利用者の指示: 仮想損益はスプレッド・スワップ込み)
                R -= SWAP_SELL * (r.exit_time - r.time).total_seconds() / 86400 / float(r.risk_pips)
            new.append({"org": org, "name": o["name"], "time_utc": key[1], "side": int(sd), "exit_utc": f"{r.exit_time:%Y-%m-%d %H:%M}",
                        "R": round(R, 3), "risk_pips": round(float(r.risk_pips), 1), "price": round(float(r.price), 3),
                        "recorded_utc": f"{now:%Y-%m-%d %H:%M}"})
    try:      # 組織3: 96の形を全部稽古し、代表の取引だけを成績にする
        from .org import allround
        new += allround.record(d15, now, NEW_START, SWAP_SELL)
    except Exception as e:
        print("(組織3) エラー:", type(e).__name__, e)
        __import__("fxpred.quiet", fromlist=["note"]).note("org2plus:allround", e)
    if "N2" in ORGS:
        try:
            debate_log(d15, now)
        except Exception as e:
            print("(組織2) 議論の記録のエラー:", e)
    if new:
        pd.concat([old, pd.DataFrame(new)], ignore_index=True)[COLS].to_csv(LOG, index=False)
    print(f"(組織2以降) 新しく記録 {len(new)}件")
    __import__("fxpred.heartbeat", fromlist=["beat"]).beat("組織2以降")
    return new


DLOG = os.path.join(ROOT, "journal", "org234_debate.csv")


def debate_log(d: pd.DataFrame, now: pd.Timestamp) -> None:
    """組織2 の最後の確定足の議論 (すべての派の主張)。足ごとに1行。合図があった足は必ず残す。
    org3・org4・conflict の列は 2026-12-24 の統合より前の記録との互換のため残し、空にする。
    何も起きない足は 日本時間10〜25時の1時間に1行だけ (記録が大きくなりすぎないよう)"""
    from .org import numeric
    _nu(d, "O2")
    r = _NU["r"]
    t = d.index[-1]
    s2 = int(r["O2"][-1])
    if not s2 and t.minute != 0:
        return
    old = pd.read_csv(DLOG, dtype=str) if os.path.exists(DLOG) else None
    if old is not None and (old.bar_utc == f"{t:%Y-%m-%d %H:%M}").any():
        return
    x = numeric.debate_text(d, r)
    row = {"bar_utc": f"{t:%Y-%m-%d %H:%M}", "price": round(float(d.Close.iat[-1]), 3), "org2": s2, "org3": "", "org4": "",
           "conflict": "", "buy_n": int(r["buy"][-1]), "sell_n": int(r["sell"][-1]),
           "hold_buy": int(r["hb"][-1]), "hold_sell": int(r["hs"][-1]), **x}
    pd.DataFrame([row]).to_csv(DLOG, mode="a", header=old is None, index=False)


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
