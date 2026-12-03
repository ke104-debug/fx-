"""ローソク足の反転の形 (2026-12-03 利用者の方針: 単独で売買の判断に使わず、相場環境を分析する材料として使う)。
23年 (15分足 2004-2026) でわかったこと:
- 形だけ (どこでも) は 4時間後の動きがほぼ0。直近の安値・高値付近で『流れと逆向き』の反転の形は、むしろ形と逆に動く (例 上ヒゲのピンバー -0.32 / -0.29 ATR)
- 『流れと同じ向き』の押し目・戻りで出た形だけ意味がある (下ヒゲのピンバー +0.12 / +0.27、陽の包み足 +0.11 / +0.44 ATR。作る / 確かめる)
- 組織A (流れ×タイミング) の合図の直前8本 (2時間) に同じ向きの反転の形があった時: 4405回 +0.204R (作る +0.172 / 確かめ +0.239)、
  無かった時: 923回 +0.088R (作る +0.070 / 確かめ +0.111) → 止めはしない (プラスなので)。通知に裏付けとして書く
- 明けの明星・宵の明星は回数が少なく、期間で逆になり当てにならない"""
import numpy as np
import pandas as pd

BULL = ("下ヒゲのピンバー (ハンマー)", "陽の包み足", "明けの明星")
BEAR = ("上ヒゲのピンバー (逆ハンマー)", "陰の包み足", "宵の明星")


def patterns(d: pd.DataFrame) -> pd.DataFrame:
    O, H, L, C = d.Open, d.High, d.Low, d.Close
    body = (C - O).abs(); rng = (H - L).replace(0, np.nan)
    uw = H - np.maximum(C, O); lw = np.minimum(C, O) - L
    mid1 = (O.shift(2) + C.shift(2)) / 2
    P = pd.DataFrame(index=d.index)
    P[BULL[0]] = (lw >= 2 * body) & (lw >= 0.6 * rng) & (uw <= 0.25 * rng)
    P[BEAR[0]] = (uw >= 2 * body) & (uw >= 0.6 * rng) & (lw <= 0.25 * rng)
    P[BULL[1]] = (C > O) & (C.shift() < O.shift()) & (C >= O.shift()) & (O <= C.shift()) & (body > body.shift())
    P[BEAR[1]] = (C < O) & (C.shift() > O.shift()) & (C <= O.shift()) & (O >= C.shift()) & (body > body.shift())
    P[BULL[2]] = (C.shift(2) < O.shift(2)) & (body.shift(2) > 0.6 * rng.shift(2)) & (body.shift(1) < 0.3 * body.shift(2)) & (C > O) & (C > mid1)
    P[BEAR[2]] = (C.shift(2) > O.shift(2)) & (body.shift(2) > 0.6 * rng.shift(2)) & (body.shift(1) < 0.3 * body.shift(2)) & (C < O) & (C < mid1)
    return P.fillna(False)


def pullback_note(d: pd.DataFrame, side: int, bars: int = 8) -> str:
    """組織Aの合図の裏付け: 直前 bars 本 (15分足) に同じ向きの反転の形があったか"""
    P = patterns(d).iloc[-bars:]
    names = BULL if side == 1 else BEAR
    hit = [(t, n) for t in P.index for n in names if P.at[t, n]]
    if hit:
        t, n = hit[-1]
        return (f"押し目の裏付け: {(t + pd.Timedelta(hours=9)):%H:%M} の15分足に{n} (反転の形)。"
                f"23年では形があった時 +0.20R / 無い時 +0.09R" if side == 1 else
                f"戻りの裏付け: {(t + pd.Timedelta(hours=9)):%H:%M} の15分足に{n} (反転の形)。"
                f"23年では形があった時 +0.20R / 無い時 +0.09R")
    return "直前2時間に反転の形 (ピンバー・包み足など) は無し。23年では形が無い時は +0.09R (ある時 +0.20R) と弱め"
