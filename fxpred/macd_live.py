"""勢いの変わり目 (MACD) で入る作戦 (2026-12-04 利用者の指示『毎日3通知を送れる様に』で通知に追加。組織C)。
どちらも15分足の MACD ヒストグラムが0を越えた足 (勢いが流れの向きに戻った) で、環境の向きと同じ時だけ。出口は組織Aと同じ
(損切り 1ATR・2R で建値・最も伸びた値から 4ATR 後ろで追いかけ・最長24時間)。日本時間10時〜翌1時。
- MC : 環境 = 組織Aの流れ (3日+半日がそろう)。23年 (2004-2026・1分足から15分足・往復0.2pips、持っている間の合図も数える):
       1日1.57回 +0.078R (作る +0.055 / 確かめ +0.104 / 2022- +0.179)。今と似た状況 +0.086R
- MC4: 環境 = 4時間足の一目 (雲の上・転換線>基準線。売りは逆)。1日1.64回 +0.071R (作る +0.028 / 確かめ +0.118 / 2022- +0.148)。今と似た状況 +0.088R
組織A・B と合わせて 1日約3.5通 (同じ足の合図は1通)・1日平均 +0.41R (組織A・B だけは +0.34R)。1日 -3R で止めても +0.41R
組織A (+0.18R) より1回の期待値は低いので、通知に『組織Aより根拠は弱い』と書く"""
import numpy as np
import pandas as pd


def _ichi(h):
    tk = (h.High.rolling(9).max() + h.Low.rolling(9).min()) / 2
    kj = (h.High.rolling(26).max() + h.Low.rolling(26).min()) / 2
    sa = ((tk + kj) / 2).shift(26)
    sb = ((h.High.rolling(52).max() + h.Low.rolling(52).min()) / 2).shift(26)
    return tk, kj, np.maximum(sa, sb), np.minimum(sa, sb)


def env4h(d: pd.DataFrame) -> np.ndarray:
    """確定した4時間足の一目: +1 雲の上かつ転換線>基準線 / -1 逆 / 0。15分足の確定時刻にそろえる"""
    h4 = d[["Open", "High", "Low", "Close"]].resample("4h", label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    tk, kj, top, bot = _ichi(h4)
    c = h4.Close
    e = pd.Series(np.where((c > top) & (tk > kj), 1, np.where((c < bot) & (tk < kj), -1, 0)), index=h4.index + pd.Timedelta(hours=4))
    return e.reindex(d.index + pd.Timedelta(minutes=15), method="ffill").fillna(0).values.astype(int)


def signals(d: pd.DataFrame) -> dict:
    from . import flowtiming as ft
    mh = d.mh.values
    pm = np.r_[np.nan, mh[:-1]]
    cr = np.where((mh > 0) & (pm <= 0), 1, np.where((mh < 0) & (pm >= 0), -1, 0))
    tr = ft.trend(d, 3.0, .5)
    e4 = env4h(d)
    return {"MC": np.where((cr != 0) & (cr == tr), cr, 0), "MC4": np.where((cr != 0) & (cr == e4), cr, 0)}


REASON = {"MC": "15分足の MACD ヒストグラムが0を越えた (勢いが流れの向きに戻った)。環境: 組織Aの流れ (3日+半日) がそろっている",
          "MC4": "15分足の MACD ヒストグラムが0を越えた (勢いが流れの向きに戻った)。環境: 4時間足の一目 (雲と転換線・基準線) が同じ向き"}
