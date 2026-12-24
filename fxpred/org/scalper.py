"""組織4 スキャルピング専門 (2026-12-24 利用者『組織3と4をいい感じに統合して、組織4をスキャルピングを極める組織にして』)。
紙の上の記録だけ (通知しない)。5分足・ドル円・最長2時間。1つの型に頼らず、効く時間帯ごとに型を持つ。
- 東京の型: 日本時間 9〜11時に、5分足の MACD が0を下に抜けたら売り (買いは作る期間・確かめる期間とも負けるので出さない)
- 欧米の型: ロンドン 7〜10時・NY 8〜11時 (現地時刻) に、流れ (3日+半日) に沿った押し目の転換ライン抜け。合図は組織1・E部と同じで、決済だけ違う
- 決済: 損切り 3ATR (5分足)・利確なし・2時間で手じまい。短い損切り (1〜1.5ATR) は手数料と細かい揺れで負ける
23年 (1分足・往復0.3pips = 原則固定スプレッド0.2 + 滑り0.1。reports/scalp_org.md):
  東京の型 年221回 +0.117R (作る +0.147 / 確かめ +0.086 / 2022- +0.049)、同じ時間帯に適当に売ると 確かめ +0.027R
  欧米の型 年250回 +0.079R (作る +0.099 / 確かめ +0.056 / 2022- +0.052)、流れの向きに適当に入ると 確かめ +0.022R
合図の計算はここだけに置き、研究と本番で同じものを使う"""
from __future__ import annotations

import numpy as np
import pandas as pd

EXIT = dict(sl=3.0, tp=0.0, trail=0.0, be=0.0, hold=24)     # 5分足で24本 = 2時間
COST = 0.003                                                # 往復 0.3pips (円)
TOKYO = (("Asia/Tokyo", 9, 11),)
WEST = (("Europe/London", 7, 10), ("America/New_York", 8, 11))
WARM = 900                                                  # 流れ (3日 = 864本) が落ち着くまで使わない


def bars5(m1: pd.DataFrame) -> pd.DataFrame:
    """1分足 (確定・途中を含む) → 確定した5分足と指標"""
    from .. import explore as ex
    last = m1.index[-1] + pd.Timedelta(minutes=1)
    x = m1.resample("5min", label="left", closed="left").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    x = x[x.index + pd.Timedelta(minutes=5) <= last]
    d = ex.bars(tf=None, src=x)
    return d[d.atr > 0]


def window(idx: pd.DatetimeIndex, spec) -> np.ndarray:
    """足が確定した時刻が、現地時刻の時間帯の中か (平日だけ・夏時間込み)"""
    out = np.zeros(len(idx), bool)
    for tz, a, b in spec:
        x = (idx + pd.Timedelta(minutes=5)).tz_convert(tz)
        h = x.hour + x.minute / 60
        out |= np.asarray((h > a) & (h <= b) & (x.weekday < 5))
    return out


def tokyo(d: pd.DataFrame) -> np.ndarray:
    m = np.sign(d.mh.fillna(0).values)
    p = np.r_[0, m[:-1]]
    return np.where((p >= 0) & (m < 0) & window(d.index, TOKYO), -1, 0)


def west(d: pd.DataFrame) -> np.ndarray:
    from .. import flowtiming as ft
    old = ft.PER_DAY
    try:
        ft.PER_DAY = 288
        s = ft.trendline_signal(d, big=3.0, mid=0.5)
    finally:
        ft.PER_DAY = old
    return np.where(window(d.index, WEST), s, 0)
