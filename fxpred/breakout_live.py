"""組織D『もみ合い放れ』(2026-12-04 利用者の方針『トレンドの強さを参考に、一目のクモ抜け・移動平均で確認して入るなど、テクニカルをうまく使う』)。
94通りの組み合わせ (きっかけ6 × 向き4 × 強さ4) を先に決めてから23年で検証 (reports/technical_study.md):
- トレンドの強さ (1時間足 ADX) が **弱い (20未満) = もみ合い** の時に、上の足の向きへ15分足で放れた所が一番良かった
  (ADX が強い時に放れで入ると遅い: 強さ別の平均 ADX20未満 +0.103R / 20以上 +0.028R)
- 合図 = 1時間足 ADX 20未満 かつ 次のどれか (向きと同じ側だけ):
  ① 4時間足の一目 (雲の上・転換線>基準線) × 15分足の転換線が基準線を上抜け  (単独 +0.167R・作る +0.090 / 確かめ +0.254・17/23年)
  ② 4時間足の一目 × 15分足で直近20本の高値を抜け                          (単独 +0.158R・+0.082 / +0.236・15/23年)
  ③ 流れ 3日+半日 × 15分足で雲を上抜け                                     (単独 +0.148R・+0.175 / +0.118・15/23年)
  (売りは逆)。出口は組織Aと同じ。まとめて 23年 +0.130R (作る +0.096 / 確かめ +0.170 / 2022- +0.265)・1日約0.7〜1.3回
- 組織A・B・C に足すと 1日 +0.41R → +0.56R、最大下落 -231R → -220R (別の場面で取るので、下落は増えない)
- 注意: 94通りから選んだので、選び過ぎの分だけ実際は弱くなりうる。記録で確かめる"""
import numpy as np
import pandas as pd


def _ichi(h):
    tk = (h.High.rolling(9).max() + h.Low.rolling(9).min()) / 2
    kj = (h.High.rolling(26).max() + h.Low.rolling(26).min()) / 2
    sa = ((tk + kj) / 2).shift(26)
    sb = ((h.High.rolling(52).max() + h.Low.rolling(52).min()) / 2).shift(26)
    return tk, kj, np.maximum(sa, sb), np.minimum(sa, sb)


def adx1h(d: pd.DataFrame, n=14) -> np.ndarray:
    """確定した1時間足の ADX を15分足の確定時刻にそろえる"""
    h = d[["Open", "High", "Low", "Close"]].resample("1h", label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    hi, lo, c = h.High, h.Low, h.Close
    tr = pd.concat([hi - lo, (hi - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    pdm = hi.diff().where((hi.diff() > -lo.diff()) & (hi.diff() > 0), 0.0)
    ndm = (-lo.diff()).where((-lo.diff() > hi.diff()) & (-lo.diff() > 0), 0.0)
    at = tr.ewm(alpha=1 / n).mean()
    pdi, ndi = 100 * pdm.ewm(alpha=1 / n).mean() / at, 100 * ndm.ewm(alpha=1 / n).mean() / at
    ax = (100 * (pdi - ndi).abs() / (pdi + ndi)).ewm(alpha=1 / n).mean()
    ax.index = ax.index + pd.Timedelta(hours=1)
    return ax.reindex(d.index + pd.Timedelta(minutes=15), method="ffill").values


def signals(d: pd.DataFrame) -> dict:
    from . import flowtiming as ft, macd_live
    c, hi, lo = d.Close, d.High, d.Low
    low = np.nan_to_num(adx1h(d), nan=99) < 20
    e4 = macd_live.env4h(d)
    tr = ft.trend(d, 3.0, .5)
    tk, kj, top, bot = _ichi(d)
    x = np.sign((tk - kj).values); px = np.r_[0, x[:-1]]
    tkc = np.where((x == 1) & (px <= 0), 1, np.where((x == -1) & (px >= 0), -1, 0))
    dh, dl = hi.rolling(20).max().shift(), lo.rolling(20).min().shift()
    brk = np.where((c > dh) & (c.shift() <= dh.shift()), 1, np.where((c < dl) & (c.shift() >= dl.shift()), -1, 0))
    cup = (c > top) & (c.shift() <= top.shift()); cdn = (c < bot) & (c.shift() >= bot.shift())
    cld = np.where(cup, 1, np.where(cdn, -1, 0))
    parts = [(np.where(low & (tkc != 0) & (tkc == e4), tkc, 0), "15分足の転換線が基準線を抜けた (環境: 4時間足の一目)"),
             (np.where(low & (brk != 0) & (brk == e4), brk, 0), "15分足で直近20本の高値 (安値) を抜けた (環境: 4時間足の一目)"),
             (np.where(low & (cld != 0) & (cld == tr), cld, 0), "15分足で一目の雲を抜けた (環境: 流れ 3日+半日)")]
    sig = np.zeros(len(d), int); why = [""] * len(d)
    for v, w in parts:
        sig = np.where(sig == 0, v, sig)
    last = [w for v, w in parts if v[-1] != 0 and v[-1] == sig[-1]]
    return {"D1": sig, "why": " / ".join(last), "adx": float(np.nan_to_num(adx1h(d)[-1]))}


def reason(r: dict) -> str:
    return f"もみ合い放れ: 1時間足の ADX {r['adx']:.0f} (20未満 = トレンドが弱い・もみ合い) から、{r['why'] or '上の足の向きへ放れた'}"
