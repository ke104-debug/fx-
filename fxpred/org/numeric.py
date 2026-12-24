"""組織2・3 (数字の議論型・押し目と戻りの専門) 2026-12-08 利用者の指示『2の無料で数値の形いいね。2と3と4も一度動かしてみよう』。

- AI を使わない。根拠はすべて数字 (15分足から計算。確定した足だけ)。23年の検証と本番で同じ関数を使う
- まずは紙の上の記録だけ (チャンス通知は出さない)。成績は journal/org234.csv と週次の見直しで見る
- 入る・利確・損切りはシステムが決める: 損切り 1ATR (15分足)・利確 2R・最長24時間。評価は手数料 (時間帯の倍率) とスワップ込み

組織2 (議論型): まとめ役 + 買い派・売り派・見送り派。3往復
  1往復目: 買い派・売り派がそれぞれの向きの根拠 (流れ・一目・勢い・移動平均・20日の向き・前日の高値安値) を出す
  2往復目: 反論 = 相手の根拠と、見送り派の『今入ると負ける理由』(値幅が小さい・行き過ぎ・トレンドが弱い・急な動きの直後)
  3往復目: まとめ役は基本は見送り。勝った側の根拠の数が負けた側を MARGIN 以上上回り、見送り派の理由が HOLD_MAX 以下の時だけ入る
組織3 (押し目と戻りの専門): 2026-12-24 利用者の指示で、旧 組織3 (買い専門) と 旧 組織4 (売り専門) を1つに統合。
  流れ (3日+半日) が上なら押し目だけを買い、下なら戻りだけを売る。流れは1つなので、買いと売りは同時に出ない (対立は無くなった)
  押し目 = 直近3時間に20本平均から 0.5ATR 以上離れ、15分足の MACD が流れの向きに戻った所。根拠3つ以上・見送りの理由1つ以下
  旧の合図 (RSI 40 からの戻り) は 2つ合わせて 年22回・-0.08R。統合後は 年164回・+0.056R (作る +0.053 / 確かめ +0.060)
  注意: 流れの向きに適当に入っても +0.06 / +0.05R で差が無い。効いているのは流れで、入る時の上手さはまだ証明できていない
  合図の足は組織1・C部と重なる (絞り込みと決済が違う)。組織4 はスキャルピング専門になった (fxpred/org/scalper.py)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MARGIN = 3        # 組織2: 勝った側の根拠の数 - 負けた側 (23年の作る期間 ≤2015 で一番良かった値。3〜5を比べた)
HOLD_MAX = 1      # 組織2: 見送り派の理由がこれ以下なら入れる
TREND_MIN = 3     # 組織3: その向きの根拠の数 (3〜5を作る期間 ≤2015 で比べた)
PULL_ATR, PULL_BARS = 0.5, 12     # 組織3: 直近12本 (3時間) に20本平均から逆へ 0.5ATR 以上離れたことがある = 押し目・戻り
SL, TP, HOLD_H = 1.0, 2.0, 24

DIR_NAMES = {"flow": "流れ (3日+半日)", "ichi4h": "4時間足の一目", "macd": "15分足の MACD", "ema": "15分足 20>50本平均",
             "d20": "20日平均の向き", "pday": "前日の高値・安値の外"}
HOLD_NAMES = {"squeeze": "値幅が小さい (帯の幅が下位15%)", "weak": "トレンドが弱い (ADX 15未満)", "shock": "急な動きの直後 (1本で普段の3倍)",
              "far": "行き過ぎ (20本平均から2.5ATR以上)"}


def evidence(d: pd.DataFrame) -> dict:
    """d は explore.bars(tf=None, src=15分足) の結果。各根拠 +1 買い / -1 売り / 0、見送りの理由 (True/False)"""
    from .. import flowtiming as ft, macd_live
    c = d.Close
    ev = {"flow": ft.trend(d, 3.0, .5), "ichi4h": macd_live.env4h(d), "macd": np.sign(d.mh.fillna(0).values).astype(int),
          "ema": np.where(d.ema20 > d.ema50, 1, -1), "d20": np.where(d.up_d, 1, -1)}
    day = (d.index + pd.Timedelta(hours=2)).normalize()      # 日本時間7時区切り (UTC 22時)
    g = d.groupby(day)
    ph = g.High.max().shift(1).reindex(day).values
    pl = g.Low.min().shift(1).reindex(day).values
    ev["pday"] = np.where(c.values > ph, 1, np.where(c.values < pl, -1, 0))
    dist = (c - d.ema20) / d.atr
    hold = {"squeeze": (d.bbw_rank < 0.15).values, "weak": (d.adx < 15).values, "shock": (d.ret1_z.abs() > 3).values}
    far_up, far_dn = (dist > 2.5).values, (dist < -2.5).values
    return {"dir": ev, "hold": hold, "far_up": far_up, "far_dn": far_dn}


def decide(d: pd.DataFrame, margin: int = MARGIN, hold_max: int = HOLD_MAX, trend_min: int = TREND_MIN) -> dict:
    """各組織の合図 (+1/-1/0) を全部の足について。合図は条件が成り立った最初の足だけ (続いている間は出さない)"""
    e = evidence(d)
    D = np.vstack(list(e["dir"].values()))
    buy, sell = (D == 1).sum(0), (D == -1).sum(0)
    hold = np.vstack(list(e["hold"].values())).sum(0)
    hb, hs = hold + e["far_up"], hold + e["far_dn"]
    jh = d.jst_h.values
    ok_time = ~np.isin(jh, (1, 2, 3, 4, 5, 6, 7, 8))       # 1〜8時は全部の組織で23年マイナス (12/07 の検証)
    o2 = np.where(ok_time & (buy - sell >= margin) & (hb <= hold_max), 1, np.where(ok_time & (sell - buy >= margin) & (hs <= hold_max), -1, 0))
    flow, m = e["dir"]["flow"], e["dir"]["macd"]
    pm = np.r_[0, m[:-1]]
    dist = (d.Close - d.ema20) / d.atr
    dipped = (dist.rolling(PULL_BARS).min() < -PULL_ATR).values        # 押し目があった
    popped = (dist.rolling(PULL_BARS).max() > PULL_ATR).values         # 戻りがあった
    o3 = np.where(ok_time & (flow == 1) & (buy >= trend_min) & dipped & (pm <= 0) & (m > 0) & (hb <= hold_max), 1,
                  np.where(ok_time & (flow == -1) & (sell >= trend_min) & popped & (pm >= 0) & (m < 0) & (hs <= hold_max), -1, 0))

    def edge(s):
        p = np.r_[0, s[:-1]]
        return np.where((s != 0) & (s != p), s, 0)
    return {"O2": edge(o2), "O3": o3, "buy": buy, "sell": sell, "hb": hb, "hs": hs, "ev": e}


def debate_text(d: pd.DataFrame, r: dict, i: int = -1) -> dict:
    """最後の足の議論 (3往復) を記録用の文に。すべての派の主張を残す"""
    e = r["ev"]
    pro = {s: [DIR_NAMES[k] for k, v in e["dir"].items() if v[i] == s] for s in (1, -1)}
    holds = [HOLD_NAMES[k] for k, v in e["hold"].items() if v[i]]
    far = {1: bool(e["far_up"][i]), -1: bool(e["far_dn"][i])}
    b, s_ = int(r["buy"][i]), int(r["sell"][i])
    win = 1 if b > s_ else -1 if s_ > b else 0
    lose = -win
    r1 = f"買い派 {b}つ: {'・'.join(pro[1]) or 'なし'} / 売り派 {s_}つ: {'・'.join(pro[-1]) or 'なし'}"
    r2 = ("見送り派: " + ("・".join(holds + (["行き過ぎ (" + ('上' if far[win] and win == 1 else '下') + ")"] if win and far[win] else [])) or "反対の理由なし")
          + (f" / 負けた側の一番強い反論: {pro[lose][0]}" if win and pro[lose] else ""))
    sig = int(r["O2"][i])
    r3 = ("まとめ役: " + (f"{'買い' if sig == 1 else '売り'} (根拠の差 {abs(b - s_)}・見送りの理由 {int(r['hb'][i] if sig == 1 else r['hs'][i])})" if sig
                          else f"見送り (根拠の差 {abs(b - s_)} < {MARGIN} か、見送りの理由が多い)"))
    return {"r1": r1, "r2": r2, "r3": r3}
