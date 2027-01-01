"""通貨をまたぐリスクの枠 (2027-01-01 利用者の承認)。ドル円の買いとユーロ円の買いは、どちらも円を売る同じ賭け → 合わせて 1R まで。
今の通知はドル円だけで、同じ向きは1つの決まりがあるので、通知は変わらない。ユーロ円を通知に上げる時は必ずこれを通す。今は紙の成績の集計に使う"""
import pandas as pd

LEGS = {"USDJPY": ("USD", "JPY"), "EURJPY": ("EUR", "JPY"), "EURUSD": ("EUR", "USD")}
CAP = 1.


def net(held) -> dict:
    """held: [(通貨ペア, 向き ±1, R)] → 通貨ごとの賭けの合計 (＋ = 買い持ち)"""
    out = {}
    for p, s, r in held:
        a, b = LEGS[p]; out[a] = out.get(a, 0.) + s * r; out[b] = out.get(b, 0.) - s * r
    return out


def room(pair, side, held) -> float:
    """新しく入れる大きさ (R)。どの通貨の片寄りも CAP を超えない分だけ"""
    n = net(held); a, b = LEGS[pair]
    return round(max(0., min(CAP - side * n.get(a, 0.), CAP + side * n.get(b, 0.), CAP)), 6)


def capped(t: pd.DataFrame) -> pd.DataFrame:
    """紙の取引 (pair, side, time_utc, exit_utc, R) を、枠の中に入る大きさにそろえる。列 size を足す"""
    t = t.sort_values("time_utc").reset_index(drop=True); held, size = [], []
    for r in t.itertuples():
        held = [h for h in held if h[3] > r.time_utc]
        z = room(r.pair, int(r.side), [h[:3] for h in held]); size.append(z)
        if z:
            held.append((r.pair, int(r.side), z, r.exit_utc))
    return t.assign(size=size)
