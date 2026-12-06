"""組織F (候補): 五十日の仲値の後に売る。**通知しない見張り (記録だけ)** (2026-12-05 利用者の承認『見張りいいよ』)。
週末の研究所の時刻で決まる取引 (journal/weekend_events.csv) で見つかった:
  五十日 (5・10・15・20・25日と月末。休みなら前の営業日) の 9:55 に売り、11:00 に手じまい。
  23年 (1分足・往復0.4pips): 1回 +2.81pips (作る +2.40 / 確かめ +3.26・t 5.6・2022年以降 +3.97・プラスの年 22/23)、他の平日は +0.70
  ばらつき (1回の標準偏差) は約16pips と大きい。研究は損切りなし。見張りでは念のため 30pips の損切りを置く (研究ではほぼ届かない幅)
- 5分監視 (quick.py) から呼ぶ。9:55〜10:40 (日本時間) に初めて動いた回で、9:55 に始まる1分足の始値で紙の上の売りを記録する
  (監視が遅れても入る値段は 9:55。損切りの判定も 9:55 からの1分足でたどる)
- 手じまいは positions.check の期限 (11:00 に始まる1分足の始値)
- 2026-12-06 朝の買いも足した (GTB): 五十日の 8:00 に買い、9:55 に手じまい。23年: 1回 +2.09pips (作る +1.93 / 確かめ +2.26・2022年以降 +2.16)・
  勝率 57% (作る58%/確かめ56%)・プラスの年 20/23・手数料2倍 (0.8pips) でも +1.69・五十日以外の日は +0.28 (効果は五十日だけ)。
  8:00 は早朝の薄い時間 (5〜7時) の後で、手数料は1.25倍の時間帯。売りと続けると 1日 +4.89pips・勝率 61%
本番の成績を見てから、通知するかを利用者と決める"""
import json
import os

import pandas as pd

KEY = "GT"
STOP_PIPS = 30
HOL = os.path.join(os.path.dirname(__file__), "..", "config", "jp_holidays.json")


def _holidays() -> set:
    try:
        return {pd.Timestamp(x).date() for x in json.load(open(HOL))["days"]}
    except Exception:
        return set()


def is_gotobi(day: pd.Timestamp, hol: set | None = None) -> bool:
    """day (日本時間の日付) が五十日の取引日か。5・10・15・20・25日・月末が休みなら、その前の営業日に移す"""
    hol = _holidays() if hol is None else hol
    biz = lambda t: t.weekday() < 5 and t.date() not in hol
    day = pd.Timestamp(day).normalize()
    if not biz(day):
        return False
    end = day + pd.offsets.MonthEnd(0)
    for dd in (5, 10, 15, 20, 25, None):
        t = end if dd is None else day.replace(day=dd)
        while not biz(t):
            t -= pd.Timedelta(days=1)
        if t == day:
            return True
    return False


LEGS = [   # (作戦, 向き, 入る (時, 分), 見張る終わり (時, 分), 状態の名前)
    ("GTB", 1, (8, 0), (8, 45), "gtb_day"),
    (KEY, -1, (9, 55), (10, 40), "gt_day"),
]


def check(st: dict, now_epoch: int, bars: list, dry: bool = False) -> list:
    """通知は返さない (記録だけ)"""
    for leg in LEGS:
        _leg(st, now_epoch, bars, dry, *leg)
    return []


def _leg(st, now_epoch, bars, dry, key, side, t0, t1, sk):
    now = pd.Timestamp(now_epoch, unit="s", tz="UTC").tz_convert("Asia/Tokyo")
    h = now.hour + now.minute / 60
    if not (t0[0] + t0[1] / 60 <= h < t1[0] + t1[1] / 60):
        return
    today = f"{now:%Y-%m-%d}"
    if st.get(sk) == today:
        return
    st[sk] = today
    if not is_gotobi(now.tz_localize(None)):
        return
    te = int(now.replace(hour=t0[0], minute=t0[1], second=0, microsecond=0).timestamp())
    b = [x for x in bars if x[0] == te]
    if not b or b[0][1] is None:
        print(f"(組織F) {t0[0]}:{t0[1]:02d} の1分足が無いので今日は記録しない ({key})")
        return
    e = float(b[0][1])
    from . import positions, scan
    if any(p.get("key") == key for p in positions.load()):
        return
    stop = round(e - side * STOP_PIPS / 100, 3)
    word = "買い" if side == 1 else "売り"
    if not dry:
        scan.log_signal(pd.Timestamp(te, unit="s", tz="UTC"), key, {"side": side, "entry": e, "stop": stop, "target": None}, 0,
                        "記録のみ(組織F 見張り)", sent=False, conditions="五十日の仲値の前" if side == 1 else "五十日の仲値の後")
        positions.add(side, e, stop, e + side * 50.0, key, te, silent=True)
    print(f"(組織F 五十日の仲値) 紙の上で {word} {e:.3f} ({t0[0]}:{t0[1]:02d}) 損切り {stop:.3f}")
