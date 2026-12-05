"""組織F (候補): 五十日の仲値の後に売る。**通知しない見張り (記録だけ)** (2026-12-05 利用者の承認『見張りいいよ』)。
週末の研究所の時刻で決まる取引 (journal/weekend_events.csv) で見つかった:
  五十日 (5・10・15・20・25日と月末。休みなら前の営業日) の 9:55 に売り、11:00 に手じまい。
  23年 (1分足・往復0.4pips): 1回 +2.81pips (作る +2.40 / 確かめ +3.26・t 5.6・2022年以降 +3.97・プラスの年 22/23)、他の平日は +0.70
  ばらつき (1回の標準偏差) は約16pips と大きい。研究は損切りなし。見張りでは念のため 30pips の損切りを置く (研究ではほぼ届かない幅)
- 5分監視 (quick.py) から呼ぶ。9:55〜10:40 (日本時間) に初めて動いた回で、9:55 に始まる1分足の始値で紙の上の売りを記録する
  (監視が遅れても入る値段は 9:55。損切りの判定も 9:55 からの1分足でたどる)
- 手じまいは positions.check の期限 (11:00 に始まる1分足の始値)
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


def check(st: dict, now_epoch: int, bars: list, dry: bool = False) -> list:
    """通知は返さない (記録だけ)"""
    now = pd.Timestamp(now_epoch, unit="s", tz="UTC").tz_convert("Asia/Tokyo")
    h = now.hour + now.minute / 60
    if not (9 + 55 / 60 <= h < 10 + 40 / 60):
        return []
    today = f"{now:%Y-%m-%d}"
    if st.get("gt_day") == today:
        return []
    if not is_gotobi(now.tz_localize(None)):
        st["gt_day"] = today
        return []
    t955 = int(now.replace(hour=9, minute=55, second=0, microsecond=0).timestamp())
    b = [x for x in bars if x[0] == t955]
    if not b or b[0][1] is None:
        print("(組織F) 9:55 の1分足が無いので今日は記録しない")
        st["gt_day"] = today
        return []
    st["gt_day"] = today
    e = float(b[0][1])
    from . import positions, scan
    if any(p.get("key") == KEY for p in positions.load()):
        return []
    stop = round(e + STOP_PIPS / 100, 3)
    if not dry:
        scan.log_signal(pd.Timestamp(t955, unit="s", tz="UTC"), KEY, {"side": -1, "entry": e, "stop": stop, "target": None}, 0,
                        "記録のみ(組織F 見張り)", sent=False, conditions="五十日の仲値の後")
        positions.add(-1, e, stop, e - 50.0, KEY, t955, silent=True)
    print(f"(組織F 五十日の仲値) 紙の上で 売り {e:.3f} (9:55) 損切り {stop:.3f}・11:00 に手じまい")
    return []
