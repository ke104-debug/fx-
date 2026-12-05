"""組織E (候補): 5分足 × ロンドン・ニューヨークの始まり。**通知しない見張り (記録だけ)** (2026-12-05 利用者の承認)。
利用者の目的『組織Aを上回る必要はない。短い足で取引を何度も行って利益を上げる組織』の最初の候補。
- 5分足が確定するたび、Yahoo の5分足 (60日) で組織Aと同じ形の合図を作る: 流れ (3日+半日、日数で同じ長さ) がそろった中の押し目のトレンド転換ライン
- 時間帯は現地時刻 (夏時間を考える): ロンドン 7:00-10:00 / ニューヨーク 8:00-11:00 の間に確定した足だけ。平日だけ
- 損切り 1ATR (5分足)・2R で建値・4ATR (5分足) で追いかけ・最長4時間。1つずつ持つ
- 紙の上の取引として journal/positions_log.csv・closed.csv に記録 (key = OP、silent)。通知はしない
23年 (1分足・手数料+滑り 往復0.4pips): 1日約1回・+0.135R (作る +0.088 / 確かめ +0.191)・適当に入ると -0.009R。reports/short_org.md
本番の成績を見てから、通知するかを利用者と決める"""
import numpy as np
import pandas as pd

KEY = "OP"
WIN = (("Europe/London", 7, 10), ("America/New_York", 8, 11))
HOLD_H = 4


def _bars5() -> pd.DataFrame | None:
    try:
        import yfinance as yf
        x = yf.download("USDJPY=X", period="60d", interval="5m", progress=False, auto_adjust=False)
        x.columns = x.columns.get_level_values(0)
        x.index = pd.to_datetime(x.index, utc=True)
        x = x[["Open", "High", "Low", "Close"]].dropna()
        return x[x.index + pd.Timedelta(minutes=5) <= pd.Timestamp.now(tz="UTC")]     # 確定した足だけ
    except Exception as e:
        print("(組織E) 5分足を取れませんでした:", e)
        return None


def in_window(t_close: pd.Timestamp) -> str | None:
    """足が確定した時刻が、どこかの市場の始まりの時間帯なら、その名前"""
    for tz, a, b in WIN:
        x = t_close.tz_convert(tz)
        h = x.hour + x.minute / 60
        if x.weekday() < 5 and a < h <= b:
            return "ロンドン" if "London" in tz else "ニューヨーク"
    return None


def signals(d: pd.DataFrame) -> np.ndarray:
    from . import flowtiming as ft
    old = ft.PER_DAY
    try:
        ft.PER_DAY = 288          # 5分足で 3日・半日を同じ日数にする (研究と同じ)
        return ft.trendline_signal(d, big=3.0, mid=0.5)
    finally:
        ft.PER_DAY = old


def check(st: dict, now_epoch: int, price: float, dry: bool = False) -> list:
    """5分監視から呼ぶ。通知は返さない (記録だけ)"""
    now = pd.Timestamp(now_epoch, unit="s", tz="UTC")
    # 時間帯の外ならデータも取らない (余計な取得を増やさない)
    if not in_window(now.floor("5min")) and not in_window(now.floor("5min") - pd.Timedelta(minutes=5)):
        return []
    raw = _bars5()
    if raw is None or len(raw) < 2000:
        return []
    last = raw.index[-1]
    slot = f"{last:%Y-%m-%d %H:%M}"
    if st.get("op_slot") == slot:
        return []
    st["op_slot"] = slot
    t_close = last + pd.Timedelta(minutes=5)
    where = in_window(t_close)
    if not where or now - t_close > pd.Timedelta(minutes=10):        # 古い足では入らない
        return []
    from . import explore as ex, positions, scan
    d = ex.bars(tf=None, src=raw.copy())
    d = d[d.atr > 0]
    s = int(signals(d)[-1])
    print(f"(組織E 5分足×{where}の始まり) 合図 {s}")
    if not s:
        return []
    a = float(d.atr.iat[-1])
    stop = price - s * a
    if any(p.get("key") == KEY for p in positions.load()):
        print("(組織E) 見張り中の取引があるので入らない (1つずつ)")
        return []
    if not dry:
        scan.log_signal(now.floor("min"), KEY, {"side": s, "entry": price, "stop": stop, "target": None}, 0, "記録のみ(組織E 見張り)",
                        sent=False, conditions=f"5分足×{where}の始まり")
        positions.add(s, price, stop, price + s * 50.0, KEY, int(now.timestamp()), atr=a, silent=True)
    print(f"(組織E) 紙の上で {'買い' if s == 1 else '売り'} {price:.3f} 損切り {stop:.3f} ({a * 100:.1f}pips)")
    return []
