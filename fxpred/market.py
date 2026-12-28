"""為替市場が開いているか (時計役 worker/src.js と同じ決まり)。
日曜 20:00 UTC 〜 金曜 22:00 UTC を『開いている』とする (夏冬の1時間のずれを含めて広めに取る)。
`python -m fxpred.market` は開いていれば 0、閉まっていれば 1 で終わる (Actions で、閉まっている間は見張りを始めないために使う)。
標準ライブラリだけで動く (部品を入れる前に判断できる)"""
import sys
from datetime import datetime, timezone


def holiday(d: datetime | None = None) -> str | None:
    """曜日に関係なく世界の為替が止まる時間 (UTC)。クリスマス 12/25 8〜22時、年始 12/31 22時〜1/1 22時。止まっていなければ None。
    2026-12-29: Dukascopy の1分足で 2016〜2025年の平日の12/25 と 1/1 は、毎年この時間に値が無い。知らずに『見張りが止まった』と誤って知らせ、
    休み明けの2日間は『足の抜け』で全部の合図を止める作りだった"""
    d = d or datetime.now(timezone.utc)
    if d.month == 12 and d.day == 25 and 8 <= d.hour < 22:
        return "クリスマス"
    if (d.month == 12 and d.day == 31 and d.hour >= 22) or (d.month == 1 and d.day == 1 and d.hour < 22):
        return "年始"
    return None


def is_open(d: datetime | None = None) -> bool:
    d = d or datetime.now(timezone.utc)
    if holiday(d):
        return False
    wd, h = d.weekday(), d.hour          # 月=0 … 土=5, 日=6
    if wd == 5:
        return False
    if wd == 6 and h < 20:
        return False
    if wd == 4 and h >= 22:
        return False
    return True


def lookback(open_hours: float, now: datetime | None = None) -> float:
    """市場が開いていた時間で open_hours 分さかのぼるのに要る、暦の上の時間 (2026-12-06: 週末をはさむと、
    『48時間以内のけん制』が土日で切れ、週明けに介入警戒が外れていた)。最長 open_hours + 72 時間"""
    from datetime import timedelta
    now = now or datetime.now(timezone.utc)
    t, got, cal = now, 0.0, 0.0
    while got < open_hours and cal < open_hours + 72:
        t -= timedelta(hours=1); cal += 1
        if is_open(t):
            got += 1
    return cal


def open_hours(a: datetime, b: datetime) -> float:
    """a から b までのうち、市場が開いている時間の長さ (15分きざみ)"""
    from datetime import timedelta
    t, n, q = a, 0, timedelta(minutes=15)
    while t + q <= b and n < 40000:
        n += is_open(t); t += q
    return n * 0.25


def since_open(now: datetime | None = None, limit: float = 120) -> float:
    """最後に市場が開いてから何時間か (閉まっていれば 0)"""
    from datetime import timedelta
    now = now or datetime.now(timezone.utc)
    h = 0.0
    while h < limit and is_open(now - timedelta(hours=h)):
        h += 0.25
    return h


def next_close(now: datetime | None = None, within: float = 8) -> tuple[datetime, datetime] | None:
    """within 時間以内に市場が閉まるなら (閉まる時刻, 次に開く時刻)。今閉まっている・まだ先なら None"""
    from datetime import timedelta
    now = now or datetime.now(timezone.utc)
    if not is_open(now):
        return None
    q = timedelta(minutes=15)
    t = now.replace(minute=now.minute // 15 * 15, second=0, microsecond=0)
    a = next((t + q * k for k in range(int(within * 4) + 1) if not is_open(t + q * k)), None)
    if a is None:
        return None
    return a, next(a + q * k for k in range(4 * 24 * 7) if is_open(a + q * k))


if __name__ == "__main__":
    if sys.argv[1:] == ["holiday"]:          # `python fxpred/market.py holiday`: 休場 (12/25・1/1) なら 0。時計役からの起動もここで止める
        x = holiday()
        print(f"{x}の休場" if x else "休場ではない")
        sys.exit(0 if x else 1)
    o = is_open()
    print("市場は開いています" if o else "市場が閉まっているため、見張り・分析をしません (週末・休場の無駄な実行を止める)")
    sys.exit(0 if o else 1)
