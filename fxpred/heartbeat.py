"""部品の生存確認 (2026-12-08 利用者『全て解決して』の1: 組織2・見逃しの反省が4〜5日、議論が毎時の大半、誰も気づかずに止まっていた)。
各部品は動き終わった時に beat(名前) を呼ぶ (失敗した時は ok=False と理由)。journal/heartbeat.csv に、部品ごとに1時間に1行まで足す
(行を足すだけなので、5分監視と毎時の分析が同時に保存しても両方残る)。
点検部隊『部品の生存確認』が、市場が開いている間に、決まった時間より長く成功の記録が無い部品を NG にする。
部品を足した時は EXPECT にも足す (どれだけ空いたら止まっているとみなすか)"""
import os
import time

LOG = os.path.join(os.path.dirname(__file__), "..", "journal", "heartbeat.csv")
# 部品 → (成功の記録がこの時間より古ければ止まっている, 市場が開いている時だけ見るか)
EXPECT = {
    "5分監視": (1, True), "保有中の見張り": (1, True), "速報の見張り": (1, True), "組織2以降": (2, True),
    "方向の会議": (3, True), "買い派と売り派の議論": (4, True), "ユーロの見張り": (3, True),
    "見逃しの反省": (80, False), "夜の復習": (80, False),   # 毎晩1回。土日をはさむと最大約72時間あく
    # 2026-12-09 利用者の案『各部分が動いたら信号を1つだけ出し、それで判断して点検を節約』: 心拍を全部の定期の部品に広げる
    "毎時の分析": (2, True), "点検部隊": (2, True), "15分足の判定": (1, True), "朝の予想": (80, False), "週次の見直し": (200, False),
}
ADDED = {"15分足の判定": "2026-12-09 16:30", "毎時の分析": "2026-12-09 16:00", "点検部隊": "2026-12-09 16:00", "朝の予想": "2026-12-09 16:00", "週次の見直し": "2026-12-09 16:00"}   # 後から足した部品は、足した時から数える
_DONE: set = set()


def _tail(n=400) -> list[list[str]]:
    if not os.path.exists(LOG):
        return []
    with open(LOG, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 60000))
        lines = f.read().decode("utf-8", "replace").splitlines()[1:]
    return [ln.split(",", 3) for ln in lines[-n:] if ln.count(",") >= 2]


def version() -> str:
    """動いているコードの版 (GitHub の commit の先頭7文字) と、作戦・張りの設定の指紋"""
    import hashlib
    h = hashlib.sha1()
    for f in ("live.json", "risk.json", "notify.json"):
        try:
            h.update(open(os.path.join(os.path.dirname(__file__), "..", "config", f), "rb").read())
        except Exception:
            pass
    return f"版 {os.getenv('GITHUB_SHA', 'local')[:7]} 設定 {h.hexdigest()[:8]}"


def beat(name: str, ok: bool = True, note: str = "") -> None:
    """部品が動いた印。成功は1時間に1行まで (失敗は毎回残す)。記録に失敗しても部品の動きは止めない"""
    if os.getenv("FX_QUIET_NOLOG"):
        return
    try:
        now = time.time()
        if ok:
            if name in _DONE:
                return
            for r in reversed(_tail()):
                if r[1] == name and r[2] == "ok":
                    t = __import__("calendar").timegm(time.strptime(r[0], "%Y-%m-%d %H:%M"))
                    if now - t < 50 * 60:
                        _DONE.add(name)
                        return
                    break
        new = not os.path.exists(LOG)
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            if new:
                f.write("time_utc,part,status,note\n")
            f.write(f"{time.strftime('%Y-%m-%d %H:%M', time.gmtime(now))},{name},{'ok' if ok else 'fail'},"
                    f"{str(note)[:120].replace(',', ' ').replace(chr(10), ' ')}\n")
        if ok:
            _DONE.add(name)
    except Exception:
        pass


def stale(now: float | None = None, market_open: bool | None = None) -> list[str]:
    """止まっている疑いの部品 (名前: 最後の成功・最後の失敗の理由)"""
    import pandas as pd
    now = now or time.time()
    if market_open is None:
        try:
            from . import market
            market_open = market.is_open()
        except Exception:
            market_open = True
    rows = _tail(5000)
    try:      # 記録を始めて間もない部品は、まだ1回目が来ていないだけかもしれない
        first = pd.Timestamp(open(LOG).readlines()[1].split(",")[0], tz="UTC").timestamp()
    except Exception:
        first = now
    last_ok, last_fail = {}, {}
    for r in rows:
        (last_ok if r[2] == "ok" else last_fail)[r[1]] = r
    out = []
    wd = pd.Timestamp(now, unit="s", tz="UTC")
    wk_open = (wd - pd.Timedelta(days=(wd.weekday() + 1) % 7)).normalize() + pd.Timedelta(hours=21)   # 直近の日曜 21時 (UTC) = 週明け
    if wk_open > wd:
        wk_open -= pd.Timedelta(days=7)
    since_open = (wd - wk_open).total_seconds() / 3600
    for name, (hours, only_open) in EXPECT.items():
        if only_open and (not market_open or since_open < hours + 1):     # 週明けすぐは、週末の空きを止まったと数えない
            continue
        r = last_ok.get(name)
        age = None if r is None else (now - pd.Timestamp(r[0], tz="UTC").timestamp()) / 3600
        start = pd.Timestamp(ADDED[name], tz="UTC").timestamp() if name in ADDED else first
        if age is None and (now - start) / 3600 < hours:
            continue
        if age is None or age > hours:
            f = last_fail.get(name)
            why = f" / 最後の失敗 {f[0]}: {f[3] if len(f) > 3 else ''}" if f else ""
            out.append(f"{name}: " + ("成功の記録なし" if age is None else f"最後の成功から {age:.0f}時間") + why)
    return out
