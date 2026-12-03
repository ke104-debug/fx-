"""指標の発表直後の速報 (2026-12-03 利用者の指示: 『中以上の指標の結果は即教えて。発表と同時ぐらいのレベルがいい』)。
5分監視の各回の始めに、別のプロセスとして起動する (5分監視の流れを止めない)。
- その回の5分間 (起動から WINDOW 秒以内) に発表がある 🟠 Medium・🔴 High の指標 (米ドル・円) を探す
- あれば発表の時刻まで待ち、発表の約40秒後 (1分足が1本確定した頃) にドル円の反応を通知: 1分・2分の動き (普段の何倍か)・向き・予想/前回
- 結果の数字は、無料で即時に取れる配信元がまだ無い (Forex Factory の無料配信には結果が入らない)。数字は約15分後のレポート (event_report) で送る
- 同じ指標を2回送らないよう journal/release_log.csv に記録 (答え合わせにも使う)。AI は使わない (費用なし)"""
import os
import sys
import time

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
LOG = os.path.join(ROOT, "journal", "release_log.csv")
WINDOW = 300          # この回が受け持つ時間 (5分監視の間隔)
AFTER = 40            # 発表から何秒後に通知するか


def _due(now: pd.Timestamp) -> list[tuple[pd.Timestamp, list[dict]]]:
    from . import calendar as cal
    sent = set(pd.read_csv(LOG, dtype=str).key) if os.path.exists(LOG) else set()
    by = {}
    for e in cal.events(impacts=("High", "Medium")):
        dt = (e["time"] - now).total_seconds()
        key = f"{e['time']:%Y-%m-%d %H:%M}"
        if -60 <= dt < WINDOW and key not in sent:
            by.setdefault(e["time"], []).append(e)
    return sorted(by.items())


def _bars():
    import yfinance as yf
    x = yf.download("USDJPY=X", period="5d", interval="1m", progress=False, auto_adjust=False)
    x.columns = x.columns.get_level_values(0)
    x.index = pd.to_datetime(x.index, utc=True)
    return x[["Open", "High", "Low", "Close"]].dropna()


def message(t: pd.Timestamp, evs: list[dict], x: pd.DataFrame) -> tuple[str, str]:
    from . import calendar as cal
    before = x[x.index < t]
    p0 = float(before.Close.iat[-1]) if len(before) else float(x.Open.iat[0])
    after = x[x.index >= t]
    hi = float(after.High.max()) if len(after) else p0
    lo = float(after.Low.min()) if len(after) else p0
    last = float(after.Close.iat[-1]) if len(after) else p0
    mv = (last - p0) * 100
    usual = float((before.Close.diff().abs().tail(1440).median() or 0.005) * 100) or 0.5    # ふだんの1分の動き (pips)
    big = abs(mv) / usual
    arrow = "⬆️ 上へ" if mv > 0 else "⬇️ 下へ" if mv < 0 else "→ ほぼ動かず"
    hot = max((e["impact"] for e in evs), key=lambda i: i == "High")
    title = f"⚡ 発表 {'🔴' if hot == 'High' else '🟠'} {evs[0]['title'][:24]}{' ほか' if len(evs) > 1 else ''}　USD/JPY {last:.2f}"
    L = [cal.fmt(e) for e in evs]
    L += ["━━━━━━━━━━",
          f"**発表直後のドル円: {arrow} {mv:+.1f}pips**（{p0:.3f} → {last:.3f}、ふだんの1分の約{big:.0f}倍）",
          f"発表後の高値 {hi:.3f}・安値 {lo:.3f}（上 {(hi - p0) * 100:+.1f} / 下 {(lo - p0) * 100:+.1f}pips）"]
    if big >= 5:
        L.append("⚠️ 大きく動いた。指標直後は値が飛びやすく、損切りが滑りやすい")
    elif big < 2:
        L.append("反応は小さい (結果がほぼ予想どおりか、ほかの材料待ち)")
    L.append("結果の数字は約15分後のレポートで送ります (無料で即時に数字が取れる配信元が無いため、まず値動きで速報)")
    return title, "\n".join(L)


def run(now: pd.Timestamp | None = None, dry: bool = False) -> int:
    from . import notify
    now = now or pd.Timestamp.now(tz="UTC")
    due = _due(now)
    if not due:
        return 0
    n = 0
    for t, evs in due:
        claim = os.path.join(ROOT, "state", f"release_{t:%Y%m%d%H%M}.lock")   # 前の回のプロセスと同じ指標を取り合わない
        try:
            os.makedirs(os.path.dirname(claim), exist_ok=True)
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        wait = (t - pd.Timestamp.now(tz="UTC")).total_seconds() + AFTER
        if wait > 0 and not dry:
            time.sleep(wait)
        x = None
        for _ in range(4):                       # 発表の足がまだ無ければ15秒ずつ待つ (最長1分)
            try:
                x = _bars()
                if len(x[x.index >= t]) or dry:
                    break
            except Exception as e:
                print("(発表の速報) 1分足を取れず:", e)
            if not dry:
                time.sleep(15)
        if x is None or not len(x):
            continue
        title, body = message(t, evs, x)
        print(title); print(body)
        if not dry:
            notify.send(title, body, 15105570, ops=False)
            row = pd.DataFrame([{"key": f"{t:%Y-%m-%d %H:%M}", "titles": " / ".join(e["title"] for e in evs),
                                 "impact": "/".join(e["impact"] for e in evs), "sent_utc": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M:%S}",
                                 "delay_s": round((pd.Timestamp.now(tz="UTC") - t).total_seconds())}])
            row.to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)
        n += 1
    return n


if __name__ == "__main__":
    try:
        run(dry="--dry" in sys.argv)
    except Exception as e:      # 5分監視に影響させない
        print("(発表の速報) エラー:", e)
    sys.exit(0)
