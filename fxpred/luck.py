"""取引の損益を『指標・重要な速報の前後で得た分』と『それ以外で得た分』に分ける (2026-12-02 利用者の指摘 K013)。
ニュースや指標の急な動きで儲かった時は偶然の要素がある。作戦そのものの力 (それ以外の分) と分けて見る。
- 指標: journal/events.csv の発表時刻 (重要な米国の指標など)。速報: journal/news_alerts.csv の重要度3以上 (見出しの時刻)
- 前後の時間: 発表の15分前 〜 60分後 (重なる時間はまとめる)
- 値段: Yahoo の15分足の終値 (日中の足は時刻のずれなし。日足だけ約1日ずれる注意は fxpred/daily.py)。
  保有の始めと終わりは実際の入った値・決済した値を使う
週次の見直しで報告する。記録 (closed.csv) は向きと値段と pips だけ (金額・数量は持たない)"""
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
J = lambda *p: os.path.join(ROOT, "journal", *p)
BEFORE, AFTER = pd.Timedelta(minutes=15), pd.Timedelta(minutes=60)


def windows() -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    ev = []
    try:
        e = pd.read_csv(J("events.csv"), usecols=["time_utc", "title"])
        ev += [(pd.Timestamp(r.time_utc, tz="UTC"), f"指標 {r.title}") for r in e.itertuples()]
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("luck:22", _qe)
        pass
    try:
        n = pd.read_csv(J("news_alerts.csv"), usecols=["headline_utc", "importance", "summary"])
        n = n[pd.to_numeric(n.importance, errors="coerce") >= 3]
        ev += [(pd.Timestamp(r.headline_utc, tz="UTC"), f"速報 {str(r.summary)[:20]}") for r in n.itertuples()]
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("luck:28", _qe)
        pass
    out = []
    for t, name in sorted(ev):
        a, b = t - BEFORE, t + AFTER
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b), out[-1][2] + " / " + name)
        else:
            out.append((a, b, name))
    return out


def split(trades: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    """trades: side, entry, exit, opened, closed (UTC)。close: 15分足の終値 (足の始まりの時刻)。各取引の pips を2つに分ける"""
    ws = windows()
    px = close.copy()
    px.index = px.index + pd.Timedelta(minutes=15)          # 終値はその足の終わりの値
    rows = []
    for r in trades.itertuples():
        o, c = pd.Timestamp(r.opened, tz="UTC"), pd.Timestamp(r.closed, tz="UTC")
        total = (float(r.exit) - float(r.entry)) * int(r.side) * 100
        ev, names = 0.0, []
        for a, b, name in ws:
            a2, b2 = max(a, o), min(b, c)
            if a2 >= b2:
                continue
            pa = float(r.entry) if a2 == o else float(px.asof(a2))
            pb = float(r.exit) if b2 == c else float(px.asof(b2))
            if pa != pa or pb != pb:
                continue
            ev += (pb - pa) * int(r.side) * 100
            names.append(name)
        rows.append({"id": r.id, "total": round(total, 1), "event": round(ev, 1), "other": round(total - ev, 1), "events": " / ".join(names)[:80]})
    return pd.DataFrame(rows)


def report(days: int = 7) -> list[str]:
    from . import live_tl, explore as ex
    c = pd.read_csv(J("closed.csv"), dtype=str)
    c = c[pd.to_datetime(c.closed, utc=True, errors="coerce") >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)]
    c = c[~c.result.astype(str).str.contains("後から計算")]           # 見張りから消えて後から計算した取引は除く
    if c.empty:
        return [f"指標・速報で得た分とそれ以外の分: 直近{days}日の決済なし"]
    raw = live_tl._bars15()
    if raw is None:
        return ["指標・速報で得た分とそれ以外の分: 値段を取れず計算できない"]
    s = split(c, raw["Close"] if "Close" in raw else raw.iloc[:, 3])
    s["who"] = ["あなた" if str(i).startswith("U-") else "システムの合図" for i in s.id]
    out = [f"指標・速報で得た分とそれ以外の分 (直近{days}日、指標・重要度3以上の速報の15分前〜60分後を『指標・速報』とする)"]
    for who, g in s.groupby("who"):
        out.append(f"- {who}: {len(g)}回 合計 {g.total.sum():+.1f}pips = 指標・速報の時間 {g.event.sum():+.1f} / それ以外 {g.other.sum():+.1f}"
                   f" (それ以外だけで勝った回 {int((g.other > 0).sum())}/{len(g)})")
    for r in s.itertuples():
        out.append(f"  - {r.id}: {r.total:+.1f} = 指標・速報 {r.event:+.1f} ({r.events or 'なし'}) / それ以外 {r.other:+.1f}")
    out.append("※『それ以外』が作戦そのものの力に近い。指標・速報の分は向きが逆なら損にもなる偶然の部分")
    return out


if __name__ == "__main__":
    print("\n".join(report(7)))
