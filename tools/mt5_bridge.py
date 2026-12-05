"""MT5 → このシステムへの値動きの橋渡し (2026-12-05 利用者が MT5 を入れた。目的: 短い足の精度向上)。
**利用者の Windows パソコンで動かす** (MT5 の Python 連携は Windows 専用。MT5 を起動・ログインしたままにする)。
注文は出さない (読み取りだけ。自動売買は readiness.stability を満たすまで行わない)。

すること:
  1. MT5 からドル円の 1分足・5分足 (最大 MT5 が持っている分) と、今のスプレッドを読む
  2. data/mt5/ に CSV で書く (USDJPY_M1.csv・USDJPY_M5.csv・spread.csv)
  3. --push を付けると、GitHub の data-mt5 ブランチに上書きで送る (main の履歴を汚さない)。5分監視がそこから読む予定

使い方 (Windows の PowerShell、リポジトリのフォルダで):
  pip install MetaTrader5 pandas
  python tools/mt5_bridge.py --check          # つながるか・ドル円の名前・スプレッドを表示するだけ
  python tools/mt5_bridge.py                  # CSV を書く
  python tools/mt5_bridge.py --loop 60 --push # 60秒ごとに書いて送り続ける
口座の番号・パスワードはここに書かない (MT5 にログインしておけば不要)。口座の残高も読まない・書かない"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import pandas as pd

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "mt5")


def _mt5():
    try:
        import MetaTrader5 as mt5
    except ImportError:
        sys.exit("MetaTrader5 が入っていません: pip install MetaTrader5 pandas (Windows だけ)")
    if not mt5.initialize():
        sys.exit(f"MT5 につながりません: {mt5.last_error()}  (MT5 を起動してログインしてから、もう一度)")
    return mt5


def find_symbol(mt5) -> str:
    """業者ごとにドル円の名前が違う (USDJPY / USDJPY.oj / USDJPYm など)"""
    names = [s.name for s in (mt5.symbols_get() or []) if s.name.upper().startswith("USDJPY")]
    if not names:
        sys.exit("ドル円 (USDJPY…) の銘柄が見つかりません。MT5 の気配値表示にドル円を出してください")
    name = sorted(names, key=len)[0]
    mt5.symbol_select(name, True)
    return name


def rates(mt5, sym, tf, n) -> pd.DataFrame:
    r = mt5.copy_rates_from_pos(sym, tf, 0, n)
    if r is None or len(r) == 0:
        return pd.DataFrame()
    d = pd.DataFrame(r)
    d["time"] = pd.to_datetime(d.time, unit="s")      # MT5 の時刻は業者のサーバー時刻 (多くは GMT+2/+3)。下で UTC に直す
    return d[["time", "open", "high", "low", "close", "tick_volume", "spread"]]


def server_offset(mt5, sym) -> pd.Timedelta:
    """サーバー時刻と UTC の差 (最新のティックの時刻と今の UTC から、30分単位で丸める)"""
    t = mt5.symbol_info_tick(sym)
    now = pd.Timestamp.now(tz="UTC")
    diff = pd.Timestamp(t.time, unit="s") - now.tz_localize(None)
    if abs(diff) <= pd.Timedelta(hours=4):        # 値が動いている時 (平日) は実際のずれを測る
        return pd.Timedelta(minutes=round(diff.total_seconds() / 1800) * 30)
    # 週末などでティックが古い時: 多くの業者の決まり (NY の夏時間なら UTC+3、冬は UTC+2) と仮定する
    ny = now.tz_convert("America/New_York")
    off = pd.Timedelta(hours=3 if ny.dst() else 2)
    print(f"(注意) 最新のティックが古いので、サーバー時刻は UTC+{off.components.hours} と仮定。平日にもう一度 --check で確かめてください")
    return off


def once(mt5, sym, check=False):
    info = mt5.symbol_info(sym)
    tick = mt5.symbol_info_tick(sym)
    off = server_offset(mt5, sym)
    pt = info.point
    spread_pips = (tick.ask - tick.bid) * 100
    now = datetime.now(timezone.utc)
    if check:
        acc = mt5.account_info()
        print(f"MT5 につながりました: 業者 {acc.company if acc else '?'}・{'デモ' if acc and acc.trade_mode == 0 else '本番'}口座")
        print(f"ドル円の名前: {sym}・小数 {info.digits}桁・今 {tick.bid:.3f}/{tick.ask:.3f}・スプレッド {spread_pips:.1f}pips・サーバー時刻のずれ {off}")
    os.makedirs(OUT, exist_ok=True)
    for tf, name, n in ((mt5.TIMEFRAME_M1, "M1", 99999), (mt5.TIMEFRAME_M5, "M5", 99999)):
        d = rates(mt5, sym, tf, n)
        if d.empty:
            print(f"{name}: 足を取れませんでした")
            continue
        d["time"] = (d.time - off).dt.tz_localize("UTC")
        d["spread"] = d.spread * pt * 100            # 足ごとの最小スプレッド (pips)
        d.to_csv(os.path.join(OUT, f"USDJPY_{name}.csv"), index=False)
        if check:
            print(f"{name}: {len(d)}本 {d.time.iat[0]:%Y-%m-%d %H:%M} 〜 {d.time.iat[-1]:%Y-%m-%d %H:%M} UTC・スプレッドの中央 {d.spread.median():.2f}pips")
    sp = os.path.join(OUT, "spread.csv")
    pd.DataFrame([{"time_utc": f"{now:%Y-%m-%d %H:%M:%S}", "bid": tick.bid, "ask": tick.ask, "spread_pips": round(spread_pips, 2)}]).to_csv(
        sp, mode="a", header=not os.path.exists(sp), index=False)


def push():
    """data/mt5 だけを data-mt5 ブランチに上書きで送る (作業中のブランチには触れない)"""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    env = dict(os.environ, GIT_INDEX_FILE=os.path.join(root, ".git", "mt5_index"))
    run = lambda *a: subprocess.run(["git", *a], cwd=root, env=env, capture_output=True, text=True, check=True).stdout.strip()
    run("read-tree", "--empty")
    run("add", "-f", "data/mt5")
    tree = run("write-tree")
    commit = run("commit-tree", tree, "-m", f"MT5 の値動き {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    subprocess.run(["git", "push", "-f", "origin", f"{commit}:refs/heads/data-mt5"], cwd=root, capture_output=True, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--loop", type=int, default=0, help="この秒数ごとにくり返す (0 = 1回だけ)")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    mt5 = _mt5()
    sym = find_symbol(mt5)
    while True:
        try:
            once(mt5, sym, check=a.check)
            if a.push:
                push()
            print(f"{datetime.now():%H:%M:%S} 書きました" + (" (data-mt5 に送信)" if a.push else ""), flush=True)
        except Exception as e:
            print("エラー:", e, flush=True)
            if not mt5.initialize():
                print("MT5 につなぎ直せません。MT5 が起動しているか確かめてください")
        if not a.loop or a.check:
            break
        time.sleep(a.loop)
    mt5.shutdown()


if __name__ == "__main__":
    main()
