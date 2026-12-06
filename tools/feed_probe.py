"""速いニュースの入手先の下見 (2026-12-06 利用者『早いニュースの取得先を調べて』)。無料の RSS を読み、
届くか・新しさ・同じ出来事を載せた時刻 (Google ニュースと比べる) を出す。通知しない・記録しない"""
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET

import pandas as pd

FEEDS = {
    "investingLive (旧ForexLive)": "https://investinglive.com/feed/",
    "investingLive news": "https://investinglive.com/feed/news/",
    "ForexLive (旧)": "https://www.forexlive.com/feed/news",
    "FinancialJuice": "https://www.financialjuice.com/feed.ashx?xy=rss",
    "FXStreet": "https://www.fxstreet.com/rss/news",
    "Investing.com 為替": "https://www.investing.com/rss/news_1.rss",
    "Bloomberg markets": "https://feeds.bloomberg.com/markets/news.rss",
    "Bloomberg economics": "https://feeds.bloomberg.com/economics/news.rss",
    "CNBC economy": "https://www.cnbc.com/id/20910258/device/rss/rss.html",
    "WSJ markets": "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",
    "FRB (公式)": "https://www.federalreserve.gov/feeds/press_all.xml",
    "日銀 (公式)": "https://www.boj.or.jp/rss/whatsnew.xml",
    "財務省 (公式)": "https://www.mof.go.jp/news.rss",
    "NHK 経済": "https://www.nhk.or.jp/rss/news/cat5.xml",
    "NHK 主要": "https://www.nhk.or.jp/rss/news/cat0.xml",
    "Yahoo!ニュース 経済": "https://news.yahoo.co.jp/rss/topics/business.xml",
    "Yahoo!ニュース 経済 (全体)": "https://news.yahoo.co.jp/rss/categories/business.xml",
    "時事 (ランキング)": "https://www.jiji.com/rss/ranking.rdf",
    "日経 (wor.jp)": "https://assets.wor.jp/rss/rdf/nikkei/news.rdf",
    "ロイター 日本語 (wor.jp)": "https://assets.wor.jp/rss/rdf/reuters/top.rdf",
    "ブルームバーグ 日本語 (wor.jp)": "https://assets.wor.jp/rss/rdf/bloomberg/top.rdf",
    "みんかぶ FX": "https://fx.minkabu.jp/news/rss",
    "Google ニュース (今の入手先)": "https://news.google.com/rss/search?q=%E5%86%86+OR+%E6%97%A5%E9%8A%80+OR+%E7%82%BA%E6%9B%BF&hl=ja&gl=JP&ceid=JP:ja",
}
KEY = re.compile(r"円|日銀|植田|為替|介入|財務相|片山|FRB|FOMC|利上げ|yen|JPY|BOJ|Ueda|Fed\b|FOMC|Katayama|intervention|Powell|Warsh", re.I)
EVENTS = {"日銀1.5%へ (12/6 共同のスクープ)": re.compile(r"1[.・]5|1\.5%|1.5 ?percent", re.I),
          "片山財務相・介入": re.compile(r"片山|Katayama|介入|intervention", re.I),
          "FRB 利上げ (12/9-10)": re.compile(r"FRB.*利上げ|Fed.*hike|rate hike.*Fed", re.I)}
NS = {"dc": "http://purl.org/dc/elements/1.1/", "a": "http://www.w3.org/2005/Atom", "r": "http://purl.org/rss/1.0/"}


def items(xml: bytes):
    root = ET.fromstring(xml)
    out = []
    for it in list(root.iter("item")) + list(root.iter("{http://purl.org/rss/1.0/}item")) + list(root.iter("{http://www.w3.org/2005/Atom}entry")):
        title = it.findtext("title") or it.findtext("r:title", namespaces=NS) or it.findtext("a:title", namespaces=NS) or ""
        d = it.findtext("pubDate") or it.findtext("dc:date", namespaces=NS) or it.findtext("a:updated", namespaces=NS) or it.findtext("a:published", namespaces=NS)
        t = pd.to_datetime(d, utc=True, errors="coerce") if d else pd.NaT
        out.append((t, title.strip()))
    return out


def main():
    now = pd.Timestamp.now(tz="UTC")
    rows = []
    for name, url in FEEDS.items():
        t0 = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (fx-news-probe)"})
            xml = urllib.request.urlopen(req, timeout=15).read()
            its = items(xml)
            ok = f"{len(its)}件"
        except Exception as e:
            its, ok = [], f"だめ ({type(e).__name__}: {str(e)[:40]})"
        sec = time.time() - t0
        ts = [t for t, _ in its if t is not pd.NaT and pd.notna(t)]
        newest = (now - max(ts)).total_seconds() / 60 if ts else None
        rel = [x for x in its if KEY.search(x[1])]
        rows.append((name, ok, sec, newest, len(rel), len(ts) == len(its)))
        print(f"\n## {name}: {ok}・{sec:.1f}秒・一番新しい {'?' if newest is None else f'{newest:.0f}分前'}・ドル円に関係 {len(rel)}件・時刻あり {len(ts)}/{len(its)}")
        for ev, rx in EVENTS.items():
            hit = sorted([x for x in its if rx.search(x[1]) and pd.notna(x[0])], key=lambda x: x[0])
            if hit:
                print(f"   [{ev}] 最初 {(hit[0][0] + pd.Timedelta(hours=9)):%m/%d %H:%M} JST: {hit[0][1][:70]}")
        for t, ti in sorted(rel, key=lambda x: (pd.Timestamp.min.tz_localize("UTC") if pd.isna(x[0]) else x[0]), reverse=True)[:4]:
            print(f"   {'' if pd.isna(t) else f'{(t + pd.Timedelta(hours=9)):%m/%d %H:%M}'} {ti[:80]}")
    print("\n# まとめ (名前・届いたか・秒・一番新しい記事・関係の件数)")
    for r in rows:
        print(" | ".join(str(x if not isinstance(x, float) else round(x, 1)) for x in r))


if __name__ == "__main__":
    main()
