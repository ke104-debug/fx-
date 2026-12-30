"""外から情報を取る先 (取得先) の見張り (2026-12-02 利用者の指摘 K014: ユーロの取得が止まっても気づく点検が無かった。
こういうことに自主的に気づけるように)。

1. 取得先ごとの試験 (probe): 実際に少しだけ取ってみて、取れたか・新しいか・値段がありえる範囲かを確かめる
2. 漏れの自動発見 (unwatched): コードを読み、取得先 (URL のホスト・Yahoo の銘柄・FRED の系列) を全部拾い出す。
   下の SOURCES に載っていない取得先があれば『見張られていない取得先』として NG にする
   → 新しい取得先をコードに足した時、見張りを足し忘れても点検部隊が気づく

取得に失敗した時に黙って空・古いままになる作りの取得先 (FRED・財務省・指標の予定表・ニュースの見出し・Yahoo の他の市場) を、特にここで見る"""
import ast
import glob
import io
import json
import os
import re
import time
import urllib.request

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
UA = {"User-Agent": "Mozilla/5.0"}


def _get(url: str, timeout=30) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def _age_days(t) -> float:
    t = pd.Timestamp(t)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return (pd.Timestamp.now(tz="UTC") - t).total_seconds() / 86400


# ---------------------------------------------------------------- 取得先ごとの試験 (戻り値: (ok, 説明))
def p_yahoo_usdjpy():
    from . import quick
    b = quick.fetch_1m()
    age = (time.time() - b[-1][0]) / 60
    ok = 100 < b[-1][4] < 250
    return ok and age < 30, f"ドル円1分足 {b[-1][4]:.3f} ({age:.0f}分前)"


def p_yahoo_markets():
    """米株・日経・VIX・金・原油・ドル指数・米10年 (毎時の分析の相場の材料)。銘柄ごとに空になっていないか"""
    import yfinance as yf
    from .org.data import YAHOO
    d = yf.download(list(YAHOO), period="10d", interval="1d", progress=False, auto_adjust=False)["Close"]
    bad, ok_n = [], 0
    for k, name in YAHOO.items():
        s = d[k].dropna() if k in d else pd.Series(dtype=float)
        if s.empty:
            bad.append(f"{name} が空")
        elif _age_days(s.index[-1]) > 5:
            bad.append(f"{name} の最新が {_age_days(s.index[-1]):.0f}日前")
        else:
            ok_n += 1
    return not bad, " / ".join(bad) or f"他の市場 {ok_n}銘柄すべて取得"


def p_yahoo_eur():
    from .org import strength
    d = strength.fetch()
    if d is None or d.empty:
        return False, "ユーロドル・ユーロ円を取れない"
    age = (pd.Timestamp.now(tz="UTC") - d.index[-1]).total_seconds() / 3600
    ok = age < 3 and 0.8 < d.eu.iat[-1] < 1.6 and 100 < d.ej.iat[-1] < 250
    return ok, f"ユーロドル {d.eu.iat[-1]:.4f}・ユーロ円 {d.ej.iat[-1]:.2f} ({age:.1f}時間前)"


def p_fred():
    from .org.data import FRED, _fred
    bad = []
    for sid, name in FRED.items():
        try:
            s = _fred(sid)
            lim = 75 if sid.endswith("M156N") else 7          # 月次の系列は公表が遅い
            if _age_days(s.index[-1]) > lim:
                bad.append(f"{name} の最新が {_age_days(s.index[-1]):.0f}日前")
        except Exception as e:
            bad.append(f"{name} を取れない ({type(e).__name__})")
    return not bad, " / ".join(bad) or f"米国の金利 (FRED) {len(FRED)}系列すべて新しい"


def p_mof():
    from .org.data import jgb
    j = jgb().dropna(how="all")
    if j.empty:
        return False, "日本の国債金利 (財務省) を取れない"
    age = _age_days(j.index[-1])
    return age < 7, f"日本の国債金利 (財務省) 最新 {j.index[-1]:%m/%d} ({age:.0f}日前)"


def p_calendar():
    """システムが実際に使う予定表 (calendar.fetch・1時間ごとに取り直して保存) が新しく、今週を含んでいるか。
    2026-12-02: 以前は点検のたびに取得先へ直接取りに行き、取りすぎで断られて (429) NG になっていた"""
    import time as _t
    from . import calendar as cal
    data = cal.fetch()
    if not data:
        return False, "指標の予定表が空 (取れず、保存した予定表も無い)"
    age_h = (_t.time() - os.path.getmtime(cal.CACHE)) / 3600 if os.path.exists(cal.CACHE) else 0
    if age_h > 12:
        return False, f"指標の予定表を {age_h:.0f}時間 取り直せていない (古い予定表を使っている)"
    ts = pd.to_datetime([x["date"] for x in data], utc=True)
    now = pd.Timestamp.now(tz="UTC")
    ok = ts.min() <= now + pd.Timedelta(days=2) and ts.max() >= now - pd.Timedelta(days=3)
    usd = sum(1 for x in data if x.get("country") == "USD" and x.get("impact") == "High")
    return ok, f"指標の予定表 {len(data)}件 (今週の米国の重要指標 {usd}件、{ts.min():%m/%d}〜{ts.max():%m/%d})"


def _google_refused() -> bool:
    import json, time
    from . import specialists
    try:
        return json.load(open(specialists._RSS_CACHE)).get("_backoff", 0) > time.time()
    except Exception:
        return False


def _recent_news() -> int:
    d = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "journal", "news_alerts.csv"), usecols=[0], on_bad_lines="skip")
    t = pd.to_datetime(d.iloc[:, 0], utc=True, errors="coerce")
    return int((t >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=24)).sum())


def p_news():
    from . import specialists
    n = specialists.headlines("ドル円", hours=24)
    m = specialists.headlines("Fed OR Treasury yields", hours=24, lang="en")
    if not n and not m and _google_refused():      # 2026-12-30: 点検の機械だけが断られ (429)、5分監視は取れているのに『0件』と毎晩 NG にしていた
        k = _recent_news()                          # 5分監視の側が断られ続けた時は、点検『黙った失敗』が別に見つける
        return k > 0, f"点検からの検索は断られた (429)。5分監視は24時間に速報の候補 {k}件"
    return len(n) > 0 and len(m) > 0, f"ニュースの見出し 24時間 日本語 {len(n)}件・英語 {len(m)}件"


def p_discord_webhook():
    """通知の送り先。送らずに確かめる方法が無いので、直近の送信の記録と、送信の失敗がログに出ていないかで見る (実行ログの点検と合わせて)"""
    p = os.path.join(ROOT, "journal", "notify_log.csv")
    d = pd.read_csv(p)
    last = pd.to_datetime(d.time_utc, utc=True).max()
    age = (pd.Timestamp.now(tz="UTC") - last).total_seconds() / 3600
    return age < 12, f"Discord への通知 最後に送れたのは {age:.1f}時間前"


def p_discord_bot():
    """Discord で統括AIと話す (利用者のコメントにボスが返信)。ボットの鍵が無いと黙って止まる"""
    from .org import discord_chat
    if not discord_chat.enabled():
        return True, "Discord のボットは使わない (2026-12-10 利用者の方針・config/notify.json discord_bot=false)"
    p = os.path.join(ROOT, "journal", "boss_chat.csv")
    n = 0
    if os.path.exists(p):
        d = pd.read_csv(p, dtype=str)
        n = int(d.get("asker", pd.Series(dtype=str)).astype(str).str.contains("Discord").sum())
    if os.getenv("GITHUB_ACTIONS") and not os.getenv("DISCORD_BOT_TOKEN"):
        # システムのミスではなく利用者の設定待ち (None)。NG と分けて毎回『設定待ち』として出し続ける。
        # 同じ点検の NG に混ぜると、別の取得先が本当に止まった時に見分けられず、安定運用の判定も落としてしまう
        return None, "ボットの鍵 (DISCORD_BOT_TOKEN) が GitHub に未登録 → Discord で統括AIと話す機能は使えない"
    return True, f"Discord のボット: Discord からの質問への返事 これまで {n}件"


def p_discord_ops():
    """システムの連絡 (点検・統括AIの督促など) の通知先。未登録なら相場のチャンネルに送る (利用者の設定待ち)"""
    if os.getenv("GITHUB_ACTIONS") and not os.getenv("DISCORD_WEBHOOK_URL_OPS"):
        return None, "システムの連絡の通知先 (DISCORD_WEBHOOK_URL_OPS) が GitHub に未登録 → 点検・ボスの連絡も相場のチャンネルに送っている"
    return True, "システムの連絡の通知先あり"


def p_cftc():
    d = pd.read_csv(os.path.join(ROOT, "config", "cftc_jpy.csv"))
    age = _age_days(d.iloc[-1, 0])
    return age < 17, f"CFTC の建玉 (週1回) 最新 {d.iloc[-1, 0]} ({age:.0f}日前)"


def p_arxiv():
    """論文の調べ物 (夜だけ・通知には使わない)。混んでいると断られる (429) ので、少し待って1回やり直す"""
    import time as _t
    url = "https://export.arxiv.org/api/query?search_query=all:forex&max_results=1"
    try:
        x = _get(url, 30)
    except Exception as e:
        if "429" not in str(e):
            raise
        _t.sleep(20)
        x = _get(url, 30)
    return b"<entry>" in x, "arXiv (論文) に届く"


def p_fast_news():
    """速い入手先 (2026-12-06): FinancialJuice・Bloomberg・FRB・日銀。4つのうち3つ以上に届けば正常。どれが読めないかを出す"""
    from .specialists import FAST_FEEDS
    ok, bad = [], []
    for name, url in FAST_FEEDS.items():
        if "財務省" in name:
            continue                 # 財務省は別の試験で見る
        try:
            x = _get(url, 15)
            (ok if (b"<item" in x or b"<entry" in x) else bad).append(name)
        except Exception as e:
            bad.append(f"{name} ({type(e).__name__})")
    return len(ok) >= 3, f"速い入手先 届いた {len(ok)}/{len(ok) + len(bad)}" + (f" (読めない: {', '.join(bad)})" if bad else "")


def p_openalex():
    x = _get("https://api.openalex.org/works?search=exchange%20rate&per-page=1", 30)
    return b'"results"' in x, "OpenAlex (論文) に届く"


def p_groq_gemini():
    """AI の無料枠。直近6時間に1回でも答えが返っているか (どちらかが止まると、速報・点検の AI が黙って弱くなる)"""
    out, ok = [], True
    for f, col in (("groq_usage.csv", "outcome"), ("gemini_usage.csv", "outcome")):
        d = pd.read_csv(os.path.join(ROOT, "journal", f), dtype=str)
        d = d[pd.to_datetime(d.time_utc.str[:16], utc=True, errors="coerce") >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=6)]
        n_ok = int((d[col] == "ok").sum())
        out.append(f"{f.split('_')[0]} 6時間で成功 {n_ok}/{len(d)}回")
        if f.startswith("groq") and len(d) >= 5 and n_ok == 0:
            ok = False
    return ok, " / ".join(out)


# 取得先の一覧。keys = コードに出てくる取得先 (ホスト名・Yahoo の銘柄・FRED の系列)。
# probe が None のものは、理由 (どの点検が見ているか) を why に書く
def p_twelve():
    """Twelve Data (2つ目の値段の取得先。2026-12-10 利用者が登録)。鍵が無ければ利用者の設定待ち。1回の確かめで1回分を使う (1日800回まで)"""
    if os.getenv("GITHUB_ACTIONS") and not os.getenv("TWELVEDATA_API_KEY"):
        return None, "Twelve Data の鍵 (TWELVEDATA_API_KEY) が GitHub に未登録 → Yahoo が止まった時の代わりが無い"
    from . import twelve
    x = twelve.bars15(5)
    if x is None or x.empty:
        return False, "Twelve Data から15分足を取れない"
    age = (pd.Timestamp.now(tz="UTC") - x.index[-1]).total_seconds() / 3600
    return True, f"Twelve Data の15分足 最新は {age:.1f}時間前"


SOURCES = [
    dict(name="Yahoo ドル円 (1分足・15分足・1時間足)", keys=["query1.finance.yahoo.com", "USDJPY=X", "JPY=X"], probe=p_yahoo_usdjpy, light=True),
    dict(name="Yahoo 他の市場", keys=["^GSPC", "^N225", "^VIX", "GC=F", "CL=F", "DX-Y.NYB", "^TNX"], probe=p_yahoo_markets, light=False),
    dict(name="Twelve Data ドル円 (予備の15分足)", keys=["api.twelvedata.com"], probe=p_twelve, light=False),
    dict(name="Yahoo ユーロドル・ユーロ円", keys=["EURUSD=X", "EURJPY=X"], probe=p_yahoo_eur, light=True),
    dict(name="FRED (米国の金利)", keys=["fred.stlouisfed.org", "DGS2", "DGS10", "DFF", "IRLTLT01JPM156N"], probe=p_fred, light=False),
    dict(name="財務省 (日本の国債金利)", keys=["www.mof.go.jp"], probe=p_mof, light=False),
    dict(name="指標の予定表", keys=["nfs.faireconomy.media"], probe=p_calendar, light=True),
    dict(name="ニュースの見出し (Google ニュース)", keys=["news.google.com"], probe=p_news, light=True),
    dict(name="Discord への通知 (webhook)", keys=["discord.com"], probe=p_discord_webhook, light=True),
    dict(name="Discord で統括AIと話す (ボット)", keys=["discord.com/api"], probe=p_discord_bot, light=True),
    dict(name="Discord のシステムの連絡の通知先", keys=[], probe=p_discord_ops, light=True),
    dict(name="CFTC の建玉", keys=["www.cftc.gov"], probe=p_cftc, light=False),
    dict(name="arXiv (論文)", keys=["export.arxiv.org", "arxiv.org"], probe=p_arxiv, light=False),
    dict(name="OpenAlex (論文・週末の研究所)", keys=["api.openalex.org"], probe=p_openalex, light=False),
    dict(name="速報の速い入手先 (FinancialJuice・Bloomberg・FRB・日銀)", keys=["www.financialjuice.com", "feeds.bloomberg.com", "www.federalreserve.gov", "www.boj.or.jp"],
         probe=p_fast_news, light=True),
    dict(name="AI (Groq・Gemini)", keys=["api.groq.com", "generativelanguage.googleapis.com"], probe=p_groq_gemini, light=True),
    dict(name="利益カレンダーのページ (claude.ai)", keys=["claude.ai"], probe=None, why="取得先ではない。Claude が載せるページの住所を説明に書いてあるだけ (fxpred/pnlcal.py)"),
    dict(name="GitHub (実行の記録)", keys=["api.github.com", "github.com"], probe=None, why="点検『全部の定期の仕事』が毎時 GitHub から実行の記録を読む (読めなければ NG)"),
]


def check(deep: bool = False) -> tuple[bool, str]:
    """light=True の試験は毎時、それ以外は毎晩 (deep)。週末は市場の値段の試験を飛ばす"""
    from . import market
    open_ = market.is_open()
    bad, good, wait = [], [], []
    for s in SOURCES:
        if s.get("probe") is None or (not deep and not s.get("light")):
            continue
        if not open_ and s["name"].startswith(("Yahoo", "Discord への通知")):
            continue
        try:
            ok, msg = s["probe"]()
        except Exception as e:
            ok, msg = False, f"試験が失敗 ({type(e).__name__} {str(e)[:60]})"
        if ok is None:
            wait.append(f"{s['name']}: {msg}")
            continue
        (good if ok else bad).append(f"{s['name']}: {msg}")
    miss = unwatched()
    if miss:
        bad.append("見張られていない取得先 (コードにあるのに一覧に無い): " + ", ".join(miss[:8]))
    w = (" | 利用者の設定待ち (ミスではない): " + " / ".join(wait)) if wait else ""
    return not bad, ((" / ".join(bad) + " | 正常 " + str(len(good)) + "件") if bad else "取得先 " + str(len(good)) + "件すべて正常: " + " / ".join(g.split(":")[0] for g in good)) + w


# ---------------------------------------------------------------- 漏れの自動発見
def found_in_code() -> dict[str, list[str]]:
    """コードに出てくる取得先 → それが出てくるファイル"""
    out: dict[str, list[str]] = {}
    files = glob.glob(os.path.join(ROOT, "fxpred", "**", "*.py"), recursive=True)
    for f in files:
        rel = os.path.relpath(f, ROOT)
        if rel in ("fxpred/sources.py",) or "/zoo" in rel:
            continue
        try:
            t = ast.parse(open(f, encoding="utf-8").read())
        except SyntaxError:
            continue
        for n in ast.walk(t):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                for h in re.findall(r"https?://([A-Za-z0-9.-]+)(/api)?", n.value):
                    key = h[0] + (h[1] if h[0] == "discord.com" else "")
                    out.setdefault(key, []).append(rel)
            if isinstance(n, ast.Call):
                fn = ast.unparse(n.func)
                if fn.endswith(("yf.download", "yf.Ticker")) and n.args:
                    a = n.args[0]
                    vals = [a.value] if isinstance(a, ast.Constant) else [e.value for e in getattr(a, "elts", []) if isinstance(e, ast.Constant)]
                    for v in vals:
                        if isinstance(v, str):
                            out.setdefault(v, []).append(rel)
                if fn.endswith("_fred") and n.args and isinstance(n.args[0], ast.Constant):
                    out.setdefault(n.args[0].value, []).append(rel)
    return out


def unwatched() -> list[str]:
    known = {k for s in SOURCES for k in s["keys"]}
    # 研究・検証専用 (通知・運用には使わない) の取得先は、使う時に人が確かめる
    research_only = {"fxpred/replay.py", "fxpred/strategies.py", "fxpred/portfolio.py", "fxpred/daily.py", "fxpred/data.py", "fxpred/macro.py"}
    miss = []
    for k, files in found_in_code().items():
        if k in known or k.startswith(("localhost", "example")) or k in ("www.w3.org", "purl.org"):     # XML の名前空間 (取得先ではない)
            continue
        if all(f in research_only for f in files):
            continue
        miss.append(f"{k} ({files[0]})")
    return sorted(set(miss))


if __name__ == "__main__":
    print(found_in_code().keys())
    print("見張られていない:", unwatched())
    print(check(deep=True))
