"""週末の研究所 (2026-12-05 利用者の指示: 『週末は力が余っているので、作戦の模索・テクニカル分析の使い方・論文を読んで学習に使ってほしい。
Claude がシステムを起動して、システムの AI 達に処理させる形』)。市場が閉まっている土日に GitHub Actions で動く (weekend-lab.yml)。
売買の合図・通知の決まりは変えない (研究と記録だけ。候補が出ても、採用は Claude と利用者が確かめてから)。

1. 論文を読む: arXiv (無料の公開 API) から FX・テクニカル分析・短い足の論文の要旨を集め、Groq が要点と『この仕組みで確かめられる形』に直す
   → journal/papers.csv
2. 作戦を探す: Gemini (使えなければ Groq) が、論文の要点・これまでの試行の結果を読み、決まったメニュー (テクニカルの作戦の種類 × 時間足 ×
   時間帯 × 流れの絞り込み × 決済) から新しい組み合わせを提案する。あわせて、まだ試していない組み合わせを機械的にも選ぶ (AI だけに偏らない)
3. 確かめる: 23年分の1分足から作った足で計算 (fxpred/zoo.py の部品: 手数料 往復0.2pips×時間帯の倍率+滑り0.1pips、次の足で入る、
   年末に手じまい)。作る期間 (〜2015) / 確かめる期間 (2016〜)・適当に入る場合と比べる → journal/weekend_trials.csv
   候補の条件: 両期間プラス・年50回以上・適当に入る 200回 の平均より +0.05R 以上で、適当に入って同じくらい勝つ割合 (p値) 5%以下・
   確かめる期間の t値が多重検定の合格線 (これまでの全部の試行で FDR 10%。t値3より低くしない) 以上 (2026-12-13 偶然の当たりの対策)。
   試した数を必ず書く。候補は本番の見張りで確かめてから
4. 学びをまとめる: AI が結果と論文から『効いた・効かなかった・テクニカル分析の使い方・次に試すこと』を書く
   → reports/weekend_lab.md (最新) と journal/weekend_notes.csv (積み上げ)。Discord に要点
送るのは論文の要旨と検証の数字だけ (金額・個人の情報は送らない)。費用: Actions (公開リポジトリ) と AI の無料枠だけ
使い方: python -m fxpred.weekend_lab [--trials 60] [--papers 12] [--dry]"""
import argparse
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
J = lambda *p: os.path.join(ROOT, *p)
PAPERS = J("journal", "lab_papers.csv")      # 週次の見直しの論文の自主学習 (paperstudy.py・papers.csv) とは別。こちらは確かめる形まで出す
TRIALS = J("journal", "weekend_trials.csv")
NOTES = J("journal", "weekend_notes.csv")
REPORT = J("reports", "weekend_lab.md")

# arXiv の金融の分類 (q-fin) に絞り、語句で探す (2026-12-05 初回: 語を AND でつなぐだけでは金星探査などの無関係な論文を拾った)
_QF = "(cat:q-fin.TR OR cat:q-fin.ST OR cat:q-fin.CP OR cat:q-fin.PM OR cat:q-fin.GN)"
QUERIES = [f'{_QF} AND (abs:"foreign exchange" OR abs:forex OR abs:"exchange rate") AND abs:intraday',
           f'{_QF} AND (abs:"foreign exchange" OR abs:forex OR abs:currency) AND abs:"technical analysis"',
           f'{_QF} AND (abs:"foreign exchange" OR abs:currency) AND abs:momentum',
           f'{_QF} AND (abs:"foreign exchange" OR abs:forex) AND (abs:"trading session" OR abs:"market open" OR abs:"time of day")',
           f'{_QF} AND abs:"trend following"', f'{_QF} AND abs:"mean reversion" AND (abs:intraday OR abs:"high frequency")',
           f'{_QF} AND (abs:yen OR abs:"USD/JPY" OR abs:USDJPY)', f'{_QF} AND abs:"technical trading rules"',
           f'{_QF} AND abs:"time series momentum"', f'{_QF} AND (abs:"order flow" AND abs:"foreign exchange")']


TFS = {"5min": 288, "15min": 96, "1h": 24}
WINDOWS = {"いつでも": None, "運用時間 (日本時間10時〜翌1時)": "ops", "東京の始まり (9-11時)": ("Asia/Tokyo", 9, 11),
           "ロンドンの始まり (7-10時)": ("Europe/London", 7, 10), "NYの始まり (8-11時)": ("America/New_York", 8, 11),
           "ロンドン+NYの始まり": "LN", "ロンドンの始まり 2時間 (7-9時)": ("Europe/London", 7, 9), "NYの始まり 2時間 (8-10時)": ("America/New_York", 8, 10),
           "欧州の昼 (10-13時 ロンドン)": ("Europe/London", 10, 13)}
FLT = ["なし", "流れ3日+半日", "流れ20日"]
EXITS = {"損1・2Rで建値・追4": dict(sl=1.0, trail=4.0, be=2.0, hold=10 ** 6), "損1.5・追3": dict(sl=1.5, trail=3.0, hold=10 ** 6),
         "損2・2Rで建値・追6": dict(sl=2.0, trail=6.0, be=2.0, hold=10 ** 6), "損1・追2": dict(sl=1.0, trail=2.0, be=1.0, hold=10 ** 6),
         "損1.5・利3": dict(sl=1.5, tp=3.0), "損1・利1.5": dict(sl=1.0, tp=1.5), "損2・追4": dict(sl=2.0, trail=4.0, hold=10 ** 6),
         # 勝率の高い形 (利確を近く) も試す (2026-12-06 利用者『特定の場面で勝率が高ければ、小さくても積み重ねて大きな利益に』)
         "損1・利1": dict(sl=1.0, tp=1.0), "損1.5・利1": dict(sl=1.5, tp=1.0), "損2・利1": dict(sl=2.0, tp=1.0)}


# ------------------------------------------------------------------ 1. 論文
def fetch_papers(per_query=15) -> list[dict]:
    out, ns = [], {"a": "http://www.w3.org/2005/Atom"}
    for q in QUERIES:
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": q, "start": 0, "max_results": per_query, "sortBy": "relevance"})
        try:
            x = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "fxpred-weekend-lab"}), timeout=30).read()
            for e in ET.fromstring(x).findall("a:entry", ns):
                out.append({"id": e.findtext("a:id", "", ns).split("/abs/")[-1], "title": " ".join(e.findtext("a:title", "", ns).split()),
                            "summary": " ".join(e.findtext("a:summary", "", ns).split())[:1800], "published": e.findtext("a:published", "", ns)[:10],
                            "query": q})
        except Exception as ex:
            print("(論文) 取得できず:", q, type(ex).__name__, ex)
        time.sleep(3.5)          # arXiv の決まり (3秒あける)
    seen, uniq = set(), []
    for p in out:
        if p["id"] and p["id"] not in seen:
            seen.add(p["id"]); uniq.append(p)
    return uniq


SOURCES = J("config", "lab_sources.json")
IDEAS = J("journal", "lab_ideas.csv")       # メニューに無い考え。Claude が利用者に頼まれた時に、計算できる形にして試す


def _get(url, timeout=30) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "fxpred-weekend-lab"}), timeout=timeout).read()


def fetch_openalex(queries, per_query=8) -> list[dict]:
    """OpenAlex (無料・鍵なしの学術論文の目録。学術誌の論文も入る)。要旨がある論文だけ"""
    out = []
    for q in queries:
        url = "https://api.openalex.org/works?" + urllib.parse.urlencode(
            {"search": q, "per-page": per_query, "filter": "has_abstract:true,from_publication_date:1995-01-01",
             "select": "id,title,publication_year,abstract_inverted_index,primary_location,cited_by_count"})
        try:
            for w in json.loads(_get(url)).get("results", []):
                inv = w.get("abstract_inverted_index") or {}
                pos = sorted((i, word) for word, ii in inv.items() for i in ii)
                ab = " ".join(word for _, word in pos)
                src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
                out.append({"id": w["id"].split("/")[-1], "title": " ".join((w.get("title") or "").split()), "summary": ab[:1800],
                            "published": str(w.get("publication_year", "")), "query": q, "source": f"OpenAlex ({src[:40]}・引用{w.get('cited_by_count', 0)})",
                            "url": w["id"]})
        except Exception as ex:
            print("(OpenAlex) 取得できず:", q, type(ex).__name__, ex)
        time.sleep(1)
    return out


def fetch_rss(feeds: dict, per_feed=10) -> list[dict]:
    """研究者・実務家のブログや中央銀行の研究の RSS。題と概要だけ (本文は読まない)"""
    out = []
    for name, url in feeds.items():
        try:
            root = ET.fromstring(_get(url))
            items = root.findall(".//item")
            atom = "{http://www.w3.org/2005/Atom}"
            items = items or root.findall(f".//{atom}entry")
            for it in items[:per_feed]:
                t = it.findtext("title") or it.findtext(f"{atom}title") or ""
                link = it.findtext("link") or ((it.find(f"{atom}link") is not None and it.find(f"{atom}link").get("href")) or "")
                desc = it.findtext("description") or it.findtext(f"{atom}summary") or it.findtext(f"{atom}content") or ""
                desc = re.sub(r"<[^>]+>", " ", desc)
                date = it.findtext("pubDate") or it.findtext(f"{atom}updated") or ""
                if link:
                    out.append({"id": link.strip(), "title": " ".join(t.split()), "summary": " ".join(desc.split())[:1800],
                                "published": date[:16], "query": "", "source": name, "url": link.strip()})
        except Exception as ex:
            print("(RSS) 取得できず:", name, type(ex).__name__, ex)
    return out


def fetch_sources() -> list[dict]:
    """arXiv・OpenAlex・RSS をまとめ、情報源ごとに交互に並べる (1つの情報源に偏らない)"""
    try:
        cfg = json.load(open(SOURCES))
    except Exception:
        cfg = {}
    feeds = dict(cfg.get("rss", {}))
    try:      # 学び: 読んでも関係の薄い情報源は読まない (10件以上読んで、関係の深さの平均が1未満)
        pp = pd.read_csv(PAPERS)
        pp["relevance"] = pd.to_numeric(pp["relevance"], errors="coerce")
        g = pp.dropna(subset=["source"]).groupby("source").relevance.agg(["count", "mean"])
        for name in list(feeds):
            if name in g.index and g.loc[name, "count"] >= 10 and g.loc[name, "mean"] < 1.0:
                print(f"(情報集め) {name} は関係の薄い記事が多いので読まない (平均 {g.loc[name, 'mean']:.1f})")
                feeds.pop(name)
    except Exception:
        pass
    groups = {"arXiv": [{**p, "source": "arXiv", "url": f"https://arxiv.org/abs/{p['id']}"} for p in fetch_papers()],
              "OpenAlex": fetch_openalex(cfg.get("openalex", [])), "RSS": fetch_rss(feeds)}
    for k, v in groups.items():
        print(f"(情報集め) {k}: {len(v)}件")
    out, i = [], 0
    while any(i < len(v) for v in groups.values()):
        out += [v[i] for v in groups.values() if i < len(v)]
        i += 1
    return out


READ = ("FX (為替) の研究者の助手。次の論文・記事の要旨を読み、日本語で答える。要旨に書かれていないことは推測しない。\n"
        "情報源: {source}\n\n"
        "題: {title}\n要旨: {summary}\n\n"
        "この仕組みで確かめられるのは、次のメニューの組み合わせだけ: 作戦の種類 {fams} / 時間足 {tfs} / 時間帯 {wins} / 流れの絞り込み {flts} / 決済 {exits}\n"
        "メニューに無くても、ドル円の値動き (1分足) だけで計算できる考えがあれば『メニューに無い考え』に書く (計算の仕方を具体的に)。"
        "テクニカル指標の使い方 (合図として・絞り込みとして・決済として など) についての知見があれば『テクニカル分析の使い方』に書く。\n"
        'JSON だけを返す: {{"要点": "2〜3文", "FXでの使い道": "1〜2文", "関係の深さ": 0〜3 の整数 (0=FXの売買と無関係), '
        '"確かめる形": [{{"種類": "", "時間足": "", "時間帯": "", "絞り込み": "", "決済": ""}}] (メニューに無い時は空), '
        '"メニューに無い考え": [{{"名前": "", "計算の仕方": ""}}] (無ければ空), "テクニカル分析の使い方": "1文 (無ければ空)", "注意": "1文 (データの期間・コストなど)"}}')


def read_papers(n: int, menu: dict, dry=False) -> pd.DataFrame:
    done = set(pd.read_csv(PAPERS, dtype=str).id) if os.path.exists(PAPERS) else set()
    new = [p for p in fetch_sources() if p["id"] not in done][:n]
    print(f"(論文・記事) 新しい要旨 {len(new)}件を読む")
    from .org import groq
    rows = []
    for k, p in enumerate(new):
        prompt = READ.format(title=p["title"], summary=p["summary"], source=p.get("source", "arXiv"), **menu)
        if dry:
            print(prompt[:400]); continue
        if k:
            time.sleep(5)
        r = groq.call("論文の読み取り", prompt)
        if not isinstance(r, dict) or not isinstance(r.get("要点"), str):
            if r is not None:
                from .org.ai_review import log as _rv
                _rv("論文の読み取り", "groq", r, kind="形が違う出力")
            continue
        rows.append({"id": p["id"], "title": p["title"], "published": p["published"], "query": p["query"], "point": r.get("要点", "")[:400],
                     "use": str(r.get("FXでの使い道", ""))[:300], "relevance": r.get("関係の深さ", ""), "tests": json.dumps(r.get("確かめる形", []), ensure_ascii=False)[:600],
                     "caution": str(r.get("注意", ""))[:200], "read_utc": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}",
                     "source": p.get("source", "arXiv"), "url": p.get("url", ""), "ta_use": str(r.get("テクニカル分析の使い方", "") or "")[:300]})
        ideas = [x for x in (r.get("メニューに無い考え") or []) if isinstance(x, dict) and x.get("名前")]
        try:
            rel = int(r.get("関係の深さ", 0) or 0)
        except Exception:
            rel = 0
        if ideas and rel >= 2:
            from . import jlog
            jlog.append(IDEAS, [{"time_utc": rows[-1]["read_utc"], "name": str(x["名前"])[:80], "how": str(x.get("計算の仕方", ""))[:400],
                                 "from": p["title"][:120], "url": p.get("url", ""), "by": "論文・記事", "status": "未実装"} for x in ideas[:3]])
    d = pd.DataFrame(rows)
    if len(d) and not dry:
        from . import jlog
        jlog.append(PAPERS, d)          # 列が増えても崩れないように
    return d


# ------------------------------------------------------------------ 3. 確かめる (足・合図・計算)
RULE_VER = 2          # 約定と比べ方の決まりの版 (journal/weekend_trials.csv の ver)。1 = 2026-12-23 まで


def _release_marks(d: pd.DataFrame, m1: pd.DataFrame, tf: str) -> tuple[np.ndarray, dict]:
    """指標・中銀の発表がありうる時刻 (scalp_core.RELEASES。発表の無い日も含む) について、
    その足の合図で入ると発表の前後5分になる足 と、発表から5分の1分ごとの安値・高値 (ev_lo0〜4・ev_hi0〜4) を返す (2026-12-24 見直し3)。
    それまでは 8:30 (NY) ちょうどに入る作戦が、値が飛んでも損切りの値で約定する計算で良く見えていた (買いでも売りでも +0.17R)"""
    from .scalp_core import RELEASES, _min_from
    nxt = d.index[1:].append(d.index[-1:] + pd.Timedelta(tf))
    ban = np.zeros(len(d), bool); lag = np.full(len(m1), -1)
    for tz, h, m in RELEASES:
        a = _min_from(nxt, tz, h, m); ban |= (a >= -5) & (a < 5)
        b = _min_from(m1.index, tz, h, m); lag = np.where((b >= 0) & (b < 5), b, lag)
    ev = {}
    for q in range(5):
        x = m1[lag == q]
        g = x.groupby(x.index.floor(tf)).agg({"Low": "min", "High": "max"}).reindex(d.index)
        ev[f"ev_lo{q}"], ev[f"ev_hi{q}"] = g.Low.values, g.High.values
    return ban, ev


def _bars(m1, tf):
    from . import zoo
    d = m1.resample(tf, label="left", closed="left").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    c, hi, lo = d.Close, d.High, d.Low
    tr = pd.concat([hi - lo, (hi - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    pd_ = TFS[tf]
    d["jst_h"] = (d.index + pd.Timedelta(hours=9)).hour
    d["wd"] = (d.index + pd.Timedelta(hours=9)).weekday
    d["up"] = c.ewm(span=20 * pd_).mean().diff(pd_) > 0
    d["up3"] = c.ewm(span=3 * pd_).mean().diff(max(pd_ // 10, 1)) > 0
    d.attrs["per_day"] = pd_
    d = d[d.atr > 0]
    from . import flowtiming as ft
    old = ft.PER_DAY; ft.PER_DAY = pd_
    try:
        d["flow"] = ft.trend(d, 3.0, 0.5)
        fams = dict(zoo.families(d, tf))
        if tf == "5min":        # 5分足の転換ライン (組織E と同じ形)
            fams["転換ライン3日+0.5日"] = ft.trendline_signal(d, big=3.0, mid=0.5)
            fams["転換ライン5日+1日"] = ft.trendline_signal(d, big=5.0, mid=1.0)
        c, hi, lo = d.Close, d.High, d.Low      # atr で絞った後の足にそろえる
        # MACD ヒストグラムの0越え (組織C の入り方。流れの絞り込みと組み合わせて使う)
        mh = (c.ewm(span=12).mean() - c.ewm(span=26).mean()); mh = (mh - mh.ewm(span=9).mean()).values
        pm = np.r_[np.nan, mh[:-1]]
        fams["MACDの0越え"] = np.where((mh > 0) & (pm <= 0), 1, np.where((mh < 0) & (pm >= 0), -1, 0))
        # 一目の転換線を抜ける (組織D の確認に使う形)
        tk = (hi.rolling(9).max() + lo.rolling(9).min()) / 2
        fams["転換線を抜ける"] = np.where((c > tk) & (c.shift(1) <= tk.shift(1)), 1, np.where((c < tk) & (c.shift(1) >= tk.shift(1)), -1, 0))
        fams.update(_research_fams(d, tf))
    finally:
        ft.PER_DAY = old
    ban, ev = _release_marks(d, m1, tf)
    d = d.assign(ban=ban, **ev)
    fams = {k: np.where(ban, 0, np.nan_to_num(np.asarray(v, dtype=float))).astype(int) for k, v in fams.items()}      # 発表の前後5分は入らない
    return d, fams


def _research_fams(d, tf) -> dict:
    """2026-12-05 Claude の文献調査で足した型 (reports/weekend_lab.md『調べた研究』)。どれも、その足が閉じた時点までの値だけを使う
    - 大台 (00・50銭) を抜ける / 大台で跳ね返る: Osler (NY連銀 SR125/SR150)。損切りの注文は大台のすぐ外に集まり抜けると加速、
      利確の注文は大台ちょうどに集まり跳ね返りやすい
    - 始まりの30分の勢い: Gao ほか (2018) の『最初の30分が最後の30分を予想する』を FX の各市場の始まりに当てる
    - 東京の値幅をロンドンで抜ける (5分足): zoo では 15分足・1時間足だけだった。文献では手数料に負けやすいとされる"""
    c, hi, lo = d.Close.values, d.High.values, d.Low.values
    pc = np.r_[np.nan, c[:-1]]
    out = {}
    for step, nm in ((1.0, "大台00"), (0.5, "大台00・50")):
        lv_up = np.floor(pc / step) * step + step          # 前の終値より上の、一番近い大台
        lv_dn = np.ceil(pc / step) * step - step           # 前の終値より下の、一番近い大台
        brk_u = c > lv_up + 0.03; brk_d = c < lv_dn - 0.03   # 3銭より外で閉じたら『抜けた』(損切りの注文が出た後)
        out[f"{nm}を抜ける"] = np.where(brk_u, 1, np.where(brk_d, -1, 0))
        rej_u = (hi >= lv_up - 0.02) & (c < lv_up - 0.05)    # 大台まで上がって、5銭以上下で閉じた
        rej_d = (lo <= lv_dn + 0.02) & (c > lv_dn + 0.05)
        out[f"{nm}で跳ね返る"] = np.where(rej_u & ~rej_d, -1, np.where(rej_d & ~rej_u, 1, 0))
        # 大台の抜け戻り (2026-12-06 研究の点検の『足りない作戦』): 前の足が大台を3銭以上抜けて閉じたのに、今の足で元の側に戻って閉じた
        # → 損切りの注文を巻き込んだ後の戻り (Osler の『抜けると加速』が続かなかった時) に逆張り
        p_up, p_dn = np.r_[0, brk_u[:-1]].astype(bool), np.r_[0, brk_d[:-1]].astype(bool)
        lv_prev_up = np.r_[np.nan, lv_up[:-1]]; lv_prev_dn = np.r_[np.nan, lv_dn[:-1]]
        back_d = p_up & (c < lv_prev_up)          # 上に抜けたのに戻った → 売り
        back_u = p_dn & (c > lv_prev_dn)
        out[f"{nm}の抜け戻り"] = np.where(back_d, -1, np.where(back_u, 1, 0))
    out.update(_triangle_fams(d))
    bar = d.index[1] - d.index[0]
    if bar <= pd.Timedelta("15min"):
        tclose = d.index + bar
        # 雇用統計 (第1金曜 8:30 NY時間) の最初の15分の向きに付く / 逆張り (15分足は zoo に別の形がある)
        xn = tclose.tz_convert("America/New_York")
        first_fri = np.asarray((xn.weekday == 4) & (xn.day <= 7))
        at845 = first_fri & np.asarray((xn.hour == 8) & (xn.minute == 45))
        at830 = first_fri & np.asarray((xn.hour == 8) & (xn.minute == 30))
        ref = pd.Series(np.where(at830, c, np.nan), index=d.index).ffill(limit=int(pd.Timedelta("16min") / bar)).values
        mv = np.sign(np.nan_to_num(c - ref))
        out["雇用統計の15分に付く"] = np.where(at845, mv, 0).astype(int)
        out["雇用統計の15分に逆張り"] = -out["雇用統計の15分に付く"]
        sig = np.zeros(len(d), int)
        for tz, h0 in (("Asia/Tokyo", 9), ("Europe/London", 8), ("America/New_York", 8)):
            x = tclose.tz_convert(tz)
            at30 = np.asarray((x.hour == h0) & (x.minute == 30) & (x.weekday < 5))
            at0 = np.asarray((x.hour == h0) & (x.minute == 0) & (x.weekday < 5))
            # 始まり (h0:00 に閉じた足の終値) からの30分の動き
            ref = pd.Series(np.where(at0, c, np.nan), index=d.index).ffill(limit=int(pd.Timedelta("31min") / bar)).values
            mv = c - ref
            sig = np.where(at30 & (np.abs(mv) > 0), np.sign(mv), sig).astype(int)
        out["始まりの30分の勢い"] = sig
        out["始まりの30分の逆張り"] = -sig
    if tf == "5min":
        jh = d.jst_h.values; day = (d.index + pd.Timedelta(hours=9)).normalize()
        m = (jh >= 9) & (jh < 15)
        tok = d[m].groupby(day[m]).agg({"High": "max", "Low": "min"})
        th, tl = tok.High.reindex(day).values, tok.Low.reindex(day).values
        lon = (jh >= 16) & (jh < 20)
        brk = np.where(lon & (c > th), 1, np.where(lon & (c < tl), -1, 0))
        first = brk != np.r_[0, brk[:-1]]                     # 抜けた最初の足だけ
        out["東京の値幅をロンドンで抜ける"] = np.where(first, brk, 0)
    return out


# ------------------------------------------------------------------ 3c. 時刻で決まる取引 (仲値・月末のロンドンフィックス)
EVENTS = J("journal", "weekend_events.csv")
EVENT_VER = 2          # 中身を変えたら上げる (同じ版は週末ごとに計算し直さない)


def _biz_days(idx_days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx_days[idx_days.weekday < 5]


def gotobi_days(days: pd.DatetimeIndex) -> set:
    """五十日 (5・10・15・20・25日と月末)。土日なら前の金曜。日本の祝日は考えていない (少し混ざる)"""
    out = set()
    for (y, mth), g in pd.Series(days, index=days).groupby([days.year, days.month]):
        last = g.index.max().normalize() + pd.offsets.MonthEnd(0)
        for dd in [5, 10, 15, 20, 25, None]:
            t = last if dd is None else pd.Timestamp(year=y, month=mth, day=dd)
            while t.weekday() >= 5:
                t -= pd.Timedelta(days=1)
            out.add(t.normalize())
    return out


def month_end_days(days: pd.DatetimeIndex) -> set:
    bd = _biz_days(days)
    return set(pd.Series(bd, index=bd).groupby([bd.year, bd.month]).max())


def _px_at(m1, local_times: pd.DatetimeIndex) -> np.ndarray:
    """その時刻に始まる1分足の始値 (無ければ5分以内の次の足)。無ければ NaN"""
    t = local_times.tz_convert("UTC")
    idx = m1.index
    k = idx.searchsorted(t)
    ok = k < len(idx)
    k2 = np.minimum(k, len(idx) - 1)
    near = ok & ((idx[k2] - t) <= pd.Timedelta("5min"))
    return np.where(near, m1.Open.values[k2], np.nan)


EVENT_SPECS = [
    # 名前, 時間帯, 入る (時,分), 出る (時,分), 向き (+1 買い / -1 売り / 'fade' その日の朝からの動きの逆), 日の種類
    ("仲値に向けて買う (9:00→9:55)", "Asia/Tokyo", (9, 0), (9, 55), 1, "五十日"),
    ("仲値に向けて買う (8:00→9:55)", "Asia/Tokyo", (8, 0), (9, 55), 1, "五十日"),
    ("仲値に向けて買う (9:00→9:55)", "Asia/Tokyo", (9, 0), (9, 55), 1, "月末"),
    ("仲値の後に売る (9:55→11:00)", "Asia/Tokyo", (9, 55), (11, 0), -1, "五十日"),
    ("仲値の後に売る (9:55→12:00)", "Asia/Tokyo", (9, 55), (12, 0), -1, "五十日"),
    ("ロンドン16時の後に戻る (16:01→17:00、8時からの動きの逆)", "Europe/London", (16, 1), (17, 0), "fade", "月末"),
    ("ロンドン16時の後に戻る (16:01→18:00、8時からの動きの逆)", "Europe/London", (16, 1), (18, 0), "fade", "月末"),
    ("ロンドン16時の前に乗る (15:00→15:59、8時からの動きの向き)", "Europe/London", (15, 0), (15, 59), "follow", "月末"),
]


def event_studies(m1: pd.DataFrame, cost_pips=0.4) -> pd.DataFrame:
    """時刻で決まる取引を1分足でそのまま計算する (損切りなし・時刻で手じまい)。成績は pips (手数料+滑り 往復 cost_pips を引く)。
    比べる相手: 同じ時刻の取引を『その日の種類ではない平日』に行った場合 (偽物の相場・適当に入る場合の代わり)"""
    rows = []
    for name, tz, (h0, m0), (h1, m1_), side, kind in EVENT_SPECS:
        days = pd.DatetimeIndex(m1.index.tz_convert(tz).normalize().unique()).tz_localize(None)
        days = _biz_days(days)
        sel = gotobi_days(days) if kind == "五十日" else month_end_days(days)
        loc = lambda h, mm: (days + pd.Timedelta(hours=h, minutes=mm)).tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
        pe, px = _px_at(m1, loc(h0, m0)), _px_at(m1, loc(h1, m1_))
        if side in ("fade", "follow"):
            p8 = _px_at(m1, loc(8, 0))
            ref = _px_at(m1, loc(16, 0)) if side == "fade" else pe
            s = np.sign(ref - p8) * (-1 if side == "fade" else 1)
        else:
            s = np.full(len(days), float(side))
        pips = s * (px - pe) * 100 - cost_pips
        t = pd.DataFrame({"day": days, "pips": pips, "ev": [x in sel for x in days]}).dropna()
        t = t[np.sign(s[t.index]) != 0] if side in ("fade", "follow") else t
        for grp, g in (("その日", t[t.ev]), ("他の平日", t[~t.ev])):
            y = g.day.dt.year
            b, c = g.pips[y <= 2015], g.pips[y >= 2016]
            tc = c.mean() / (c.std() / np.sqrt(len(c))) if len(c) > 2 and c.std() > 0 else 0
            yr = g.groupby(y).pips.mean()
            rows.append({"ver": EVENT_VER, "作戦": name, "日": kind if grp == "その日" else f"{kind}以外の平日", "回数": len(g),
                         "平均pips": round(g.pips.mean(), 2), "作る": round(b.mean(), 2), "確かめ": round(c.mean(), 2), "t値(確かめ)": round(tc, 2),
                         "2022-": round(g.pips[y >= 2022].mean(), 2), "プラスの年": f"{(yr > 0).sum()}/{len(yr)}",
                         "手数料2倍": round(g.pips.mean() - cost_pips, 2), "ばらつき": round(g.pips.std(), 1)})
    r = pd.DataFrame(rows)
    # 判定: その日だけプラス・両期間プラス・他の平日より +0.5pips 以上・手数料2倍でもプラス
    r["有望"] = False
    for name in r["作戦"].unique():
        for kind in r[r["作戦"] == name]["日"].unique():
            if kind.endswith("以外の平日"):
                continue
            a = r[(r["作戦"] == name) & (r["日"] == kind)].iloc[0]
            o = r[(r["作戦"] == name) & (r["日"] == f"{kind}以外の平日")].iloc[0]
            r.loc[a.name, "有望"] = bool(a["作る"] > 0 and a["確かめ"] > 0 and a["手数料2倍"] > 0 and a["平均pips"] - o["平均pips"] >= 0.5)
    return r


def _win_mask(d, w):
    spec = WINDOWS[w]
    if spec is None:
        return np.ones(len(d), bool)
    if spec == "ops":
        jh = d.jst_h.values
        return (jh >= 10) | (jh < 1)
    if spec == "LN":
        return _win_mask(d, "ロンドンの始まり (7-10時)") | _win_mask(d, "NYの始まり (8-11時)")
    tz, a, b = spec
    bar = d.index[1] - d.index[0]
    x = (d.index + bar).tz_convert(tz)
    h = x.hour + x.minute / 60
    return np.asarray((h > a) & (h <= b) & (x.weekday < 5))


def _apply(d, sig, w, f):
    s = np.where(_win_mask(d, w), sig, 0)
    if f == "流れ3日+半日":
        s = np.where(s == d.flow.values, s, 0)
    elif f == "流れ20日":
        up = d.up.values
        s = np.where((s == 1) & up | (s == -1) & ~up, s, 0)
    return s


def _stats(t):
    if len(t) < 30:
        return None
    y = t.entry.dt.year
    b, c = t.R[y <= 2015], t.R[y >= 2016]
    yr = t.groupby(y).R.mean()
    tc = c.mean() / (c.std() / np.sqrt(len(c))) if len(c) > 2 and c.std() > 0 else 0
    return {"n_year": round(len(t) / y.nunique(), 1), "R": round(t.R.mean(), 4), "build": round(b.mean(), 4) if len(b) else None,
            "check": round(c.mean(), 4) if len(c) else None, "t_check": round(tc, 2), "pos_years": f"{(yr > 0).sum()}/{len(yr)}",
            "r2022": round(t.R[y >= 2022].mean(), 4), "day_R": round(t.R.sum() / (y.nunique() * 250), 4),
            # 勝率 (2026-12-06 利用者『大事なのは勝率であることは念頭に置こう』): 手数料を引いて +0.05R より上で終わった割合。作る・確かめるの両方
            "win": round(float((t.R > 0.05).mean()), 3), "win_build": round(float((b > 0.05).mean()), 3) if len(b) else None,
            "win_check": round(float((c > 0.05).mean()), 3) if len(c) else None}


def evaluate(combo, cache, m1, miss, seen: dict | None = None, t_cut: float | None = None):
    from . import zoo
    tf = combo["時間足"]
    if tf not in cache:
        cache[tf] = _bars(m1, tf)
    d, fams = cache[tf]
    if combo["種類"] not in fams:
        return None
    s = _apply(d, np.asarray(fams[combo["種類"]]), combo["時間帯"], combo["絞り込み"])
    ex = EXITS[combo["決済"]]
    # 合図と決済がまったく同じなら同じ取引 (時間帯の名前だけ違う、など)。2026-12-06: 同じ取引を別々に数え、多重検定の数がふくらんでいた
    import hashlib
    sig_id = hashlib.md5(np.sign(np.nan_to_num(np.asarray(s, float))).astype(np.int8).tobytes() + f"{tf}|{combo['決済']}".encode()).hexdigest()[:12]
    if seen is not None:
        if sig_id in seen:
            return {"note": f"同じ取引 ({seen[sig_id][:60]})", "sig_id": sig_id, "dup": True}
        seen[sig_id] = _key(combo)
    t = zoo.trades(d, s, ex, stack=False, miss=miss)
    st = _stats(t)
    if st is None:
        return {"note": f"回数が少ない ({len(t)}回)", "sig_id": sig_id}
    # 比べる: 同じ時間帯・同じ絞り込みの中で、同じ回数・同じ向きの割合で適当に入る (まず10回の平均)
    rr = _random_R(d, s, combo, ex, miss, 10, 11)
    st["random_R"] = round(float(np.mean(rr)), 4) if rr else None
    st["sig_id"] = sig_id
    st["ver"] = RULE_VER
    st.update(_judge(st, lambda n: _random_R(d, s, combo, ex, miss, n, int(sig_id[:6], 16), periods=True), t_cut))
    return st


# ------------------------------------------------------------------ 3a. 偶然の当たりを見分ける (2026-12-13 利用者『偶然の対策は確かに検討が必要』)
# 1. 適当に入る比較を 200回 にする (合格の見込みがあるものだけ。10回では比べる相手のばらつきが大きい: 点検 Gemini・Groq の指摘)。
#    作戦の平均R が、適当に入った 200回 のうち何回に負けたかで p値 (適当に入っても同じくらい勝てる割合) を出し、5%以下だけ残す
# 2. 多重検定: これまでの全部の試行 (同じ取引は1つ・年30回以上) で、ベンジャミニ・ホッホベルクの FDR 10% (偶然の当たりの割合を10%に抑える)
#    を通る t値 を合格線にする。試すほど合格線が上がる。t値 3 より低くはしない
# (Deflated Sharpe も考えたが、互いに似た数千の試行を全部別々とみなすので、本物でも消えるほど厳しい。BH は似た試行どうしでも FDR を抑えるとされる)
N_RAND = 200
P_RAND = 0.05
FDR_Q = 0.10
RECHECK = J("journal", "lab_recheck.csv")      # 前の決まりで候補になったものを新しい決まりで確かめ直した記録
_TCUT: dict = {}


def _side_of_filter(d, f) -> np.ndarray | None:
    """流れの絞り込みが許す向き (+1/-1/0)。絞り込みが無ければ None"""
    if f == "流れ3日+半日":
        return d.flow.values.astype(int)
    if f == "流れ20日":
        return np.where(d.up.values, 1, -1)
    return None


def _random_R(d, s, combo, ex, miss, n, seed, periods=False) -> list:
    """適当に入る n回 の平均R。periods=True なら (全体, 作る, 確かめ) の組。
    2026-12-24 見直し3: 同じ年・同じ時刻・同じ流れの絞り込みの中から、合図と同じ数だけ適当な日に入る。向きは、流れで絞る作戦なら流れの向き、
    そうでなければ合図の向きの割合でくじ引き。それまでは時間帯の中のばらばらの時刻に、流れで絞らず入っていたので、
    『その時刻に入るだけ』『流れに沿うだけ』で出る得を作戦の力に数えていた"""
    from . import zoo
    side = _side_of_filter(d, combo["絞り込み"])
    pool = np.where(_apply(d, np.where(d["ban"].values if "ban" in d else False, 0, 1), combo["時間帯"], "なし") != 0)[0]
    if side is not None:
        pool = pool[side[pool] != 0]
    at = np.where(s != 0)[0]; nz = s[at]
    ix = d.index if "東京" in combo["時間帯"] else d.index.tz_convert("America/New_York")      # 欧米の夏時間で1時間ずれないように
    slot = d.index.year.values * 1440 + ix.hour.values * 60 + ix.minute.values
    gid = lambda i: slot[i]
    pg = gid(pool); o = np.argsort(pg, kind="stable"); pool, pg = pool[o], pg[o]
    g, start, size = np.unique(pg, return_index=True, return_counts=True)
    k = np.searchsorted(g, gid(at)); ok = (k < len(g)) & (g[np.minimum(k, len(g) - 1)] == gid(at))
    k = k[ok]
    need = np.bincount(k, minlength=len(g))
    dense = need * 4 > size                                   # 合図がその時刻のほとんどを占める所は、重ならないように選ぶ
    kd = np.repeat(np.arange(len(g)), size); dp = dense[kd]; pool_d, kd = pool[dp], kd[dp]
    rng = np.random.default_rng(seed)
    rr = []
    for _ in range(n):
        ks = k[~dense[k]]
        ri = pool[start[ks] + (rng.random(len(ks)) * size[ks]).astype(int)]
        if len(kd):
            q = np.lexsort((rng.random(len(kd)), kd)); kq = kd[q]
            rank = np.arange(len(kq)) - np.searchsorted(kq, kq)
            ri = np.r_[ri, pool_d[q[rank < need[kq]]]]
        ri = np.unique(ri)
        rs = np.zeros(len(d), int)
        rs[ri] = side[ri] if side is not None else rng.permutation(np.resize(nz, len(ri)))
        tr_ = zoo.trades(d, rs, ex, stack=False, miss=miss)
        if len(tr_):
            if periods:
                y = tr_.entry.dt.year
                rr.append((float(tr_.R.mean()), float(tr_.R[y <= 2015].mean()), float(tr_.R[y >= 2016].mean())))
            else:
                rr.append(float(tr_.R.mean()))
    return rr


def _pre_ok(st) -> bool:
    """前の決まり (2026-12-05〜12): 両期間プラス・t値3以上・適当に入る (10回) より +0.05R・年50回以上"""
    return bool(st.get("build") and st["build"] > 0 and st.get("check") and st["check"] > 0 and (st.get("t_check") or 0) >= 3
                and st.get("random_R") is not None and st["R"] - st["random_R"] >= 0.05 and (st.get("n_year") or 0) >= 50)


def _rand_stats(st, rr) -> dict:
    """適当に入る n回 (全体, 作る, 確かめ) と比べる。2026-12-13 テクニカルの見直し (reports/ta_review.md): 適当に入っても 作る→確かめで
    +0.05R 上がる (相場全体の変化)。だから『0より上』でなく『同じ期間の適当より上』で見る。t値も確かめる期間の適当の分を引いて出し直す"""
    rr = np.asarray(rr, float)
    rb, rc = np.nanmean(rr[:, 1]), np.nanmean(rr[:, 2])
    p = (1 + int((rr[:, 2] >= st["check"]).sum())) / (len(rr) + 1)       # 確かめる期間で、適当に入っても作戦と同じくらい勝つ割合
    t_ex = st["t_check"] * (st["check"] - rc) / st["check"] if st["check"] else 0.0
    return {"random_R": round(float(rr[:, 0].mean()), 4), "random_build": round(float(rb), 4), "random_check": round(float(rc), 4),
            "random_p95": round(float(np.quantile(rr[:, 2], 0.95)), 4), "p_rand": round(p, 4), "n_rand": len(rr), "t_excess": round(float(t_ex), 2)}


def _rand_ok(st, r, t_cut) -> list[str]:
    """外れる理由 (空なら合格)"""
    bad = []
    if r["p_rand"] > P_RAND:
        bad.append(f"確かめる期間で適当に入っても{r['p_rand']:.0%}の割合で同じくらい勝つ")
    if st["build"] - r["random_build"] <= 0 or st["check"] - r["random_check"] <= 0:
        bad.append("どちらかの期間で適当に入るより良くない")
    if st["R"] - r["random_R"] < 0.05:
        bad.append("適当に入る平均より+0.05Rに届かない")
    if r["t_excess"] < t_cut:
        bad.append(f"多重検定で外れる (適当の分を引いた t {r['t_excess']}" + (f" < 合格線 {t_cut:.2f})" if np.isfinite(t_cut) else "。今の試行の数で合格線を越えるものが無い)"))
    return bad


def _judge(st, more_random, t_cut=None) -> dict:
    """候補の判定。前の決まりを通ったものだけ、適当に入る 200回 (同じ期間どうし) と多重検定の合格線で確かめる"""
    t_cut = fdr_t_cut() if t_cut is None else t_cut
    out = {"t_cut": t_cut, "candidate": False}
    if not _pre_ok(st):
        return out
    rr = more_random(N_RAND)
    if not rr:
        return out
    out.update(_rand_stats(st, rr))
    out["candidate"] = not _rand_ok(st, out, t_cut)
    return out


def _uniq(allt: pd.DataFrame) -> pd.DataFrame:
    """同じ取引を1つに数える (sig_id は 2026-12-06 から。それより前の行は key と数字で)"""
    a = allt.dropna(subset=["t_check"]).drop_duplicates("key", keep="last")
    if "sig_id" in a:
        a = pd.concat([a[a.sig_id.isna()], a[a.sig_id.notna()].drop_duplicates("sig_id", keep="last")])
    a = a.drop_duplicates(["R", "build", "check", "n_year"])
    return a[a.n_year >= 30]


def load_trials() -> pd.DataFrame:
    """試行の記録。同じ組み合わせを計算し直したら、新しい方だけを使う (2026-12-24)"""
    return pd.read_csv(TRIALS).drop_duplicates("key", keep="last").reset_index(drop=True)


def _p1(t) -> float:
    from statistics import NormalDist
    return 1 - NormalDist().cdf(float(t))


def bh_keep(t: np.ndarray, q=FDR_Q) -> np.ndarray:
    """ベンジャミニ・ホッホベルク (片側)。残るものに True"""
    p = np.array([_p1(x) for x in t]); m = len(p)
    o = np.argsort(p)
    ok = p[o] <= (np.arange(1, m + 1) / max(m, 1)) * q
    k = int(np.max(np.where(ok)[0]) + 1) if ok.any() else 0
    keep = np.zeros(m, bool); keep[o[:k]] = True
    return keep


def fdr_t_cut(allt: pd.DataFrame | None = None, q=FDR_Q) -> float:
    """これまでの試行の数に応じた合格線の t値。新しい1つが FDR 10% で残るのに要る t値 (今残っているものの一番低い t値、
    残るものが無ければ m+1 通りの中で一番良い時に要る値)。3 より低くしない。試行が増えるほど上がる"""
    from statistics import NormalDist
    if allt is None:
        if "file" in _TCUT:
            return _TCUT["file"]
        allt = load_trials() if os.path.exists(TRIALS) else pd.DataFrame(columns=["key", "t_check", "R", "build", "check", "n_year"])
    a = _uniq(allt)
    m = len(a) + 1
    keep = bh_keep(a.t_check.values, q) if len(a) else np.zeros(0, bool)
    cut = float(a.t_check.values[keep].min()) if keep.any() else NormalDist().inv_cdf(1 - q / m)
    cut = round(max(3.0, cut), 2)
    _TCUT["file"] = cut
    return cut


def fdr_t_bh(allt: pd.DataFrame, q=FDR_Q) -> float:
    """今の試行の全体で FDR 10% に残る一番低い t値 (残るものが無ければ無限大)。BH は p値の小さい順に残すので、これ以上の t値は全部残る"""
    a = _uniq(allt)
    keep = bh_keep(a.t_check.values, q) if len(a) else np.zeros(0, bool)
    return float(a.t_check.values[keep].min()) if keep.any() else float("inf")


RCOLS = ("random_R", "random_build", "random_check", "random_p95", "p_rand", "n_rand", "t_excess")


def judge_all(allt: pd.DataFrame) -> pd.DataFrame:
    """前の決まりの候補と新しい決まりで確かめたものを、今の決まりで残るか1行ずつ出す (報告用)"""
    c = allt.drop_duplicates("key", keep="last").copy()          # 新しい決まりで計算し直したものがあれば、それだけを見る (2026-12-24)
    if "ver" in c:
        c = c[c.ver.fillna(1) >= RULE_VER]                          # 前の約定の決まりの成績では候補にしない
    pr = c.p_rand if "p_rand" in c else pd.Series(np.nan, index=c.index)
    c = c[c.candidate.fillna(False).astype(bool) | pr.notna()].copy()
    if c.empty:
        return c
    c = c[c.apply(_pre_ok, axis=1)].copy()
    for col in RCOLS:
        if col not in c:
            c[col] = np.nan
    if os.path.exists(RECHECK):
        rc = pd.read_csv(RECHECK).drop_duplicates("key", keep="last").set_index("key")
        miss_ = c.p_rand.isna() & c.key.isin(rc.index)
        for col in RCOLS:
            if col in rc:
                c.loc[miss_, col] = c.loc[miss_, "key"].map(rc[col])
    t_bh = fdr_t_bh(allt)
    t_cut = max(3.0, t_bh)
    c["t_cut"] = round(t_cut, 2) if np.isfinite(t_cut) else None
    c["same_as"] = c.duplicated(["R", "build", "check", "n_year"], keep="first")

    def status(r):
        if pd.isna(r.p_rand) or pd.isna(r.random_check):
            return "未確認"
        bad = _rand_ok(r, r, t_cut)
        return "残る" if not bad else "外れる: " + "・".join(bad)
    c["status"] = c.apply(status, axis=1)
    return c


def chance_lines() -> list[str]:
    """報告: 偶然の当たりの見分け (2026-12-13)"""
    try:
        allt = load_trials()
        j = judge_all(allt)
        u = _uniq(allt)
    except Exception as e:
        print("(偶然の見分け) エラー:", e)
        return []
    t_bh = fdr_t_bh(allt)
    L = ["## 偶然の当たりの見分け", "",
         f"候補は3つで確かめる: ①前の決まり (両期間プラス・t値3以上・年50回以上) ②同じ時間帯・同じ回数で適当に入る {N_RAND}回 より、作る・確かめるの両方で良く、"
         f"確かめる期間で適当でも同じくらい勝つ割合が{P_RAND:.0%}以下 ③確かめる期間の適当の分を引いた t値 が、これまでの試行 {len(u)}通り (同じ取引は1つ・年30回以上) の"
         f"多重検定 (FDR {FDR_Q:.0%}) の合格線 t {max(3.0, t_bh):.2f} 以上" if np.isfinite(t_bh) else
         f"候補は3つで確かめる。今の試行 {len(u)}通りでは多重検定 (FDR {FDR_Q:.0%}) を通るものが無い", ""]
    if len(j):
        n_ok = int(((j.status == "残る") & ~j.same_as).sum()); n_un = int((j.status == "未確認").sum())
        L += [f"①を通った {len(j)}個 (同じ取引の重なり {int(j.same_as.sum())}個) のうち、残る {n_ok}個・未確認 {n_un}個", "",
              "| 組み合わせ | 作る / 確かめ | 適当に入る 作る / 確かめ | 適当でも勝つ割合 | t値 → 適当の分を引いた t値 | 判定 |", "|---|---|---|---|---|---|"]
        for r in j.sort_values("t_check", ascending=False).itertuples():
            f = lambda x: f"{x:+.3f}" if pd.notna(x) else ""
            pr = f"{r.p_rand:.1%}" if pd.notna(r.p_rand) else ""
            L.append(f"| {r.key.replace('|', ' / ')}{' (上と同じ取引)' if r.same_as else ''} | {f(r.build)} / {f(r.check)} | {f(r.random_build)} / {f(r.random_check)} | "
                     f"{pr} | {r.t_check} → {r.t_excess if pd.notna(r.t_excess) else ''} | {r.status} |")
    return L + ["", "※ 作戦の提案 (AI) は確かめる期間の成績も見て次を選ぶので、確かめる期間は完全な初見ではない。本当の確かめは本番の見張り (記録だけ) で行う", ""]


def n_candidates(allt: pd.DataFrame) -> int:
    """今の決まりで残る候補の数 (同じ取引は1つ)"""
    try:
        j = judge_all(allt)
        return int(((j.status == "残る") & ~j.same_as).sum()) if len(j) else 0
    except Exception as e:
        print("(候補の数) エラー:", e)
        return 0


def recheck_old(allt: pd.DataFrame, cache, m1, miss, n=30) -> list[dict]:
    """前の決まりで候補になったもので、適当に入る 200回 をまだ計算していないものを確かめ直す (journal/lab_recheck.csv)"""
    done = set(pd.read_csv(RECHECK).key) if os.path.exists(RECHECK) else set()
    c = allt.drop_duplicates("key", keep="last")
    if "ver" in c:
        c = c[c.ver.fillna(1) >= RULE_VER]
    c = c[c.candidate.fillna(False).astype(bool)]
    if "p_rand" in c:
        c = c[c.p_rand.isna()]
    rows = []
    for key in [k for k in c.key if k not in done][:n]:
        combo = dict(zip(("種類", "時間足", "時間帯", "絞り込み", "決済"), key.split("|")))
        tf = combo["時間足"]
        if tf not in cache:
            cache[tf] = _bars(m1, tf)
        d, fams = cache[tf]
        s = _apply(d, np.asarray(fams[combo["種類"]]), combo["時間帯"], combo["絞り込み"])
        rr = _random_R(d, s, combo, EXITS[combo["決済"]], miss, N_RAND, 7, periods=True)
        st = c[c.key == key].iloc[-1]
        rows.append({"time_utc": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}", "key": key, "R": float(st.R), **_rand_stats(st, rr)})
        print(f"(確かめ直し) {key}: 適当 作る {rows[-1]['random_build']} / 確かめ {rows[-1]['random_check']} p {rows[-1]['p_rand']} "
              f"t {st.t_check}→{rows[-1]['t_excess']}", flush=True)
    if rows:
        from . import jlog
        jlog.append(RECHECK, rows) if os.path.exists(RECHECK) else pd.DataFrame(rows).to_csv(RECHECK, index=False)
    return rows


# ------------------------------------------------------------------ 3b. 深く確かめる (有望なものだけ)
DEEP = J("journal", "weekend_deep.csv")


def fake_m1(m1: pd.DataFrame, seed: int) -> pd.DataFrame:
    """偽物の相場: 1分足を『日』ごとに切り、同じ曜日どうしで順番を入れ替える (1日の中の動き・時間帯の癖は残り、日をまたぐ流れは壊れる)"""
    m1 = m1.copy(); m1.index = m1.index.as_unit("ns")        # 時刻の単位をそろえる (秒のままだと日の位置がずれる)
    lc = np.log(m1.Close.values)
    ret = np.diff(lc, prepend=lc[0])
    rel = {k: np.log(m1[k].values) - lc for k in ("Open", "High", "Low")}
    day = m1.index.normalize()
    days = pd.Index(day.unique())
    rng = np.random.default_rng(seed)
    perm = {}
    for w in range(7):
        ds = days[days.weekday == w]
        perm.update(dict(zip(ds, rng.permutation(ds))))
    starts = np.searchsorted(day.values, days.values)
    ends = np.r_[starts[1:], len(m1)]
    pos = {d: (a, b) for d, a, b in zip(days, starts, ends)}
    src, tt = [], []
    for d in days:
        a, b = pos[perm[d]]
        src.append(np.arange(a, b)); tt.append(d.value + (m1.index.asi8[a:b] - perm[d].value))
    src = np.concatenate(src); tt = np.concatenate(tt)
    r = ret[src].copy(); r[0] = 0
    nc = lc[0] + np.cumsum(r)
    f = pd.DataFrame({"Open": np.exp(nc + rel["Open"][src]), "High": np.exp(nc + rel["High"][src]), "Low": np.exp(nc + rel["Low"][src]),
                      "Close": np.exp(nc)}, index=pd.to_datetime(tt, unit="ns", utc=True))
    return f[~f.index.duplicated()].sort_index()


def t_needed(n_tests: int, alpha=0.05) -> float:
    """多重検定の目安 (ボンフェローニ・片側): n_tests 通り試した中で、偶然だけでこれを越えるのは alpha 程度。
    試した組み合わせは互いに似ているので、これは厳しめの目安 (2026-12-05 研究の点検 Gemini・Groq の指摘)"""
    from statistics import NormalDist
    return round(NormalDist().inv_cdf(1 - alpha / max(n_tests, 1)), 2)


def deep_check(key: str, cache, fake_cache, m1, miss, n_tests: int = 1, t_cut: float | None = None) -> dict:
    """手数料2倍 (一律0.8pips)・入るのが1本遅れる・偽物の相場 (2つ) で同じ作戦を計算する"""
    from . import zoo
    fam, tf, win, flt, exn = key.split("|")
    if tf not in cache:
        cache[tf] = _bars(m1, tf)
    d, fams = cache[tf]
    s = _apply(d, np.asarray(fams[fam]), win, flt); ex = EXITS[exn]
    out = {"key": key, "ver": RULE_VER}
    t2 = zoo.trades(d, s, ex, stack=False, miss=miss, flat_cost=0.8)
    st2 = _stats(t2) or {}
    out.update(cost2_R=st2.get("R"), cost2_build=st2.get("build"), cost2_check=st2.get("check"))
    sd = np.r_[0, s[:-1]]
    td = zoo.trades(d, sd, ex, stack=False, miss=miss)
    out["delay_R"] = round(td.R.mean(), 4) if len(td) else None
    fr = []
    for k in (0, 1):
        if (k, tf) not in fake_cache:
            if ("m1", k) not in fake_cache:
                fake_cache[("m1", k)] = fake_m1(m1, 500 + k)
            fake_cache[(k, tf)] = _bars(fake_cache[("m1", k)], tf)
        fd, ff = fake_cache[(k, tf)]
        tf_ = zoo.trades(fd, _apply(fd, np.asarray(ff[fam]), win, flt), ex, stack=False)
        fr.append(round(tf_.R.mean(), 4) if len(tf_) else None)
    out["fake_R"] = json.dumps(fr)
    base = _stats(zoo.trades(d, s, ex, stack=False, miss=miss)) or {}
    out["R"] = base.get("R")
    out["t_check"] = base.get("t_check")
    out["t_needed"] = t_needed(n_tests)
    out["multi_ok"] = bool((base.get("t_check") or 0) >= out["t_needed"])
    out["t_cut"] = fdr_t_cut() if t_cut is None else t_cut          # 2026-12-13: 強い候補も多重検定 (FDR 10%) の合格線を越えたものだけ
    out["fdr_ok"] = bool((base.get("t_check") or 0) >= out["t_cut"])
    out["cost2_2022"] = st2.get("r2022")
    fmax = max([x for x in fr if x is not None], default=-9)
    # 2026-12-05 研究の点検の指摘で、2022年以降 (金利の高い時代) も手数料2倍でプラスを足した
    out["strong"] = bool(out["cost2_R"] and out["cost2_R"] > 0 and (out["cost2_build"] or 0) > 0 and (out["cost2_check"] or 0) > 0
                         and (out["cost2_2022"] or 0) > 0
                         and out["delay_R"] and out["delay_R"] > 0 and out["R"] is not None and out["R"] - fmax >= 0.03 and out["fdr_ok"])
    return out


def deep_targets(allt: pd.DataFrame, n=5) -> list[str]:
    """これまでの試行から、深く確かめる価値があるもの (まだ確かめていないもの)"""
    done = pd.read_csv(DEEP) if os.path.exists(DEEP) else pd.DataFrame(columns=["key", "ver"])
    done = set(done[done.ver >= RULE_VER].key) if "ver" in done else set()          # 前の約定の決まりで確かめたものは、もう一度確かめる
    a = allt.dropna(subset=["R", "build", "check"])
    a = a[(a.n_year >= 50) & (a.build > 0) & (a.check > 0) & (a.t_check >= 2) & ((a.R - a.random_R.fillna(0)) >= 0.03) & ~a.key.isin(done)]
    out = a.sort_values("t_check", ascending=False).drop_duplicates("key").key.head(n).tolist()
    if "win_check" in allt:      # 勝率の高いものも1つは深く確かめる (2026-12-06 利用者の方針)
        w = a[(a.win_build >= 0.55) & (a.win_check >= 0.55) & ~a.key.isin(out)].sort_values("t_check", ascending=False)
        if len(w):
            out = out[:max(n - 1, 0)] + [w.key.iloc[0]]
    return out


# ------------------------------------------------------------------ 2. 作戦の提案
PROPOSE = ("FX (ドル円) の作戦を探す研究者。決まったメニューの組み合わせから、まだ試していない有望なものを {k}個提案する。\n"
           "目的: 組織A (15分足の転換ライン) とは別に、短い足 (5分足など) で何度も取引して利益を上げる作戦も探す (利用者の目的)。\n"
           "メニュー: 種類 {fams} / 時間足 {tfs} / 時間帯 {wins} / 絞り込み {flts} / 決済 {exits}\n\n"
           "これまでにわかったこと:\n{known}\n\n最近読んだ論文の要点:\n{papers}\n\nすでに試した組み合わせ (成績の良い順・悪い順の一部):\n{tried}\n\n"
           '同じ組み合わせは出さない。JSON だけを返す: {{"提案": [{{"種類": "", "時間足": "", "時間帯": "", "絞り込み": "", "決済": "", "理由": "30字以内"}}]}}')
KNOWN = ("- 組織A: 15分足の転換ライン (流れ3日+半日) は23年 +0.18R。損切りを狭くしても上がらない\n"
         "- 5分足の転換ラインはロンドン・NYの始まりに絞ると +0.135R (作る +0.088 / 確かめ +0.191)。時間を絞らないと作る期間でマイナス\n"
         "- 1分足は手数料に負ける (損切り約2pips)。日本時間の早朝 (2〜7時) はどの作戦も悪い\n"
         "- 決済は『利確を置かず追いかける』方が良いことが多い。ただし利用者は勝率も大事にする: 勝率55%以上で両期間プラスの場面も探す (利確の近い決済 損1・利1 / 損1.5・利1 / 損2・利1)\n"
         "- (2026-12-05 文献の調査) 大台 (00・50) の抜け・跳ね返り、各市場の始まりの30分の勢い・逆張り、5分足の東京の値幅をロンドンで抜ける、を種類に足した。"
         "仲値 (9:55)・月末のロンドン16時は時刻で決まる取引として別に計算している (journal/weekend_events.csv)\n"
         "- 5分足の『始まりの30分の勢い』(いつでも・損1.5・追3) は +0.031R (作る +0.008 / 確かめ +0.055)・適当に入ると -0.075R。絞り込み・決済を変えて試す価値がある")


def _menu_text(fams):
    return {"fams": "・".join(fams), "tfs": "・".join(TFS), "wins": "・".join(WINDOWS), "flts": "・".join(FLT), "exits": "・".join(EXITS)}


def _key(c):
    return "|".join(str(c.get(k, "")) for k in ("種類", "時間足", "時間帯", "絞り込み", "決済"))


def propose(k, fams, papers, tried, dry=False) -> list[dict]:
    rel = papers[pd.to_numeric(papers["relevance"], errors="coerce") >= 2] if len(papers) and "relevance" in papers else papers.iloc[0:0]
    pt = "\n".join(f"- {r.title[:80]}: {r.point[:160]} (使い道: {r.use[:100]})" for r in rel.tail(12).itertuples()) if len(rel) else "まだ無い"
    if len(tried):
        ok = tried.dropna(subset=["R"]).sort_values("R", ascending=False)
        tt = "\n".join(f"- {r.key} → {r.R:+.3f}R (作る {r.build} / 確かめ {r.check})" for r in pd.concat([ok.head(12), ok.tail(6)]).itertuples())
    else:
        tt = "まだ無い"
    known = KNOWN
    try:     # 前回のまとめの『次の週末に試すこと』を引き継ぐ (学びを積み上げる)
        nt = pd.read_csv(NOTES)
        nxt = json.loads(nt.learn.iloc[-1] or "{}").get("次の週末に試すこと", [])
        if nxt:
            known += "\n前回の研究所が次に試すと決めたこと:\n" + "\n".join(f"- {x}" for x in nxt if isinstance(x, str))
    except Exception:
        pass
    try:     # 採用・不採用の記憶 (journal/lab_memory.csv。2026-12-13 利用者『有益でないのも記憶として残しておこう』)
        from .lab_topics2 import memory_text
        known += "\nこれまでの記憶 (不採用のものは同じ形で出さない):\n" + memory_text(30)
    except Exception:
        pass
    rv = last_review_ideas()
    if rv:
        known += "\n前回の『研究の点検』(上位モデル) の指摘:\n" + rv
    prompt = PROPOSE.format(k=k, known=known, papers=pt, tried=tt, **_menu_text(fams))
    if dry:
        print(prompt[:1500]); return []
    from .org import gem, groq
    r = gem.call("作戦の提案", prompt, quiet=True) or groq.call("作戦の提案", prompt)
    if not isinstance(r, dict) or not isinstance(r.get("提案"), list):
        if r is not None:
            from .org.ai_review import log as _rv
            _rv("作戦の提案", "gemini/groq", r, kind="形が違う出力")
        return []
    out = []
    for c in r["提案"]:
        if isinstance(c, dict) and c.get("種類") in fams and c.get("時間足") in TFS and c.get("時間帯") in WINDOWS and c.get("絞り込み") in FLT and c.get("決済") in EXITS:
            out.append({**c, "by": "AI"})
    return out


def systematic(k, fams, tried_keys, rng) -> list[dict]:
    """まだ試していない組み合わせを機械的に選ぶ (短い足・市場の始まりを少し多めに)"""
    out, guard = [], 0
    while len(out) < k and guard < 5000:
        guard += 1
        tf = rng.choice(list(TFS), p=[0.5, 0.3, 0.2])
        c = {"種類": rng.choice(fams), "時間足": tf, "時間帯": rng.choice(list(WINDOWS)), "絞り込み": rng.choice(FLT), "決済": rng.choice(list(EXITS)), "by": "機械", "理由": ""}
        if _key(c) not in tried_keys and _key(c) not in {_key(x) for x in out}:
            out.append(c)
    return out


# ------------------------------------------------------------------ 3d. 研究の点検 (上位のモデルが試し方そのものを見直す)
REVIEW = J("journal", "lab_review.csv")
REVIEW_P = ("あなたはクオンツ運用の研究責任者 (審査役)。下はドル円の作戦を週末に自動で探している研究所の『試し方』と『結果』。"
            "有益な作戦が本当に試せているか、試し方に漏れ・偏り・不公平がないかを厳しく点検する。日本語で答える。\n"
            "前提: 手動の個人トレーダー向け (SBI)。手数料+滑り 往復0.2〜0.4pips。23年分の1分足。作る期間〜2015・確かめる期間2016〜。"
            "これまでに {n}個の組み合わせを試した (偶然でも数個は良く見える)。\n\n"
            "試しているメニュー:\n種類 {fams}\n時間足 {tfs}\n時間帯 {wins}\n絞り込み {flts}\n決済 {exits}\n\n"
            "確かめ方: {method}\n\n要素ごとの集計 (年30回以上。平均R / 両期間プラスの割合 / 数):\n{agg}\n\n"
            "深く確かめた結果:\n{deep}\n\n時刻で決まる取引 (仲値・ロンドンフィックス。pips):\n{events}\n\n"
            "テクニカル指標の使い方 (今ある作戦の合図を指標の状態で分けた結果。差は作戦全体との差):\n{ta}\n\n"
            "論文・記事から集めた、メニューに無い考え (未実装):\n{ideas}\n\n"
            "Claude が文献で調べたこと:\n{lit}\n\n"
            "答えること: (1) まだ試していないが、文献や市場の仕組みから試す価値が高い作戦 (このメニューにない型も可。どう計算するか具体的に)、"
            "(2) 試し方の弱点 (先読み・過剰な調整・比べる相手の不公平・手数料の甘さ など。具体的に)、(3) 結果の読み方で気をつけること、"
            "(4) 次の週末に優先すること。数字で裏付けのない褒め言葉は不要。\n"
            "5つの項目すべてを必ず埋める (1項目は100字以内で簡潔に)。\n"
            'JSON だけを返す: {{"総評": "60字以内", "試し方の弱点": ["", ...最大5], "読み方の注意": ["", ...最大3], '
            '"次に優先すること": ["", ...最大4], "足りない作戦": [{{"名前": "", "計算の仕方": "", "根拠": ""}}, ...最大4]}}')
METHOD = ("合図の次の足の始値で入る。損切り・追いかけは ATR の倍数。年末に手じまい。日本時間5〜7時は入らない。手数料は往復0.2pips×時間帯の倍率 (早朝は3.7〜5.9倍・東京の朝は1.25倍) +滑り0.1pips。"
          "比べる相手: 同じ時間帯・同じ流れの中で、同じ回数・同じ向きの割合で適当に入る (10回の平均)。"
          "候補: 両期間プラス・確かめる期間の t値3以上・適当より+0.05R・年50回以上。深く確かめる: 手数料2倍 (一律0.8pips) で作る・確かめる・2022年以降すべてプラス・1本遅れて入ってもプラス・"
          "偽物の相場 (日ごとに同じ曜日どうしで入れ替え。1日の中の時間帯の癖は残し、日をまたぐ流れは壊す。時間帯の癖だけで出る成績を見分けるため) 2つより +0.03R 以上。"
          "多重検定: ボンフェローニの目安の t値と、全部の試行での FDR (ベンジャミニ・ホッホベルク 10%) を表に出している")
LIT = ("- 仲値 (9:55): 五十日・月末に向けてドル円が上がりやすい (Ito & Yamada 2017)。仲値の後の戻りは報告されるが一定しない。2022年以降は弱いという検証もある\n"
       "- ロンドン16時 (WM/R) フィックス: 月末はフィックスの前の動きがフィックスの後に戻る (Evans、Melvin & Prins)。実際の手数料込みの検証では否定的なものもある\n"
       "- 始まりの値幅を抜ける (ORB): FX では厳密な証拠が乏しく、手数料で消えやすい\n"
       "- 1日の中の勢い (最初の30分→最後の30分): 株では強い (Gao ほか 2018)。FX ではほぼ見られない\n"
       "- 大台 (00・50): 利確の注文は大台ちょうどに集まり跳ね返り、損切りの注文は大台のすぐ外に集まり抜けると加速 (Osler 2000・2003)\n"
       "- 指標発表の後: FX はすぐに織り込み、続く流れは小さい。FOMC の後 12〜24時間で一部戻る")


def _top_model_gemini() -> str | None:
    """Gemini の上位 (pro) モデルの名前。無料枠で使えなければ呼び出し側で flash に落ちる"""
    try:
        from .org import llm
        ms = llm._get(f"{llm.API}/models?pageSize=200").get("models", [])
        from .org import gem
        bad = ("image", "tts", "live", "audio", "embedding", "computer")
        pro = [m["name"] for m in ms if "pro" in m["name"] and "generateContent" in m.get("supportedGenerationMethods", [])
               and not any(b in m["name"] for b in bad)]
        # 新しい版を先に (正式版を同じ版の preview より先に)。その日に使えなかったモデル (404 など) は外す
        pro.sort(key=lambda m: ([-int(x) if x.isdigit() else 0 for x in m.replace("-", ".").split(".")[:3]], "preview" in m or "exp" in m))
        pro = gem.usable(pro)
        return pro[0] if pro else None
    except Exception:
        return None


def review(allt: pd.DataFrame, fams, events: pd.DataFrame | None, now, dry=False, tau=None) -> list[dict]:
    """Gemini の上位モデルと Groq の一番大きいモデルの2つに、それぞれ点検させる (見方が偏らないように)"""
    ag = aggregate(allt)
    agt = "\n".join(f"- {r.要素} {r.値}: {r.平均R:+.3f}R / {r.両期間プラス:.0%} / {r.数}" for r in ag.itertuples()) if len(ag) else "まだ少ない"
    dp = pd.read_csv(DEEP).tail(10) if os.path.exists(DEEP) else pd.DataFrame()
    dpt = "\n".join(f"- {r.key}: 平均 {r.R} 手数料2倍 {r.cost2_R} 1本遅れ {r.delay_R} 偽物 {r.fake_R} 強い {r.strong}" for r in dp.itertuples()) if len(dp) else "まだ無い"
    evt = "\n".join(f"- {r['作戦']} [{r['日']}]: {r['回数']}回 {r['平均pips']:+.2f} (作る {r['作る']} / 確かめ {r['確かめ']} / 2022- {r['2022-']}) t {r['t値(確かめ)']}"
                     for _, r in events[~events["日"].str.endswith("以外の平日")].iterrows()) if events is not None and len(events) else "まだ無い"
    from . import ta_usage
    tat = ta_usage.prompt_text(tau, 15)          # Groq の1分あたりの上限に収まるように短く
    try:
        idd = pd.read_csv(IDEAS); ideas = "\n".join(f"- {r.name}: {str(r.how)[:150]}" for r in idd[idd.status == "未実装"].tail(15).itertuples()) or "まだ無い"
    except Exception:
        ideas = "まだ無い"
    prompt = REVIEW_P.format(n=len(allt), method=METHOD, agg=agt[:4000], deep=dpt[:2500], events=evt[:2500], lit=LIT, ta=tat[:3000], ideas=ideas[:2000], **_menu_text(fams))
    if dry:
        print(prompt[:2500]); return []
    from .org import gem, groq
    out = []
    pro = _top_model_gemini()
    old = os.environ.get("GEMINI_MODEL")
    try:
        if pro:
            os.environ["GEMINI_MODEL"] = pro          # llm._models() はこれを先頭に置く (使えなければ flash に落ちる)
        r = gem.call("研究の点検", prompt, quiet=True, temperature=0.3)
    finally:
        if old is None:
            os.environ.pop("GEMINI_MODEL", None)
        else:
            os.environ["GEMINI_MODEL"] = old
    if isinstance(r, dict):
        out.append({"who": f"Gemini ({(pro or 'flash').split('/')[-1]} を優先)", **r})
    r2 = groq.call("研究の点検", prompt)
    if isinstance(r2, dict):
        out.append({"who": "Groq (一番大きいモデル)", **r2})
    try:
        from . import jlog
        q = [{"time_utc": f"{now:%Y-%m-%d %H:%M}", "name": str(x.get("名前", ""))[:80], "how": str(x.get("計算の仕方", ""))[:400], "from": str(x.get("根拠", ""))[:200],
              "url": "", "by": f"研究の点検 {o['who']}", "status": "未実装"} for o in out for x in (o.get("足りない作戦") or []) if isinstance(x, dict) and x.get("名前")]
        if q:
            jlog.append(IDEAS, q)
    except Exception as e:
        print("(考えの記録) エラー:", e)
    if out:
        rows = [{"time_utc": f"{now:%Y-%m-%d %H:%M}", "who": o["who"], "review": json.dumps({k: v for k, v in o.items() if k != "who"}, ensure_ascii=False)} for o in out]
        pd.DataFrame(rows).to_csv(REVIEW, mode="a", header=not os.path.exists(REVIEW), index=False)
    return out


def last_review_ideas(n=6) -> str:
    """前回の点検が挙げた『足りない作戦』『次に優先すること』を、次の提案に渡す"""
    try:
        rv = pd.read_csv(REVIEW)
        last = rv[rv.time_utc == rv.time_utc.iloc[-1]]
        lines = []
        for r in last.itertuples():
            j = json.loads(r.review)
            lines += [f"- ({r.who}) {x}" for x in (j.get("次に優先すること") or [])[:3] if isinstance(x, str)]
            lines += [f"- ({r.who}) 足りない作戦: {x.get('名前')}" for x in (j.get("足りない作戦") or [])[:3] if isinstance(x, dict)]
        return "\n".join(lines[:n])
    except Exception:
        return ""


# ------------------------------------------------------------------ 4. 学びをまとめる
LEARN = ("FX の研究所の記録係。週末の研究の結果を、利用者 (FX の手動トレーダー) とシステムの AI 達が読む学びとして日本語でまとめる。\n"
         "決まり: 年30回未満の結果・作る期間と確かめる期間で符号が逆の結果は『偶然かもしれない』として扱い、『効いた』に入れない。"
         "書くことは下の数字で裏付けられることだけ (数字を添える)。試した組み合わせはこれまでに {n}個あり、偶然でも数個は良く見える。\n\n"
         "要素ごとの集計 (これまでの全部の試行・年30回以上のもの。平均R / 両期間プラスの割合 / 数):\n{agg}\n\n"
         "今回の結果 (年30回以上・良い順):\n{best}\n\n悪かったもの:\n{worst}\n\n論文の要点 (関係の深いもの):\n{papers}\n\n"
         'JSON だけを返す: {{"効いたこと": ["", ...最大4], "効かなかったこと": ["", ...最大4], "テクニカル分析の使い方の学び": ["", ...最大4], '
         '"次の週末に試すこと": ["", ...最大4], "一言": "40字以内"}}')


def aggregate(allt: pd.DataFrame) -> pd.DataFrame:
    """要素 (種類・時間足・時間帯・絞り込み・決済) ごとの集計。年30回以上の試行だけ"""
    a = allt.dropna(subset=["R"]).copy()
    a = a[a.n_year >= 30]
    if a.empty:
        return pd.DataFrame()
    parts = a.key.str.split("|", expand=True)
    parts.columns = ["種類", "時間足", "時間帯", "絞り込み", "決済"][:parts.shape[1]]
    a = pd.concat([a, parts], axis=1)
    a["both"] = (a.build > 0) & (a.check > 0)
    rows = []
    for dim in ("時間足", "時間帯", "絞り込み", "決済", "種類"):
        g = a.groupby(dim).agg(R=("R", "mean"), both=("both", "mean"), n=("R", "size"))
        for k, r in g.iterrows():
            rows.append({"要素": dim, "値": k, "平均R": round(r.R, 3), "両期間プラス": round(r.both, 2), "数": int(r.n)})
    return pd.DataFrame(rows)


def summarize(res: pd.DataFrame, papers: pd.DataFrame, allt: pd.DataFrame, dry=False) -> dict:
    ok = res.dropna(subset=["R"])
    ok = ok[ok.n_year >= 30].sort_values("R", ascending=False)
    f = lambda x: "\n".join(f"- {r.key}: {r.R:+.3f}R 作る {r.build} 確かめ {r.check} t {r.t_check} 適当 {r.random_R} 年{r.n_year}回 {'★候補' if r.candidate else ''}" for r in x.itertuples()) or "なし"
    ag = aggregate(allt)
    agt = "\n".join(f"- {r.要素} {r.値}: {r.平均R:+.3f}R / {r.両期間プラス:.0%} / {r.数}" for r in ag.itertuples()) if len(ag) else "まだ少ない"
    rel = papers[pd.to_numeric(papers.get("relevance", pd.Series(dtype=float)), errors="coerce") >= 2] if len(papers) else papers
    pt = "\n".join(f"- {r.title[:70]}: {r.point[:140]}" for r in rel.itertuples()) if len(rel) else "今回は無し"
    try:
        from . import ta_usage
        tp = os.path.join(ROOT, "journal", "ta_usage.csv")
        pt += "\n\nテクニカル指標の使い方の結果 (作戦全体との差):\n" + ta_usage.prompt_text(pd.read_csv(tp) if os.path.exists(tp) else None, 15)
    except Exception:
        pass
    prompt = LEARN.format(n=len(allt), agg=agt[:3500], best=f(ok.head(10)), worst=f(ok.tail(5)), papers=pt)
    if dry:
        print(prompt[:1500]); return {}
    from .org import gem, groq
    r = gem.call("週末のまとめ", prompt, quiet=True) or groq.call("週末のまとめ", prompt)
    return r if isinstance(r, dict) else {}


def winrate_lines(allt: pd.DataFrame, n=20) -> list[str]:
    """勝率が高く (作る・確かめるの両方で 55% 以上)、手数料込みで両期間プラス・年30回以上のもの"""
    if "win_check" not in allt:
        return []
    a = allt.dropna(subset=["win_build", "win_check", "R"]).drop_duplicates("key", keep="last")
    if "sig_id" in a:
        a = pd.concat([a[a.sig_id.isna()], a[a.sig_id.notna()].drop_duplicates("sig_id", keep="last")])
    a = a[(a.n_year >= 30) & (a.win_build >= 0.55) & (a.win_check >= 0.55) & (a.build > 0) & (a.check > 0)]
    L = ["", f"## 勝率の高い場面 (作る・確かめるの両方で勝率55%以上・手数料込みで両期間プラス・年30回以上): {len(a)}通り", "",
         "勝率は利確を近く・損切りを遠くすると上がるが、まれな大負けで消えやすい。両期間プラスのものだけ載せる (利用者の方針: 勝率は大事、ただし大事なのは利益)", ""]
    if len(a):
        L += ["| 組み合わせ | 勝率 (作る/確かめ) | 平均R | 作る | 確かめ | t値 | 年回数 | 1日のR |", "|---|---|---|---|---|---|---|---|"]
        L += [f"| {r.key.replace('|', ' / ')} | {r.win_build:.0%}/{r.win_check:.0%} | {r.R:+.3f} | {r.build} | {r.check} | {r.t_check} | {r.n_year} | {r.day_R} |"
              for r in a.sort_values("win_check", ascending=False).head(n).itertuples()]
    return L


def fdr_lines(allt: pd.DataFrame, q=0.10) -> list[str]:
    """ベンジャミニ・ホッホベルク: 片側の p 値 (確かめる期間の t値から) を小さい順に並べ、p(k) <= k/m×q を満たす最大の k まで残す。
    試した組み合わせは互いに似ている (正の相関) が、その場合も BH は FDR を抑えるとされる (2026-12-05 研究の点検の指摘)"""
    from statistics import NormalDist
    a = allt.dropna(subset=["t_check"]).drop_duplicates("key", keep="last")
    if "sig_id" in a:          # 同じ取引は1つに数える (sig_id は 2026-12-06 から。それより前の行は key で)
        a = pd.concat([a[a.sig_id.isna()], a[a.sig_id.notna()].drop_duplicates("sig_id", keep="last")])
    a = a.drop_duplicates(["R", "build", "check", "n_year"])          # 数字がまったく同じ行も同じ取引とみなす (sig_id の無い古い行のため)
    a = a[a.n_year >= 30]
    if a.empty:
        return []
    p = a.t_check.map(lambda t: 1 - NormalDist().cdf(float(t))).values
    o = np.argsort(p); m = len(p)
    ok = p[o] <= (np.arange(1, m + 1) / m) * q
    k = int(np.max(np.where(ok)[0]) + 1) if ok.any() else 0
    keep = a.iloc[o[:k]]
    L = ["", f"## 多重検定 (FDR 10%): これまでの {m}通り (年30回以上) のうち、偶然の当たりの割合を10%に抑えても残るもの {k}通り", ""]
    if k:
        L += ["| 組み合わせ | t値 | 平均R | 作る | 確かめ | 年回数 |", "|---|---|---|---|---|---|"]
        L += [f"| {r.key.replace('|', ' / ')} | {r.t_check} | {r.R:+.3f} | {r.build} | {r.check} | {r.n_year} |" for r in keep.head(25).itertuples()]
    return L


def write_report(now, res, papers, learn, n_total, n_cand_total, events=None, tau=None):
    L = [f"# 週末の研究所 ({(now + pd.Timedelta(hours=9)):%Y-%m-%d %H:%M} 日本時間)", "",
         "土日の余った力で、システムの AI 達が論文を読み・作戦を探し・23年で確かめた結果 (fxpred/weekend_lab.py)。通知・売買の決まりは変えていない。",
         f"今回試した組み合わせ {len(res)}個・これまでの合計 {n_total}個 (偶然の見分けを通った候補 {n_cand_total}個)。たくさん試すほど偶然の候補が混ざるので、候補は本番の見張りで確かめてから採用する", ""]
    L += chance_lines()
    if learn:
        for k in ("効いたこと", "効かなかったこと", "テクニカル分析の使い方の学び", "次の週末に試すこと"):
            v = learn.get(k) or []
            if v:
                L += [f"## {k}", ""] + [f"- {x}" for x in v if isinstance(x, str)] + [""]
    ok = res.dropna(subset=["R"]).assign(_big=lambda x: x.n_year >= 30).sort_values(["_big", "R"], ascending=[False, False])
    L += ["## 今回の結果 (年30回以上を先に。少ない回数の結果は偶然のことが多い) (1回の平均R・手数料+滑り込み)", "", "| 組み合わせ | 提案 | 年回数 | 平均R | 作る | 確かめ | t値 | 適当に入る | 1日のR | 候補 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in ok.itertuples():
        L.append(f"| {r.key.replace('|', ' / ')} | {r.by} | {r.n_year} | {r.R:+.3f} | {r.build} | {r.check} | {r.t_check} | {r.random_R} | {r.day_R} | {'★' if r.candidate else ''} |")
    if os.path.exists(DEEP):
        dp = pd.read_csv(DEEP).tail(15)
        L += ["", "## 深く確かめた作戦 (手数料2倍 一律0.8pips・入るのが1本遅れる・偽物の相場2つ)", "",
              "◎ = 強い候補 (手数料2倍で 作る・確かめ・2022年以降 すべてプラス・1本遅れでもプラス・偽物より +0.03R)。"
              "多重検定 = 確かめる期間の t値が、これまで試した数に対するボンフェローニの目安を越えたか (厳しめ)", "",
              "| 作戦 | 平均R | 手数料2倍 (作る/確かめ/2022-) | 1本遅れ | 偽物 | t値 / 目安 | 強い候補 | 多重検定 |", "|---|---|---|---|---|---|---|---|"]
        g = lambda r, k: getattr(r, k, "") if pd.notna(getattr(r, k, None)) else ""
        L += [f"| {str(r.key).replace('|', ' / ')} | {r.R} | {r.cost2_R} ({r.cost2_build}/{r.cost2_check}/{g(r, 'cost2_2022')}) | {r.delay_R} | {r.fake_R} | "
              f"{g(r, 't_check')} / {g(r, 't_needed')} | {('◎' if g(r, 'ver') == RULE_VER else '前の計算では◎') if str(r.strong) == 'True' else ''} | {'越える' if str(g(r, 'multi_ok')) == 'True' else ''} |"
              for r in dp.itertuples()]
    if events is not None and len(events):
        L += ["", "## 時刻で決まる取引 (仲値・月末のロンドン16時。1分足・損切りなし・時刻で手じまい・手数料+滑り 往復0.4pips を引いた pips)", "",
              "比べる相手は同じ時刻の取引を『その日ではない平日』に行った場合。有望 = 両期間プラス・手数料2倍でもプラス・他の平日より +0.5pips 以上。"
              "日本の祝日は考えていない。ばらつき (1回の標準偏差) が大きいので、1回あたりの損切りの幅と比べて小さな得であることに注意", "",
              "| 作戦 | 日 | 回数 | 平均pips | 作る | 確かめ | t値 | 2022- | プラスの年 | 手数料2倍 | ばらつき | 有望 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {r['作戦']} | {r['日']} | {r['回数']} | {r['平均pips']:+.2f} | {r['作る']} | {r['確かめ']} | {r['t値(確かめ)']} | {r['2022-']} | {r['プラスの年']} | "
              f"{r['手数料2倍']} | {r.get('ばらつき', '')} | {'◎' if str(r['有望']) == 'True' else ''} |" for _, r in events.iterrows()]
    try:
        from . import ta_usage
        L += ta_usage.report_lines(tau)
        if os.path.exists(J("journal", "ta_exit.csv")):
            L += ta_usage.exit_report_lines(pd.read_csv(J("journal", "ta_exit.csv")))
    except Exception as e:
        print("(テクニカル分析の使い方の表) エラー:", e)
    if os.path.exists(IDEAS):
        idd = pd.read_csv(IDEAS)
        op = idd[idd.status == "未実装"].tail(15)
        if len(op):
            L += ["", f"## メニューに無い考え (論文・記事・点検から。未実装 {int((idd.status == '未実装').sum())}件。Claude が計算できる形にして試す)", ""]
            L += [f"- {r.name}: {str(r.how).replace('|', '／')} ([出典]({r.url}))" if isinstance(r.url, str) and r.url else f"- {r.name}: {str(r.how).replace('|', '／')} ({r.by})"
                  for r in op.itertuples()]
    if os.path.exists(REVIEW):
        rv = pd.read_csv(REVIEW)
        last = rv[rv.time_utc == rv.time_utc.iloc[-1]]
        L += ["", f"## 研究の点検 (上位モデルによる見直し・{last.time_utc.iloc[0]} UTC)", "",
              "Gemini の上位モデル (使えなければ flash) と Groq の一番大きいモデルが、試し方の漏れ・偏りを点検した。指摘は次の提案に渡す。"
              "AI の意見なので、数字で確かめるまでは採用しない", ""]
        for r in last.itertuples():
            try:
                j = json.loads(r.review)
            except Exception:
                continue
            L += [f"### {r.who}", "", f"総評: {j.get('総評', '')}", ""]
            for k in ("足りない作戦", "試し方の弱点", "読み方の注意", "次に優先すること"):
                v = j.get(k) or []
                if v:
                    L.append(f"**{k}**")
                    for x in v:
                        if isinstance(x, dict):
                            L.append(f"- {x.get('名前', '')}: {x.get('計算の仕方', '')} (根拠: {x.get('根拠', '')})".replace("|", "／"))
                        else:
                            L.append(f"- {x}".replace("|", "／"))
                    L.append("")
    try:     # 勝率の高い場面 (利用者の方針: 勝率は大事。ただし利益が大事 → 手数料込みで両期間プラスのものだけ)
        L += winrate_lines(load_trials())
    except Exception as e:
        print("(勝率) エラー:", e)
    try:     # 多重検定 (FDR): これまでの全部の試行 (年30回以上) の確かめる期間の t値から、偶然の当たりの割合を10%に抑えて残るもの
        L += fdr_lines(load_trials())
    except Exception as e:
        print("(FDR) エラー:", e)
    try:     # 要素ごとの集計 (これまでの全部の試行・年30回以上)。AI のまとめではなく数字そのもの
        ag = aggregate(load_trials())
        if len(ag):
            L += ["", "## 要素ごとの集計 (これまでの全部の試行・年30回以上)", "", "| 要素 | 値 | 平均R | 両期間プラスの割合 | 数 |", "|---|---|---|---|---|"]
            L += [f"| {r.要素} | {r.値} | {r.平均R:+.3f} | {r.両期間プラス:.0%} | {r.数} |" for r in ag.itertuples()]
    except Exception as e:
        print("(集計) エラー:", e)
    if len(papers):
        rel = papers[pd.to_numeric(papers["relevance"], errors="coerce") >= 1] if "relevance" in papers else papers
        L += ["", f"## 読んだ論文・記事 (関係のあるもの {len(rel)}本 / 読んだ {len(papers)}本)", ""] + [f"- [{r.title}]({r.url if isinstance(getattr(r, 'url', None), str) and r.url else f'https://arxiv.org/abs/{r.id}'}) ({getattr(r, 'source', 'arXiv') if isinstance(getattr(r, 'source', None), str) else 'arXiv'}・{r.published}): {r.point} 使い道: {r.use}" for r in rel.itertuples()]
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    open(REPORT, "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--papers", type=int, default=12)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--deep", type=int, default=5, help="深く確かめる数")
    ap.add_argument("--review", action="store_true", help="研究の点検 (上位モデル) を必ず行う")
    ap.add_argument("--notify", action="store_true", help="Discord に週末のまとめを送る (指定が無くても日曜の最後の回は送る)")
    a = ap.parse_args()
    now = pd.Timestamp.now(tz="UTC")
    from . import m1data, zoo
    m1 = m1data.load()
    miss = zoo.missing_days()
    cache = {}
    d5, f5 = _bars(m1, "5min"); cache["5min"] = (d5, f5)
    fams = sorted(f5)
    menu = _menu_text(fams)
    papers = read_papers(a.papers, menu, dry=a.dry)
    tried = load_trials() if os.path.exists(TRIALS) else pd.DataFrame(columns=["key", "R"])
    tried_keys = set(tried.key) if len(tried) else set()
    allp = pd.read_csv(PAPERS) if os.path.exists(PAPERS) else papers
    combos = propose(a.trials // 2, fams, allp, tried, dry=a.dry)
    # 論文が示した確かめる形も入れる
    for r in papers.itertuples() if len(papers) else []:
        try:
            for c in json.loads(r.tests or "[]")[:2]:
                if isinstance(c, dict) and c.get("種類") in fams and c.get("時間足") in TFS and c.get("時間帯") in WINDOWS and c.get("絞り込み") in FLT and c.get("決済") in EXITS:
                    combos.append({**c, "by": "論文", "理由": r.title[:40]})
        except Exception:
            pass
    combos = [c for c in combos if _key(c) not in tried_keys]
    combos += systematic(max(a.trials - len(combos), 0), fams, tried_keys | {_key(c) for c in combos}, np.random.default_rng(int(now.timestamp()) % 100000))
    seen, todo = set(), []
    for c in combos:
        if _key(c) not in seen:
            seen.add(_key(c)); todo.append(c)
    todo = todo[:a.trials]
    print(f"(作戦) 確かめる組み合わせ {len(todo)}個 (AI {sum(c['by'] == 'AI' for c in todo)}・論文 {sum(c['by'] == '論文' for c in todo)}・機械 {sum(c['by'] == '機械' for c in todo)})", flush=True)
    rows = []
    t_cut = fdr_t_cut(tried) if len(tried) else 3.0           # これまでの試行の数に応じた合格線 (多重検定)
    print(f"(合格線) 多重検定 FDR 10% の t値 {t_cut}", flush=True)
    seen = {}
    if len(tried) and "sig_id" in tried:
        seen = {sid: k for sid, k in zip(tried.sig_id, tried.key) if isinstance(sid, str) and sid}
    for k, c in enumerate(todo):
        t0 = time.time()
        try:
            st = evaluate(c, cache, m1, miss, seen=seen, t_cut=t_cut)
        except Exception as e:
            st = {"note": f"エラー {type(e).__name__}: {str(e)[:80]}"}
        row = {"time_utc": f"{now:%Y-%m-%d %H:%M}", "key": _key(c), "by": c.get("by", ""), "reason": str(c.get("理由", ""))[:60], **(st or {"note": "作れない"})}
        rows.append(row)
        print(f"[{k + 1}/{len(todo)}] {row['key']}: {row.get('R', row.get('note'))} {'★' if row.get('candidate') else ''} ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    for col in ("R", "build", "check", "t_check", "random_R", "n_year", "day_R", "candidate"):
        if col not in res:
            res[col] = np.nan
    if a.dry:
        print(res.head(20).to_string()); return
    from . import jlog
    jlog.append(TRIALS, res) if os.path.exists(TRIALS) else res.to_csv(TRIALS, index=False)
    allt = load_trials()
    # 深く確かめる (有望なものだけ。手数料2倍・1本遅れ・偽物の相場)
    deep_rows, fake_cache = [], {}
    for key in deep_targets(allt, a.deep):
        t0 = time.time()
        try:
            r = deep_check(key, cache, fake_cache, m1, miss, n_tests=len(allt), t_cut=t_cut)
        except Exception as e:
            r = {"key": key, "note": f"エラー {type(e).__name__}: {str(e)[:80]}"}
        r["time_utc"] = f"{now:%Y-%m-%d %H:%M}"
        deep_rows.append(r)
        print(f"(深く確かめる) {key}: 手数料2倍 {r.get('cost2_R')} / 1本遅れ {r.get('delay_R')} / 偽物 {r.get('fake_R')} {'◎強い候補' if r.get('strong') else ''} ({time.time() - t0:.0f}s)", flush=True)
    if deep_rows:
        from . import jlog as _jl
        _jl.append(DEEP, deep_rows)          # 列が増えても崩れないように
    try:     # 前の決まりで候補になったものを、適当に入る 200回 で確かめ直す (済んだものは飛ばす)
        recheck_old(allt, cache, m1, miss)
    except Exception as e:
        print("(確かめ直し) エラー:", e)
    # 時刻で決まる取引 (仲値・ロンドンフィックス)。結果は変わらないので、版が変わった時だけ計算する
    events = pd.read_csv(EVENTS) if os.path.exists(EVENTS) else None
    if events is None or "ver" not in events or int(events.ver.max()) != EVENT_VER:
        try:
            events = event_studies(m1)
            events.to_csv(EVENTS, index=False)
            print("(時刻で決まる取引) 計算し直した:\n" + events.to_string(), flush=True)
        except Exception as e:
            print("(時刻で決まる取引) エラー:", e)
    # テクニカル分析の使い方 (今ある作戦の合図を指標の状態で分ける)。版が変わった時だけ計算する
    from . import ta_usage
    TAU = J("journal", "ta_usage.csv")
    tau = pd.read_csv(TAU) if os.path.exists(TAU) else None
    if tau is None or "ver" not in tau or int(tau.ver.max()) != ta_usage.VER:
        try:
            for tf in ("15min", "5min"):
                if tf not in cache:
                    cache[tf] = _bars(m1, tf)
            tau = ta_usage.study(cache, miss)
            tau.to_csv(TAU, index=False)
            ta_usage.exit_study(cache, miss).to_csv(J("journal", "ta_exit.csv"), index=False)
            print("(テクニカル分析の使い方) 計算し直した:", len(tau), "通り", flush=True)
        except Exception as e:
            print("(テクニカル分析の使い方) エラー:", e)
    learn = summarize(res, papers, allt, dry=a.dry)
    # 研究の点検: 1つの週末に1回 (土曜の最初の回か、Claude が起動した回)。上位モデルの枠は少ないので毎回は呼ばない
    reviews = []
    rv_done = os.path.exists(REVIEW) and (pd.to_datetime(pd.read_csv(REVIEW).time_utc, utc=True) >= now - pd.Timedelta(hours=36)).any()
    if a.notify or a.review or not rv_done:
        try:
            reviews = review(allt, fams, events, now, tau=tau)
        except Exception as e:
            print("(研究の点検) エラー:", e)
    write_report(now, res, papers, learn, len(allt), n_candidates(allt), events=events)
    # お題 (2026-12-11 利用者の指示。config/lab_topics.json): 23年の分は版が変わった時だけ。記録の答え合わせは週末の最初の回・日曜の最後の回・Claude が起動した回
    topics_md = ""
    try:
        from . import lab_topics
        tp = pd.read_csv(lab_topics.CSV) if os.path.exists(lab_topics.CSV) else pd.DataFrame(columns=["time_utc", "topic"])
        tp_done = ((tp.topic == 2) & (pd.to_datetime(tp.time_utc, utc=True) >= now - pd.Timedelta(hours=36))).any() if len(tp) else False
        if a.notify or not tp_done or (now.weekday() == 6 and now.hour >= 17):
            topics_md = lab_topics.run(cache, m1, miss)
        else:   # お題を計算しない回も、システムが次の課題を考えて確かめる (2026-12-12 利用者『課題システムにかんがえさせてやらせといて』)
            lab_topics.more_tasks(cache, m1, miss)
    except Exception as e:
        import traceback; traceback.print_exc()
        print("(お題) エラー:", e)
    try:   # スキャルピング (2026-12-19 利用者『週末研究所にスキャルピングで勝てる方法探させといて』。コストを引いて判定。fxpred/scalp_lab.py)
        from . import scalp_lab
        scalp_lab.run(minutes=float(os.environ.get("SCALP_MINUTES", "60")))
    except Exception as e:
        import traceback; traceback.print_exc()
        print("(スキャルピング) エラー:", e)
    nr = {"time_utc": f"{now:%Y-%m-%d %H:%M}", "trials": len(res), "candidates": int(res.candidate.fillna(False).astype(bool).sum()),
          "papers": len(papers), "deep": len(deep_rows), "strong": sum(bool(r.get("strong")) for r in deep_rows),
          "learn": json.dumps(learn, ensure_ascii=False)[:3000]}
    pd.DataFrame([nr]).to_csv(NOTES, mode="a", header=not os.path.exists(NOTES), index=False) if not os.path.exists(NOTES) else __import__("fxpred.jlog", fromlist=["append"]).append(NOTES, pd.DataFrame([nr]))
    # Discord: 毎回は送らない (週末に約20回動くため)。日曜の最後の回・Claude が起動した回・強い候補が出た時だけ、週末のまとめを送る
    strong_now = [r for r in deep_rows if r.get("strong")]
    last_run = now.weekday() == 6 and now.hour >= 17
    if not (a.notify or last_run or strong_now):
        print("(通知) 今回は送らない (日曜の最後の回にまとめて送る)")
        return
    from . import notify
    wk0 = (now - pd.Timedelta(days=(now.weekday() - 5) % 7)).normalize()          # この週末の土曜 0時 (UTC)
    tw = allt[pd.to_datetime(allt.time_utc, utc=True) >= wk0]
    dp = pd.read_csv(DEEP) if os.path.exists(DEEP) else pd.DataFrame(columns=["time_utc", "key", "strong"])
    dw = dp[pd.to_datetime(dp.time_utc, utc=True) >= wk0]
    big = tw.dropna(subset=["R"]); big = big[big.n_year >= 50].sort_values("R", ascending=False).head(5)
    body = [f"この週末: 試した組み合わせ {len(tw)}個・候補 (偶然の見分けを通ったもの・これまでの合計) {n_candidates(allt)}個・深く確かめた {len(dw)}個 (強い候補 {int(dw.strong.fillna(False).astype(bool).sum()) if len(dw) else 0}個)・これまでの合計 {len(allt)}個"]
    body += [f"{'★' if r.candidate else '・'} {r.key.replace('|', ' / ')}: {r.R:+.3f}R (作る {r.build} / 確かめ {r.check}・年{r.n_year:.0f}回)" for r in big.itertuples()]
    for r in strong_now:
        body.append(f"◎ 強い候補: {r['key'].replace('|', ' / ')} (手数料2倍 {r['cost2_R']} / 1本遅れ {r['delay_R']} / 偽物 {r['fake_R']})")
    if learn.get("一言"):
        body.append(f"💡 {learn['一言']}")
    for o in reviews:
        if o.get("総評"):
            body.append(f"🔎 点検 {o['who']}: {o['総評']}")
    if events is not None and len(events) and events["有望"].astype(bool).any():
        body.append("⏰ 時刻で決まる取引の有望なもの: " + "・".join(f"{r['作戦']} [{r['日']}] {r['平均pips']:+.2f}pips" for _, r in events[events["有望"].astype(bool)].iterrows()))
    if topics_md or os.path.exists(J("reports", "lab_topics.md")):
        body.append("📚 9つのお題 (相場ごとのテクニカル・AIの精度・ニュースの影響・環境分析・ニュース/通知の速さ・新テクニカル・勝ち方・取れた相場) の結果: reports/lab_topics.md")
    try:      # 2026-12-24 スキャルピングの毎週の研究と紙の運用 (fxpred/scalp_weekly.py)。合格したものはここで利用者に聞く
        from . import scalp_weekly
        body += scalp_weekly.section(now)
    except Exception as e:
        print("(スキャルピングの毎週の研究) エラー:", e)
    body.append("候補は本番の見張りで確かめるまで通知に使わない。詳細: reports/weekend_lab.md")
    notify.send("🧪 週末の研究所のまとめ" if last_run else "🧪 週末の研究所 (途中経過)", "\n".join(body), color=3447003)

def _triangle_fams(d, n: int = 36) -> dict:
    """三角持ち合いの抜け (2026-12-15 利用者『上昇三角・対称三角どおりに動いた。チャートパターンは週末研究の対象に』)。
    直前 n 本の高値・安値にそれぞれ直線を当てはめ (最小二乗。抜く足は含めない)、値幅が始めの6割以下に縮んだ時を持ち合いとみる。
    - 上昇三角: 上の線がほぼ平ら・下の線が上がる → 上の線の延長を終値で抜けたら買い (下降三角はその逆で売り)
    - 対称三角: 上の線が下がり・下の線が上がる → 抜けた向きに付く
    前の足は線の内側にあった時だけ (同じ抜けで何度も出さない)。過去の研究 (reports/technical.md 2026-11-28) は日足の値幅の縮みだけで、形の向きは見ていない"""
    hi, lo, c = d.High.reset_index(drop=True), d.Low.reset_index(drop=True), d.Close.reset_index(drop=True)
    x = pd.Series(np.arange(len(d), dtype=float))
    vx = x.rolling(n).var()
    sh, sl = hi.rolling(n).cov(x) / vx, lo.rolling(n).cov(x) / vx          # 1本あたりの傾き
    mh, ml = hi.rolling(n).mean(), lo.rolling(n).mean()
    half = (n - 1) / 2
    w0 = (mh - sh * half) - (ml - sl * half)                                  # 窓の始めの値幅
    w1 = (mh + sh * half) - (ml + sl * half)                                  # 窓の終わりの値幅
    up_next, dn_next = mh + sh * (half + 1), ml + sl * (half + 1)              # 次の足での線の位置
    rise_h, rise_l = sh * (n - 1) / w0, sl * (n - 1) / w0                      # 窓の間に線が動いた量 (始めの値幅に対する割合)
    sq = (w1 > 0) & (w1 <= 0.6 * w0)
    asc, desc = sq & (rise_h.abs() <= 0.15) & (rise_l >= 0.25), sq & (rise_l.abs() <= 0.15) & (rise_h <= -0.25)
    sym = sq & (rise_h <= -0.15) & (rise_l >= 0.15)
    # 窓は前の足まで → 1本ずらして今の足と比べる
    asc, desc, sym = [m.shift(1, fill_value=False).astype(bool) for m in (asc, desc, sym)]
    u, l = up_next.shift(1), dn_next.shift(1)
    inside = (c.shift(1) <= hi.rolling(n).max().shift(1)) & (c.shift(1) >= lo.rolling(n).min().shift(1))
    bu, bd = inside & (c > u), inside & (c < l)
    return {"三角持ち合い(上昇・下降)の抜け": np.where(asc & bu, 1, np.where(desc & bd, -1, 0)),
            "三角持ち合い(対称)の抜け": np.where(sym & bu, 1, np.where(sym & bd, -1, 0))}


if __name__ == "__main__":
    main()
