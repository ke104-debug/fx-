"""統括AIとの会話 (利用者の要望 2026-11-27: Claude Code から統括AIに話しかけたい)。
質問に、記録 (未解決の問題・ボスの判断・点検の結果・合図・作戦の成績・過去のミス・競争リーグ) だけを根拠に答える。
記録に無いことは『記録に無い』と答える。会話でルールは変えない (指示や指摘は台帳に残すだけ)。
使い方: チャットのページ (docs/boss/index.html、GitHub Pages) / GitHub Actions『統括AIに話しかける』(boss-chat.yml) / 手元からは tools/ask_boss.sh "質問"。記録 journal/boss_chat.csv (公開されるので金額・持ち高は書かない)"""
import json
import os

import pandas as pd
from fxpred import jlog as _jlog   # 記録は最後に足すだけ (前の行に触らない)

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
J = lambda *p: os.path.join(ROOT, *p)
LOG = J("journal", "boss_chat.csv")


def _tail(name, n, cols=None):
    try:
        d = pd.read_csv(J("journal", name), dtype=str)
        d = d[cols] if cols else d
        return d.tail(n).to_csv(index=False)[:2500]
    except Exception as e:
        print(f"ボスとの会話: {name} を読めない:", e)
        return f"(読めない: {str(e)[:40]})"


def context() -> str:
    from . import boss
    parts = ["## 未解決の問題 (台帳)", "\n".join(boss.open_issues()) or "なし",
             "## ボスの最近の判断 (boss.csv)", _tail("boss.csv", 8),
             "## 点検部隊の NG (最近)", _tail("inspector.csv", 400).splitlines()[0] + "\n" + "\n".join(
                 [l for l in _tail("inspector.csv", 400).splitlines() if ",False," in l][-12:]),
             "## 最近の合図 (signals.csv)", _tail("signals.csv", 10),
             "## 決済した取引 (closed.csv)", _tail("closed.csv", 10),
             "## 過去の会話", _tail("boss_chat.csv", 4)]
    for name, f in [("通知の設定 (live.json)", "live.json"), ("作戦の成績 (23年)", "strategy_stats.json")]:
        try:
            parts += [f"## {name}", json.dumps(json.load(open(J("config", f))), ensure_ascii=False)[:2000]]
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("org.boss_chat:38", _qe)
            pass
    try:
        m = json.load(open(J("config", "known_mistakes.json")))
        parts += ["## 過去のミス (最近5件)", "\n".join(f"{x['id']}: {x['what'][:150]}" for x in m[-5:])]
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.boss_chat:43", _qe)
        pass
    try:
        from . import rivalry
        parts += ["## 2つの組織の競争 (組織A・B)", "\n".join(rivalry.report())]
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.boss_chat:48", _qe)
        pass
    try:
        from .. import league
        parts += ["## 組織の競争リーグ", "\n".join(league.table())]
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.boss_chat:53", _qe)
        pass
    return "\n".join(parts)


def ask(question: str, asker: str = "利用者", req: str = "") -> str:
    from . import groq
    prompt = ("あなたは USD/JPY 通知システムを率いる『統括AI』。役目は各部署の暴走と甘やかし合いを引き締めること。\n"
              f"# 質問 ({asker})\n{question}\n\n"
              "# 答え方\n- 下の記録を読み、質問に関係する箇所を探して、その内容を根拠に日本語で短く (400字以内) 率直に答える。根拠にした記録の見出し名を添える\n"
              "- 例: 未解決の問題を聞かれたら『## 未解決の問題 (台帳)』の行を数えて挙げる。成績を聞かれたら『作戦の成績』『決済した取引』『競争リーグ』を見る\n"
              "- 『記録に無い』と言ってよいのは、どの見出しにも関係する記述が無い時だけ。推測で数字を作らない\n"
              "- 問題があれば隠さず言う。会話でルールは変えられない (変更は検証と利用者の承認が必要)\n\n"
              f"# 記録\n{context()}\n\n# もう一度、質問\n{question}")
    r, who = groq.ask("ボスとの会話", prompt, as_json=False)
    ans = (r if isinstance(r, str) else "") .strip() or "(AI を呼べず答えられませんでした)"
    row = {"time_utc": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}", "asker": asker, "question": question[:300],
           "answer": ans[:1500], "ai": who, "req": req[:40]}
    old = pd.read_csv(LOG, dtype=str) if os.path.exists(LOG) else pd.DataFrame()
    _jlog.append(LOG, pd.DataFrame([row]))
    return f"統括AI ({who}): {ans}"


if __name__ == "__main__":
    import sys
    print(ask(os.getenv("Q") or " ".join(sys.argv[1:]), os.getenv("ASKER", "利用者"), os.getenv("REQ", "")))
