"""調査班 (Groq 無料枠): ほかの担当 (相談役) が「調べてほしい」と頼んだことと、毎時の定番の調べものを、
Google ニュースの見出しから集めて Groq に読ませ、要点・ドル円への影響・確かさをまとめる。
Groq は自分でネットを見ないので、集めるのはこのプログラム (無料の RSS)。結果は journal/research.csv と、次の会議の中身に入る。
回数: 30分ごと: 定番 5件 (1時間に1回) + 依頼 最大6件 (1日 約400回まで)。Groq の1日の合計は 800回まで (groq.DAY_CAP)。判断の重みは0 (記録して採点)"""
import json
import os

import pandas as pd
from fxpred import jlog as _jlog   # 記録は最後に足すだけ (前の行に触らない)


def _append(path, df):
    """記録に行を足す。列が増えた時は、古い行と合わせて書き直す (列がずれて壊れないように)"""
    if os.path.exists(path):
        old = pd.read_csv(path)
        if list(old.columns) != list(df.columns):
            _jlog.append(path, df)
            return
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
PATH = os.path.join(ROOT, "journal", "research.csv")
QUEUE = os.getenv("FX_RESEARCH_QUEUE", "state/research_queue.json")
STANDING = ["ドル円 介入 OR 財務官", "FRB 高官 発言", "日銀 総裁 OR 審議委員 発言", "米国債 利回り", "円相場 要因"]
PER_HOUR = 6        # 30分ごとの依頼の上限 (定番は1時間に1回)
# 利用者が寝ている時間 (日本時間 1〜10時) は、空いている無料枠で海外 (英語) のニュースを多めに調べる (利用者の指示 11/26)。
# この時間は欧米の取引時間なので、日本語のニュースより英語の方が早い。30分ごとに半分ずつ
NIGHT = ["USD JPY", "Federal Reserve rate outlook", "Fed officials speech", "Treasury yields", "Bank of Japan policy",
         "Japan yen intervention", "US economy data", "dollar index DXY", "Japan government bond yields", "risk sentiment stocks oil"]


def request(unit: str, queries: list[str]):
    """相談役などからの調査の依頼を順番待ちに入れる (同じ言葉は1回だけ)"""
    try:
        q = json.load(open(QUEUE))
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.research:36", _qe)
        q = []
    have = {x["q"] for x in q}
    for s in queries[:2]:
        s = str(s).strip()[:40]
        # 相談役の言葉があいまいだと暗号資産などの関係ない記事を拾うので、為替の言葉が無ければ「ドル円」を付ける
        if s and not any(k in s for k in ("ドル", "円", "FRB", "日銀", "米", "為替", "金利", "介入")):
            s = "ドル円 " + s
        if s and s not in have:
            q.append({"unit": unit, "q": s})
            have.add(s)
    os.makedirs(os.path.dirname(QUEUE) or ".", exist_ok=True)
    json.dump(q[-40:], open(QUEUE, "w"), ensure_ascii=False)


def run(now=None) -> list[dict]:
    from . import groq
    from .. import specialists as sp
    now = now or pd.Timestamp.now(tz="UTC")
    mark = QUEUE + ".last"
    slot = f"{now.floor('30min'):%Y-%m-%d %H:%M}"
    try:   # 30分に1回だけ (毎時の分析は1時間に2回動く)
        if open(mark).read().strip() == slot:
            return []
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.research:60", _qe)
        pass
    os.makedirs(os.path.dirname(mark) or ".", exist_ok=True)
    open(mark, "w").write(slot)
    try:
        q = json.load(open(QUEUE))
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.research:66", _qe)
        q = []
    todo = ([{"unit": "定番", "q": s} for s in STANDING] if now.minute < 30 else []) + q[:PER_HOUR]
    jh = (now + pd.Timedelta(hours=9)).hour
    if 1 <= jh < 10:
        half = NIGHT[:5] if now.minute < 30 else NIGHT[5:]
        todo += [{"unit": "夜の調査", "q": s, "lang": "en"} for s in half]
    rest = q[PER_HOUR:]
    rows, heads_by = [], {}
    fails = 0
    for t in todo:
        if (not groq.allowed("調査") and not groq.spent()) or fails >= 2:   # 使い切った時は Gemma の予備へ進む (2026-12-13)
            # 2026-12-04: 2秒おきに続けて呼ぶと、1分あたりの量の上限 (429) で全部のモデルが休みに入り、残りが全部『モデルなし』で失敗していた
            # (12/02〜 失敗が成功より多い)。続けて2回だめなら、この回はやめる (次の30分の回に回す)
            break
        import time as _t
        _t.sleep(6)     # 1分あたりの量の上限に当たらないよう間をあける (2秒 → 6秒)
        heads = sp.headlines(query=t["q"], hours=12 if t.get("lang") == "en" else 24, lang=t.get("lang", "ja"))[:15]
        if not heads:
            continue
        lines = "\n".join(f"- {(x['time'] + pd.Timedelta(hours=9)):%m/%d %H:%M} {x['title']}" for x in heads)
        heads_by[t["q"]] = lines[:1500]
        q_txt = (f"FX (ドル円) の調査班。「{t['q']}」について直近24時間のニュースの見出し:\n{lines}\n"
                      "見出しに書かれていることだけを使い、推測はしない。英語の見出しでも答えは日本語で。JSON だけ: "
                      '{"要点": "60字以内", "ドル円への影響": -1〜1 (ドル円が上がる材料=+。下がる材料 (介入・介入警戒・日銀の利上げ観測・米金利の低下・リスク回避) =-。どちらとも言えなければ 0), "確かさ": 0〜1, "新しさ": "最も新しい見出しの時刻 MM/DD HH:MM"}')
        r = groq.call("調査", q_txt)
        if not isinstance(r, dict) and groq.spent():   # 2026-12-13 利用者『予備に足す』: Groq の枠を使い切った時だけ Gemma に同じ文を読ませる
            from . import gemma
            r = gemma.backup("調査", q_txt)
        if not isinstance(r, dict):
            fails += 1
            continue
        fails = 0
        sm = str(r.get("要点", "")).strip()
        if sm in ("", "60字以内") or any(w in sm for w in ("60字以内", "確かさ", "MM/DD")) or sm.startswith("["):   # 答えの見本の写し (12/04 allam-2-7b) も記録しない   # 答えの見本の写し (2026-12-03) は記録しない
            from .ai_review import log as _rv          # 飛ばさず REVIEW に残す (2026-12-04 利用者の指示)
            _rv("調査", "groq", r, kind="答えの見本の写し")
            continue
        try:
            eff = max(-1.0, min(1.0, float(r.get("ドル円への影響", 0))))
            conf = max(0.0, min(1.0, float(r.get("確かさ", 0))))
        except Exception:
            eff, conf = 0.0, 0.0
        rows.append({"time_utc": f"{now:%Y-%m-%d %H:%M}", "unit": t["unit"], "query": t["q"], "summary": str(r.get("要点", ""))[:90],
                     "effect": round(eff, 2), "confidence": round(conf, 2), "newest": str(r.get("新しさ", ""))[:12], "n": len(heads)})
    if rows and now.minute < 30:   # Gemini が Groq のまとめを見出しと照らして確かめる (1時間に1回、最初の3件)
        try:
            from . import gem
            chk = gem.call("調査の確認", "FX の調査班 (別のAI) が見出しからまとめた要点が、見出しの内容と合っているかを確かめる。"
                           "見出しに無いことを書いていたら「疑わしい」。JSON だけ: {\"checks\": [\"合っている\" か \"疑わしい\", ...]} (順番どおり)\n\n"
                           + "\n\n".join(f"{i + 1}. 調べたこと: {x['query']}\n要点: {x['summary']}\n見出し:\n{heads_by.get(x['query'], '')}"
                                           for i, x in enumerate(rows[:3])))
            if isinstance(chk, dict):
                for x, v in zip(rows[:3], chk.get("checks", [])):
                    x["checked"] = str(v)[:6]
        except Exception as e:
            print("調査の確認のエラー:", e)
    if rows:
        os.makedirs(os.path.dirname(PATH), exist_ok=True)
        _append(PATH, pd.DataFrame(rows))
    try:
        json.dump(rest, open(QUEUE, "w"), ensure_ascii=False)
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.research:114", _qe)
        pass
    return rows


def recent(hours=6, n=6) -> list[str]:
    """会議の中身に入れる、直近の調査の要点"""
    if not os.path.exists(PATH):
        return []
    d = pd.read_csv(PATH)
    d = d[pd.to_datetime(d.time_utc, utc=True) >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)]
    d = d.sort_values("confidence", ascending=False).drop_duplicates("query").head(n)
    d = d[~d.summary.astype(str).str.strip().isin(["", "60字以内"])]
    # 向きの数字 (影響) は載せない: 2026-12-03 ボスの点検で、9割以上が同じ向きなのに4時間後の当たり 49% (91回)。検証されていない数字を会議の判断材料にしない
    return [f"{r.query}: {r.summary} (確かさ {r.confidence:.1f})" for r in d.itertuples()]
