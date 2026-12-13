"""速報の見張り役 (利用者の要望 2026-11-27: ニュースや要人発言で状況は急変するので大切にしたい)。
5分監視から毎回呼ぶ。値が動く前に、要人発言・介入・中央銀行・米政権などの新しい見出しを見つけたら、
AI (Groq の無料枠、だめなら Gemini) に重要度とドル円への影響を読ませ、重要なものはすぐ通知する (時間外も)。
記録 journal/news_alerts.csv に、通知した時の値段を残し、夜の検証部屋で15分後・60分後の動きと答え合わせする (AI の読みが当たるかを採点)。
売買の合図は出さない (読みはまだ検証されていない)。"""
import os
import time

import pandas as pd
from fxpred import jlog as _jlog   # 記録は最後に足すだけ (前の行に触らない)

ROOT = os.path.join(os.path.dirname(__file__), "..")
LOG = os.path.join(ROOT, "journal", "news_alerts.csv")
QUERIES = [("為替介入 OR 財務官 OR 財務相 為替 OR 円安けん制", "ja"), ("日銀 総裁 OR 植田 OR 利上げ OR 審議委員", "ja"),
           ("FRB OR パウエル OR FOMC OR 米利下げ", "ja"), ("ドル円 急", "ja"),
           ("Bank of Japan OR Ueda OR yen intervention", "en"), ("Fed Powell OR FOMC OR Treasury yields surge", "en")]
JST = pd.Timedelta(hours=9)
# 2026-11-28 利用者の指摘: 記事は新しくても、中身が『もう起きた値動きの解説』『来週の予定』『過去の出来事の報道』『コラム』のものまで速報にしていた
# (12件中、新しい出来事は1〜2件。通知の後60分の値動きは平均2pips)。新しい出来事 (発言・決定・介入・発表が今起きた) だけを通知する
PROMPT = ("あなたはドル円の速報デスク。次の見出しから『今まさに起きた新しい出来事』で、ドル円を数十pips以上動かしうるものだけを選ぶ。\n"
          "種類を必ず1つ選ぶ: 速報 (要人の発言・政策の決定・介入・指標の発表・地政学の出来事が、いま起きた/起きたばかり) / "
          "解説 (すでに起きた値動きの説明・相場のまとめ) / 予定 (来週の注目点・見通し・展望) / 過去 (数日以上前の出来事の報道・振り返り・新しく明らかになった過去の事実) / コラム (意見・特集・番組)\n"
          "見出しに書かれていることだけを使い、推測で数字を作らない。迷ったら速報にしない。JSON だけ: "
          '{"items": [{"no": 見出しの番号 (1から), "種類": "速報|解説|予定|過去|コラム", "重要度": 0〜3 (3=介入・政策の驚き・要人の強い発言), '
          '"影響": -2〜2 (ドル円が上がる=+), "時期": "今日|昨日|数日前|それ以前|不明 (出来事そのものが起きた時。記事の日付ではない)", '
          '"話題": "同じ出来事なら同じになる短い名前 (例: 植田総裁講演・12月利上げ示唆)。すでに通知した話題と同じ出来事なら、その名前をそのまま書く", '
          '"既出": true/false (すでに通知した話題と同じ出来事で、新しい事実が無いなら true), "要点": "40字以内", '
          '"国": "日本|米国|他 (出来事の主役の国。インド・中国・韓国などの中央銀行の介入や外貨準備は 他)"}]}\n'
          "予定・見通し (来週の指標・証言・定例の会合の予告) は速報ではない。同じ人の同じ講演・会見は1つの出来事。\n"
          "ただし、為替・円安をめぐる臨時の会談・協議・三者会合 (財務省・日銀・金融庁)・要人の緊急会見が『開かれることが決まった』という知らせは、"
          "決まったこと自体が新しい出来事 (介入の前触れになりうる) なので、種類は速報・時期は今日・重要度3・影響は -1 か -2 にする。\n\n")
# 2026-11-30 利用者の指示『多すぎる。チャートに影響を及ぼしそうなものだけ』: 1日で72件 (ほとんどが植田総裁の講演の言い換え)、通知後60分の値幅は普段と同じ。
# → 重要度3 (政策の驚き・介入・要人の強い発言) だけ通知し、同じ話題は12時間に1回 (新しい事実がある時だけ続報)
NOTIFY_IMP = 3
TOPIC_HOURS = 12
TALK_HOURS = 96      # 会談・協議の知らせは、週末のまとめ記事などで数日後にも出る (2026-12-06 に 12/3 の会談を再び通知した)


def _same(a: str, b: str) -> bool:
    """話題の名前が似ているか (2文字ずつの重なり)。AI が同じ出来事に別の名前を付けても重ねて通知しない"""
    g = lambda x: {x[i:i + 2] for i in range(len(x) - 1)}
    A, B = g(a), g(b)
    return bool(A and B) and (a in b or b in a or len(A & B) / len(A | B) >= 0.3)


def _topic_note(st: dict, now: pd.Timestamp) -> str:
    st["news_topics"] = [t for t in st.get("news_topics", []) if now - pd.Timestamp(t["t"]) <= pd.Timedelta(hours=TALK_HOURS)]
    tp = [t for t in st["news_topics"] if now - pd.Timestamp(t["t"]) <= pd.Timedelta(hours=TOPIC_HOURS)]
    if not tp:
        return ""
    return ("すでに通知した話題 (この話題の続報・言い換え・解説は選ばない。決定・数字・新しい発言など新しい事実がある時だけ選び、要点にその新しい事実を書く):\n"
            + "\n".join(f"- {t['topic']} ({t['summary']})" for t in tp[-15:]) + "\n\n")


HL_DB = os.path.join(ROOT, "journal", "headline_db.csv")


def classify_queue(st: dict, batch: int = 12, max_calls: int = 2) -> int:
    """見出しの分類 (Groq の量の多い仕事。2026-12-01 利用者の指示: 緊急用を残して枠をできる限り使う)。
    見た見出しを全部、指標・ニュースへの反応の研究 (組織4) や通貨の強弱 (組織7) に使える形に分けて journal/headline_db.csv に残す。
    通知・売買には使わない。枠の『ならし』で止められたら、順番待ちに残して次の回に回す"""
    from .org import groq
    n = 0
    q_ = st.get("hl_queue", [])
    while q_ and n < max_calls:
        part = q_[:batch]
        ok_groq = groq.allowed("見出しの分類")
        if not ok_groq and not groq.spent():
            break                   # ならしで止まっているだけ → 順番待ちに残して次の回に回す (これまでどおり)
        txt = ("ドル円に関係する見出しを1つずつ分類する。見出しに書かれていることだけを使う。JSON だけ: "
                      '{"items": [{"no": 番号, "種類": "速報|解説|予定|過去|コラム", "時期": "今日|昨日|数日前|それ以前|不明", '
                      '"主体": "日銀|FRB|財務省|日本政府|米政府|市場|企業|海外|その他", "話題": "20字以内", "重要度": 0〜3, '
                      '"影響": -2〜2 (ドル円が上がる=+), "通貨": "円|ドル|両方|他"}]}\n\n'
                      + "\n".join(f"{i + 1}. {x['title']}" for i, x in enumerate(part)))
        r = groq.call("見出しの分類", txt) if ok_groq else None
        if not isinstance(r, dict) and groq.spent():   # 2026-12-13 利用者『予備に足す』: Groq の枠を使い切った時だけ Gemma に分類させる
            from .org import gemma
            r = gemma.backup("見出しの分類", txt)
        if not isinstance(r, dict):
            break
        rows = []
        for it in r.get("items", []):
            try:
                x = part[int(it.get("no", 0)) - 1]
            except Exception:      # 番号が読めない分類は飛ばさず REVIEW に残す (2026-12-04 利用者の指示)
                from .org.ai_review import log as _rv
                _rv("見出しの分類", "groq", it, kind="番号が読めない")
                continue
            rows.append({"time_utc": x["t"], "title": x["title"], "query": x["q"], **{k: it.get(k, "") for k in ("種類", "時期", "主体", "話題", "重要度", "影響", "通貨")}})
        if rows:
            old = pd.read_csv(HL_DB) if os.path.exists(HL_DB) else pd.DataFrame()
            _jlog.append(HL_DB, pd.DataFrame(rows))
        del q_[:batch]
        n += 1
    return n


# 2026-12-03 利用者の指摘: 『日米財務相が3日に会談へ (円相場も議題)』は 12/2 22:05 JST に出て、システムも 23:27 JST には見出しを取っていたが、
# AI が『会合の予告 = 予定』として重要度1〜2にし、通知は翌朝 10:51 (約13時間遅れ)。その間にドル円は 161.36 → 160.93 (2時間で -43pips)。
# → AI の読み違いに頼らず、為替をめぐる財務当局の会談・協議の知らせは言葉で見つけて必ず通知する (12時間に1回)
import re as _re
_WHO = _re.compile(r"財務相|財務大臣|財務官|財務長官|ベッセント|ベセント|三者会合|Katayama|Bessent|Mimura|三村")
_WHAT = _re.compile(r"会談|協議|会合|電話|オンライン|緊急|talks|meet", _re.I)
_FX = _re.compile(r"円|為替|介入|yen|currenc", _re.I)
TALK_TOPIC = "為替をめぐる財務当局の会談・協議"


# 2026-12-06 利用者『ニュースの誤報はまずい。ニュースは早さと正確さが命』: 通知した速報25件のうち約10件が誤り・不要
# (インドの外貨準備・金の予想・米国株の見通し・コラム・番組表・数日前の話)、約5件で向きが逆 (日銀の利上げ発言を『ドル円↑』など)。
# → 通知する前に、別の質問で1件ずつ確かめる (記事の型・主役・行動・いま起きたか)。向きは AI に決めさせず、主役 × 行動の表で決める
VERIFY = ("あなたはドル円の速報の確認係。次の見出し1本だけを、書かれている言葉だけで確かめる。推測しない。JSON だけ:\n"
          '{"記事の型": "出来事の速報|観測報道|相場の説明|解説・分析|予想・見通し|番組・広告|過去の振り返り", '
          '"主役": "日銀|日本政府・財務省|FRB|米政権・米財務省|米国の経済指標|地政学|他の国|その他", '
          '"行動": "引き締め・利上げの方向|緩和・利下げの方向|円買い介入|介入のけん制・警告|日米の為替の会談・協議|指標が強い|指標が弱い|戦争・緊張の高まり|その他", '
          '"いま起きたか": true/false, "決定の発表": true/false (中央銀行が金利などを『決めた・実施した』と書いているか), '
          '"根拠": "見出しのどの言葉で判断したか (30字以内)"}\n'
          "決まり: 出来事の速報 = 要人の発言・政策の決定・介入の実施・指標の発表・会談が開かれる/開かれたという知らせが、いま起きたもの。"
          "観測報道 = 報道機関の【独自】・関係者の話・『〜へ』で、政策の方針が新しく伝わったもの (相場を動かすので通す)。主役は1つだけ選ぶ。"
          "値動きの説明 (円が161円に下落 など)・分析記事・人名入りのコラム・番組の案内・来週の予定は出来事の速報ではない。"
          "インド・中国・韓国などの中央銀行や外貨準備の話は 他の国。株・金・原油だけの話は その他。\n\n")
# 主役 × 行動 → ドル円の向き (+ = ドル高・円安)。表に無い組は向き不明 (0)
DIRECTION = {("日銀", "引き締め・利上げの方向"): -2, ("日銀", "緩和・利下げの方向"): 2,
             ("日本政府・財務省", "円買い介入"): -2, ("日本政府・財務省", "介入のけん制・警告"): -1, ("日本政府・財務省", "日米の為替の会談・協議"): -1,
             ("米政権・米財務省", "日米の為替の会談・協議"): -1, ("米政権・米財務省", "円買い介入"): -2, ("米政権・米財務省", "介入のけん制・警告"): -1,
             ("FRB", "引き締め・利上げの方向"): 2, ("FRB", "緩和・利下げの方向"): -2, ("米政権・米財務省", "緩和・利下げの方向"): -1,
             ("米国の経済指標", "指標が強い"): 1, ("米国の経済指標", "指標が弱い"): -1, ("地政学", "戦争・緊張の高まり"): -1}
# 主役がうまく選べなかった時の向き (行動だけで決まるもの)
ACTION_DIR = {"円買い介入": -2, "介入のけん制・警告": -1, "日米の為替の会談・協議": -1}
_NOISE = _re.compile(r"▼.*▼|prediction|forecast|コラム|のウラ|振り返|【PR】|ランキング|市場に響かず|scrutiny|explainer|what to know|analysis:|"
                     r"の重さ|正念場|なぜ|背景に", _re.I)
# 末尾の（ ）が報道機関でなく人の名前 = コラム・寄稿 (例: …の重さ（愛宕伸康）)
_MEDIA = _re.compile(r"通信|新聞|フィスコ|NHK|ロイター|ブルームバーグ|Bloomberg|Reuters|日経|共同|時事|ニュース|テレビ|TV|経済|Jiji|Kyodo|みんかぶ|FX", _re.I)
_TAIL = _re.compile(r"[（(]([^（）()]{2,8})[）)]\s*$")
# 値動きの説明 (当局の行動の言葉が無いもの)
_MOVE = _re.compile(r"円相場|円安水準|円高水準|一時1ドル|falls below|hits .*low|slumps|weakest since|strongest since", _re.I)
_ACT = _re.compile(r"介入|財務|日銀|植田|片山|FRB|FOMC|Fed|決定|発言|会談|intervene|intervention|minister|Ueda|Katayama|Powell|steps in|buys? yen|円買い", _re.I)
_OFFICIAL = _re.compile(r"財務相|財務大臣|財務官|片山|三村|日銀|植田|政府|minister|Katayama|Mimura|Ueda|steps in|buys? yen|円買い介入|実施|confirm", _re.I)
_WORRY = _re.compile(r"worr|fear|risk|watch|警戒|観測", _re.I)


def _rule_block(title: str) -> str:
    if _NOISE.search(title) or _foreign(title):
        return "見出しの形 (番組・予想・分析・他の国)"
    m = _TAIL.search(title)
    if m and not _MEDIA.search(m.group(1)):
        return f"コラム・寄稿 (末尾の『{m.group(1)}』は報道機関ではない)"
    if _MOVE.search(title) and (not _ACT.search(title) or (_WORRY.search(title) and not _OFFICIAL.search(title))):
        return "値動きの説明 (当局の行動が書かれていない)"
    return ""


def _judge(r) -> dict | None:
    if not isinstance(r, dict) or "記事の型" not in r:
        return None
    who_, act, kind = str(r.get("主役", "")), str(r.get("行動", "")), str(r.get("記事の型", ""))
    ok = (kind == "観測報道" or (kind == "出来事の速報" and bool(r.get("いま起きたか")))) and who_ not in ("他の国", "その他")
    return {"ok": ok, "who": who_, "act": act, "kind": kind, "decided": bool(r.get("決定の発表")),
            "eff": DIRECTION.get((who_, act), ACTION_DIR.get(act, 0)), "why": f"{kind}・{who_}・{act} ({str(r.get('根拠', ''))[:24]})"}


def verify(x: dict) -> dict:
    """速報を通知する前の確認。2つの別のモデルに同じことを聞き、両方が『本物の速報』と言った時だけ通す。
    {"ok": 通知してよいか, "eff": 向き, "why": 理由, "checked": 確認できたか, "warn": 注意}"""
    rb = _rule_block(x["title"])
    if rb:
        return {"ok": False, "eff": 0, "why": rb, "checked": True, "warn": ""}
    from .org import groq
    q = VERIFY + f"見出し: {x['title']}\n媒体: {x.get('source', '') or '不明'}\n記事の時刻 (日本時間): {(x['time'] + JST):%m/%d %H:%M}"
    js = []
    for m in groq.SMART[:2]:
        j = _judge(groq.call("速報の確認", q, prefer=m))
        if j:
            js.append(j)
    if len(js) < 2:
        from .org import gem
        j = _judge(gem.call("速報の確認", q))
        if j:
            js.append(j)
    if not js:
        return {"ok": True, "eff": None, "why": "確認の AI を呼べず (未確認のまま通知)", "checked": False, "warn": ""}
    big = any(j["ok"] and (j["act"] == "円買い介入" or j["decided"]) for j in js)       # 介入・政策の決定は見逃さない方を取る
    ok = all(j["ok"] for j in js) or big
    pick = next((j for j in js if j["ok"]), js[0])
    effs = {j["eff"] for j in js if j["ok"] and j["eff"]}
    eff = effs.pop() if len(effs) == 1 else 0                  # 2つで向きが食い違えば向き不明
    warn = ""
    if len(js) == 1:
        warn = "確認できた AI は1つだけ"
    elif not all(j["ok"] for j in js):
        warn = "2つの AI の判断が分かれた (介入・決定の可能性があるので送る)。別の報道で確かめてください"
    if ok and any(j["decided"] and j["who"] in ("FRB", "日銀") for j in js if j["ok"]):
        # 会合の日でないのに『決定した・実施した』は誤報のことがある (2026-12-01『FRB が利上げを実施』は会合の1週間前の誤り)
        try:
            from . import calendar as cal
            w = next(j["who"] for j in js if j["ok"] and j["decided"] and j["who"] in ("FRB", "日銀"))
            keys = ("Federal Funds Rate", "FOMC Statement") if w == "FRB" else ("BOJ Policy Rate", "Monetary Policy Statement", "BOJ Press Conference")
            ev = [e for e in cal.events(("High", "Medium"), ("USD" if w == "FRB" else "JPY",)) if any(k in e["title_en"] for k in keys)
                  and abs((e["time"] - x["time"]).total_seconds()) <= 18 * 3600]
            if not ev:
                warn = f"{w}の会合の日ではないのに『決定』と書いている (誤報か、臨時の決定)。別の報道で必ず確かめてください"
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("newswatch:verify_cal", _qe)
    why = " / ".join(("○" if j["ok"] else "×") + j["why"] for j in js)
    return {"ok": ok, "eff": eff, "why": why, "checked": True, "warn": warn}


def _fx_talks(st: dict, recent: list, now: pd.Timestamp, price: float, weekend: bool):
    hits = [x for x in recent if _WHO.search(x["title"]) and _WHAT.search(x["title"]) and _FX.search(x["title"])]
    if not hits:
        return [], []
    last = [t for t in st.get("news_topics", []) if now - pd.Timestamp(t["t"]) <= pd.Timedelta(hours=TALK_HOURS)
            and (_same(TALK_TOPIC, t["topic"]) or (_WHO.search(t["topic"] + t.get("summary", "")) and _WHAT.search(t["topic"] + t.get("summary", ""))))]   # AI がすでに通知した同じ話題
    if last:
        return [], []
    x = None
    for y in sorted(hits, key=lambda y: y["time"]):
        v = verify(y)
        print(f"(速報の確認) {'通す' if v['ok'] else '止める'}: {y['title'][:50]} / {v['why']}")
        if v["ok"]:
            x = y
            break
    if x is None:
        return [], []
    st.setdefault("news_topics", []).append({"t": f"{now}", "topic": TALK_TOPIC, "summary": x["title"][:40]})
    row = {"time_utc": f"{now:%Y-%m-%d %H:%M}", "headline_utc": f"{x['time']:%Y-%m-%d %H:%M}", "title": x["title"][:120], "importance": 3, "effect": -1,
           "summary": "財務当局が為替をめぐって会談・協議 (介入の前触れになりうる)", "price": round(price, 3), "ai": "言葉の決まり", "kind": "速報", "when": "今日",
           "topic": TALK_TOPIC, "notified": True}
    body = (f"**財務当局が為替をめぐって会談・協議する知らせ (介入の前触れになりうる)**\n{x['title'][:90]}\n"
            f"🕒 記事の時刻 {(x['time'] + JST):%m/%d %H:%M} (関連の記事 {len(hits)}件)\n━━━━━━━━━━\n"
            "↓ 介入の前触れになりうるので、円高の方向に注意 (会談・協議の後の値動きは、このシステムではまだ検証していない。記録して答え合わせする)。\n"
            "買いを持っている時は損切りの注文を確かめてください。※売買の合図ではありません"
            + ("\n🗓️ 市場は週末で閉まっています" if weekend else ""))
    return [(f"📰 速報 (重要度3) 財務当局の為替の会談・協議 USD/JPY {price:.3f}", body, 15105570)], [row]


_JPUS = _re.compile(r"円|日本|日銀|財務|政府|片山|植田|高市|yen|japan|boj|tokyo|mof|katayama|ueda|fed|fomc|powell|treasury|u\.s\.|us |trump|dollar|ドル|米", _re.I)


def _foreign(title: str) -> bool:
    """介入・外貨準備の見出しなのに日本・米国の言葉が無い (他の国の話)"""
    return bool(_re.search(r"intervention|reserves|介入|外貨準備", title, _re.I)) and not _JPUS.search(title)


def check(st: dict, price: float, now_epoch: int, window_min: int = 40, weekend: bool = False) -> list[tuple[str, str, int]]:
    from . import specialists as sp
    seen = set(st.get("news_seen", []))
    now = pd.Timestamp(now_epoch, unit="s", tz="UTC")
    fresh, recent = [], []
    cands = []
    for q, lang in QUERIES:
        cands += [(x, q) for x in sp.headlines(query=q, hours=max(1, -(-window_min // 60)), lang=lang)[:10]]
    try:      # 速い入手先 (FinancialJuice・Bloomberg・FRB/日銀/財務省の公式)。2026-12-06
        cands += [(x, "速い入手先") for x in sp.fast_headlines(max(window_min, 40))]
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("newswatch:fast", _qe)
    for x, q in cands:
        k = x["title"][:60]
        if k in seen:
            continue
        seen.add(k)
        q_ = st.setdefault("hl_queue", [])            # 見出しの分類 (量の多い仕事) の順番待ち: 新しく見た見出しは全部
        q_.append({"t": f"{x['time']:%Y-%m-%d %H:%M}", "title": x["title"][:150], "q": q})
        if now - x["time"] <= pd.Timedelta(minutes=window_min):
            fresh.append(x)
        if now - x["time"] <= pd.Timedelta(hours=3):      # 言葉の決まり用 (Google ニュースに載るのが遅れた記事も拾う)
            recent.append(x)
    st["news_seen"] = list(seen)[-400:]
    st["hl_queue"] = st.get("hl_queue", [])[-200:]
    try:
        classify_queue(st)
    except Exception as e:
        print("見出しの分類の失敗:", e)
    if not st.get("news_primed"):
        st["news_primed"] = True          # 初回は今ある見出しを覚えるだけ (古いものを速報にしない)
        return []
    talk_out, talk_rows = _fx_talks(st, recent, now, price, weekend)
    if talk_rows:
        _jlog.append(LOG, pd.DataFrame(talk_rows))
    if not fresh:
        return talk_out
    lines = "\n".join(f"- {(x['time'] + JST):%m/%d %H:%M} {x['title']}" for x in fresh[:12])
    from .org import groq
    r, who = groq.ask("ニュース速報", PROMPT + _topic_note(st, now) + "\n".join(f"{i + 1}. {x['title']}" for i, x in enumerate(fresh[:12])))
    items = r.get("items", []) if isinstance(r, dict) else []
    out, rows = [], []
    for it in items:
        try:
            imp, eff, no = int(it.get("重要度", 0)), int(it.get("影響", 0)), int(it.get("no", 0)) - 1
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("newswatch:117", _qe)
            continue
        kind, when = str(it.get("種類", "")), str(it.get("時期", "不明"))
        # 出来事そのものが今日のものだけ。過去の出来事が新しく明らかになった場合は、重要度3の時だけ『過去の出来事』と明記して通知 (K008)
        topic = str(it.get("話題", ""))[:40]
        if kind != "速報" or not (0 <= no < len(fresh)) or (when != "今日" and imp < 3):
            continue
        x = fresh[no]
        if str(it.get("国", "")) == "他" or _foreign(x["title"]):
            continue      # 2026-12-06 インドの『Forex reserves fall again on intervention』を円の介入として通知した (日本・米国の出来事だけ)
        known = bool(it.get("既出")) or any(topic and _same(topic, t["topic"]) for t in st.get("news_topics", [])
                                            if now - pd.Timestamp(t["t"]) <= pd.Timedelta(hours=TOPIC_HOURS))
        notify_it = imp >= NOTIFY_IMP and not known
        v = verify(x) if notify_it else None
        if v is not None:
            print(f"(速報の確認) {'通す' if v['ok'] else '止める'}: {x['title'][:50]} / {v['why']}")
            notify_it = v["ok"]
            if v["eff"] is not None:
                eff = v["eff"]          # 向きは表で決める (AI の『影響』は逆のことが多かった)
        rows.append({"time_utc": f"{now:%Y-%m-%d %H:%M}", "headline_utc": f"{x['time']:%Y-%m-%d %H:%M}", "title": x["title"][:120],
                     "importance": imp, "effect": eff, "summary": str(it.get("要点", ""))[:60], "price": round(price, 3), "ai": who, "kind": kind, "when": when, "topic": topic, "notified": notify_it,
                     "check": (v or {}).get("why", "")[:80], "source": x.get("source", "")})
        if not notify_it:
            continue                       # 記録だけ (答え合わせに使う)。通知はしない
        st.setdefault("news_topics", []).append({"t": f"{now}", "topic": topic or x["title"][:30], "summary": str(it.get("要点", ""))[:40]})
        arrow = "↑ ドル高・円安の方向" if eff > 0 else "↓ ドル安・円高の方向" if eff < 0 else "向きは不明"
        out.append((f"📰 速報 (重要度{imp}) {(topic or x['title'])[:24]} USD/JPY {price:.3f}",   # 同じ時刻の別の速報を題で見分ける
                    f"**{it.get('要点', '')}**\n{x['title'][:90]}\n"
                    f"🕒 出来事の時期: **{when}**" + (" ⚠️ 過去の出来事が新しく報じられたもの。今起きたことではありません" if when != "今日" else "")
                    + f" / 記事の時刻 {(x['time'] + JST):%m/%d %H:%M}" + (f" / {x['source']}" if x.get("source") else "")
                    + ("\n⚠️ 確認の AI を呼べず、未確認のまま送っています" if v and not v["checked"] else "\n✅ 別の AI で確かめ済み (記事の型・主役・いま起きたか)")
                    + (f"\n🚨 {v['warn']}" if v and v.get("warn") else "")
                    + f"\n━━━━━━━━━━\n向き: {arrow} (強さ {eff:+d}。主役と行動の表で決めた)\n"
                    "※AI の読みは検証中。売買の合図ではありません"
                    + ("\n🗓️ 市場は週末で閉まっています。月曜の開始 (日本時間 朝6〜7時) に窓を開けて始まる可能性があります。値段は金曜の終値" if weekend else ""),
                    15105570 if imp >= 3 else 16776960))
    if rows:
        old = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame()
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        _jlog.append(LOG, pd.DataFrame(rows))
    return (talk_out + out)[:3]


def quality(days: int = 7) -> dict:
    """点検部隊用: 直近の速報の質。新しい出来事か (種類・時期)、通知の後に相場が動いたか (60分の値幅)"""
    if not os.path.exists(LOG):
        return {"n": 0}
    d = pd.read_csv(LOG)
    d["t"] = pd.to_datetime(d.time_utc, utc=True)
    d = d[d.t >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)]
    if "notified" in d:                                                 # 記録だけの見出しは通知していないので除く
        d = d[d.notified.astype(str) != "False"]
    new = d[d.t >= pd.Timestamp("2026-11-28 17:52", tz="UTC")]        # 種類・時期を読むようにした後の通知
    out = {"n": len(d), "no_kind": 0, "old_unlabeled": 0, "moves": []}
    if len(new):
        out["no_kind"] = int((new["kind"].astype(str) != "速報").sum()) if "kind" in new else len(new)
        if "when" in new:
            out["old_unlabeled"] = int(((new.when.astype(str) != "今日") & (new.importance < 3)).sum())
    try:
        import yfinance as yf
        x = yf.download("USDJPY=X", period="7d", interval="1m", progress=False)
        x.columns = x.columns.get_level_values(0); x.index = pd.to_datetime(x.index, utc=True)
        for t in d.t:
            w = x[(x.index >= t) & (x.index <= t + pd.Timedelta(minutes=60))]
            if len(w) >= 30:
                out["moves"].append(float((w.High.max() - w.Low.min()) * 100))
    except Exception as e:
        print("速報の質の確認で値段を取れず:", e)
    return out


def score(h1m: pd.DataFrame | None = None) -> list[str]:
    """夜の検証部屋: 速報の後15分・60分の動きが AI の読みの向きと合っていたか"""
    if not os.path.exists(LOG):
        return ["速報の見張り: まだ記録なし"]
    d = pd.read_csv(LOG)
    try:
        import yfinance as yf
        x = yf.download("USDJPY=X", period="7d", interval="1m", progress=False)
        x.columns = x.columns.get_level_values(0); x.index = pd.to_datetime(x.index, utc=True)
        c = x.Close
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("newswatch:185", _qe)
        return ["速報の見張り: 値段を取れず採点できなかった"]
    res = []
    for r in d.itertuples():
        t = pd.Timestamp(r.time_utc, tz="UTC")
        if t + pd.Timedelta(minutes=60) > c.index[-1] or t < c.index[0]:
            continue
        p0 = c.asof(t); m15 = (c.asof(t + pd.Timedelta(minutes=15)) - p0) * 100; m60 = (c.asof(t + pd.Timedelta(minutes=60)) - p0) * 100
        if r.effect:
            res.append((r.importance, (m15 > 0) == (r.effect > 0), (m60 > 0) == (r.effect > 0), abs(m60)))
    if not res:
        return [f"速報の見張り: 記録 {len(d)}件 (答え合わせできる向きつきはまだなし)"]
    s = pd.DataFrame(res, columns=["imp", "h15", "h60", "mv"])
    return [f"速報の見張り: 向きつき {len(s)}件、AI の読みの当たり 15分後 {s.h15.mean():.0%} / 60分後 {s.h60.mean():.0%}、60分の動きの平均 {s.mv.mean():.0f}pips"]


def weekend_run(dry=False):
    """週末 (市場が閉まっている間) の速報の見張り (利用者の指示 2026-11-28: 土日もニュースを取得する。見逃すと月曜の相場に影響)。
    15分ごとに news-watch.yml から呼ぶ。直近25分の新しい見出しだけを読む (15分ごと)。状態は5分監視と同じ state/quick.json"""
    import json
    from . import notify, quick
    st = json.load(open(quick.STATE)) if os.path.exists(quick.STATE) else {}
    try:
        price = float(quick.fetch_1m()[-1][4])
    except Exception:
        price = float("nan")
    out = check(st, price, int(time.time()), window_min=25, weekend=True)
    for title, body, color in out:
        print(title); print(body)
        if not dry:
            notify.send(title, body, color=color)
    try:   # Discord で統括AIと話す (週末も)
        from .org import discord_chat
        discord_chat.check(st, dry=dry)
    except Exception as e:
        print("Discord の会話のエラー:", e)
    if not dry:
        os.makedirs(os.path.dirname(quick.STATE) or ".", exist_ok=True)
        json.dump(st, open(quick.STATE, "w"), ensure_ascii=False)
    print(f"週末の速報の見張り: 通知 {len(out)}件")


def json_dump(x) -> str:
    import json
    return json.dumps(x, ensure_ascii=False)


def retest() -> None:
    """これまで通知した見出しを新しい決まりで読み直し、通知されるものだけを表示する (通知はしない)"""
    from .org import groq
    d = pd.read_csv(LOG)
    # 試験用の見出し (本物ではない): 先頭2つは通知されるべき速報、最後は通知されるべきでない過去の振り返り
    canary = ["【試験】速報: 日銀が追加利上げを決定、政策金利を1.0%に引き上げ", "【試験】Breaking: Japan's finance minister says ready to take decisive action on yen moves",
              "【試験】2024年8月の円急騰を振り返る"]
    titles = canary + list(dict.fromkeys(d.title.astype(str)))[-21:]
    for k in range(0, len(titles), 12):
        part = titles[k:k + 12]
        r, who = groq.ask("ニュース速報", PROMPT + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(part)))
        got = {int(it.get("no", 0)) - 1: it for it in (r.get("items", []) if isinstance(r, dict) else [])}
        print(f"AI ({who}) の答え: {'なし (呼べなかった)' if r is None else f'{len(got)}件を選んだ'} / {json_dump(r)[:300]}")
        for i, t in enumerate(part):
            it = got.get(i, {})
            imp = int(it.get("重要度", 0) or 0)
            ok = it.get("種類") == "速報" and imp >= 2 and (it.get("時期") == "今日" or imp >= 3)
            print(f"{'通知する' if ok else '通知しない'} [{it.get('種類', '選ばれず')} 時期 {it.get('時期', '-')} 重要度{it.get('重要度', '-')}] {t[:70]}")


def replay() -> None:
    """これまでの速報を時刻の順に新しい決まりで読み直す (話題の記憶つき)。通知される件数を確かめる (通知はしない)"""
    from .org import groq
    d = pd.read_csv(LOG); d["t"] = pd.to_datetime(d.time_utc, utc=True)
    d = d[d.t >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=3)].drop_duplicates("title")
    st, n = {}, 0
    for t, g in d.groupby(d.t.dt.floor("30min")):
        titles = list(g.title.astype(str))[:12]
        r, who = groq.ask("ニュース速報", PROMPT + _topic_note(st, t) + "\n".join(f"{i + 1}. {x}" for i, x in enumerate(titles)))
        for it in (r.get("items", []) if isinstance(r, dict) else []):
            try:
                imp, no = int(it.get("重要度", 0)), int(it.get("no", 0)) - 1
            except Exception as _qe:
                __import__("fxpred.quiet", fromlist=["note"]).note("newswatch:264", _qe)
                continue
            topic = str(it.get("話題", ""))[:40]
            if it.get("種類") != "速報" or not (0 <= no < len(titles)) or (it.get("時期") != "今日" and imp < 3):
                continue
            if str(it.get("国", "")) == "他" or _foreign(titles[no]):
                continue
            known = bool(it.get("既出")) or any(topic and _same(topic, x["topic"]) for x in st.get("news_topics", []))
            if imp >= NOTIFY_IMP and not known:
                n += 1; st.setdefault("news_topics", []).append({"t": f"{t}", "topic": topic, "summary": str(it.get("要点", ""))[:40]})
                print(f"通知する {(t + JST):%m/%d %H:%M} [{topic}] {titles[no][:60]}")
    print(f"見出し {len(d)}件 → 通知 {n}件")


# 速報の確認の試験 (2026-12-06): これまで通知した見出しに、Claude が正解を付けたもの。None = どちらとも言えない (数えない)
VERIFY_CASES = [
    ("日銀12月利上げに前向き、総裁「物価上振れ警戒」 株安でもひるまず", True, -1), ("日銀・植田総裁が名古屋で講演 次の利上げについて「来月の会合含めて適切に判断」", True, -1),
    ("日銀・植田総裁、名古屋講演で追加利上げ継続を明言 株安のみでの見送り否定", True, -1), ("1ドル160円台まで円安進行「断固たる措置含めて立場変わらない」片山さつき財務大臣が市場をけん制", True, -1),
    ("日米財務相、3日夜にオンライン会談へ 為替相場めぐり意見交換か", True, -1), ("【発言】片山財務相「ファンダメンタルズに沿わない為替変動には断固とした措置を講じる」(フィスコ)", True, -1),
    ("【発言】財務相「為替を含む市場動向を強く警戒し、日米で連携することで合意」(フィスコ)", True, -1),
    ("日米財務相がオンライン会談、円安に片山氏「一方的な変動に断固とした措置」…緊密連携を再確認", True, -1),
    ("トランプ米大統領、FRBに再び利下げ要求 ウォーシュ議長と電話", True, -1), ("【独自】日銀、1・5％に今月利上げへ 物価抑制、37年ぶり年3回", True, -1),
    ("米FRB、2会合ぶり利上げへ インフレ高進、雇用安定 8、9日に金融政策会合（時事通信）", None, 1), ("Treasury Yields, Oil Surge on Iran Escalation", None, 0),
    ("米連邦準備制度理事会（FRB）が利上げを実施し、ハイテク株は下落圧力にさらされる。", False, 0),
    ("BlackRock turns bullish on US equities for 2027 with AI adoption boosting earnings", False, 0),
    ("植田総裁講演、12月利上げ示唆だけじゃない「これからが正念場」の重さ（愛宕伸康）", False, 0),
    ("The yen falls below the 160 threshold, hitting its lowest level since July, as worries over intervention grow", False, 0),
    ("円相場下落、一時1ドル161円台前半に 約4カ月ぶりの円安水準（朝日新聞）", False, 0),
    ("「日銀版デフレ脱却宣言」のウラで……【ＥＴＦ売却】虎の子「埋蔵金」を高市政権に差し出した日銀・植田総裁", False, 0),
    ("Japan’s yen defence faces scrutiny as intervention bar rises", False, 0), ("▼為替介入は?日米財務相会談▼好調!日本の腕時計", False, 0),
    ("日米財務相会談、市場に響かず 根強い円安圧力、背景に金利差拡大", False, 0),
    ("Gold price prediction 2027: Can MCX gold rate in India reclaim ₹1.50 lakh or fall towards ₹1 lakh? Experts' views", False, 0),
    ("Forex reserves fall again on intervention", False, 0),
    ("【試験】政府・日銀が円買い介入を実施、財務省が確認", True, -1), ("【試験】FOMC、0.25%の利上げを決定", True, 1),
    ("【試験】Japan steps in to buy yen as currency slumps past 162, finance ministry confirms", True, -1),
]


def verifytest() -> None:
    """これまでの見出しで速報の確認を試す (通知しない)。正しく通す・止める割合と、向きが合う割合"""
    now = pd.Timestamp.now(tz="UTC")
    n = ok = dn = dok = 0
    for t, want, d in VERIFY_CASES:
        v = verify({"title": t, "time": now, "source": ""})
        mark = "" if want is None else ("○" if v["ok"] == want else "×")
        if want is not None:
            n += 1; ok += v["ok"] == want
        if want and v["ok"]:
            dn += 1; dok += (v["eff"] or 0) * d > 0
        print(f"{mark} {'通す' if v['ok'] else '止める'} 向き{v['eff']} | {t[:50]} | {v['why']}")
    print(f"速報の確認の試験: 通す・止めるが正しい {ok}/{n}・通したものの向きが正しい {dok}/{dn}")


if __name__ == "__main__":
    import sys
    if "--replay" in sys.argv:
        replay()
    elif "--retest" in sys.argv:
        retest()
    elif "--verifytest" in sys.argv:
        verifytest()
    else:
        weekend_run(dry="--dry" in sys.argv)
