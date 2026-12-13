"""情報部の「AIに読ませる」専門AI: Google の Gemini (無料枠) にニュースの見出しを読ませ、6つの専門の立場から意見を出させる。
①経済指標 ②金融政策 ③ニュース ④地政学 ⑤他市場 ⑥センチメント

費用を出さないための決まり:
- キー (GitHub の Secret `GEMINI_API_KEY`) が無ければ何もしない
- 支払い方法を登録していない Google のプロジェクトのキーを使う (無料枠を超えると失敗するだけで、請求は起きない)
- 呼ぶのは1時間に1回まで・1日 MAX_PER_DAY 回まで (state/gemini.json)。ほかの仕事と合わせた無料枠の管理は gem.py
- 送るのは公開ニュースの見出しと、ドル円の価格だけ (利用者の情報は送らない)
重みは記録を始めた日から検証部が採点して決める (それまでは0 = 説明にだけ使う)。"""
import json
import os
import time
import urllib.request

import pandas as pd

from .. import specialists as sp

STATE = os.getenv("FX_GEMINI_STATE", "state/gemini.json")
MAX_PER_DAY = 30
ROLES = ["経済指標", "金融政策", "ニュース", "地政学", "他市場", "センチメント", "日本の政治・財政", "ドルか円か"]
QUERIES = ["ドル円", "日銀 金融政策", "FRB 利下げ OR 利上げ", "米国 経済指標", "地政学 リスク", "米国債 利回り",
           "為替介入 財務官 OR 財務相", "首相 財政 OR 選挙 OR 補正予算"]
API = "https://generativelanguage.googleapis.com/v1beta"


def _get(url, body=None, timeout=40):
    # キーは URL ではなくヘッダーで送る (エラー表示や記録にキーが残らないように)
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def _models() -> list[str]:
    """使える軽いモデル (flash) の候補を、優先する順に並べる。GEMINI_MODEL があればそれを先頭に"""
    ms = _get(f"{API}/models?pageSize=200").get("models", [])
    ok = [m["name"] for m in ms if "generateContent" in m.get("supportedGenerationMethods", [])]
    bad = ("image", "tts", "live", "audio", "embedding", "thinking", "native", "computer")
    flash = [m for m in ok if "flash" in m and not any(b in m for b in bad)]
    # 正式版 → lite → preview/exp の順。同じ中では新しい版を先に
    rank = lambda m: (("preview" in m or "exp" in m) * 2 + ("lite" in m), [-int(x) if x.isdigit() else 0 for x in m.replace("-", ".").split(".")])
    c = sorted(flash, key=rank)
    if os.getenv("GEMINI_MODEL"):
        c = [os.environ["GEMINI_MODEL"]] + [m for m in c if m != os.environ["GEMINI_MODEL"]]
    return c


def _load():
    try:
        return json.load(open(STATE))
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.llm:51", _qe)
        return {}


def ask(price: float, now=None) -> dict | None:
    """最新の見出しを読ませて、専門ごとの意見を返す。呼べない時は前回の結果 (1時間以内) か None"""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    now = now or pd.Timestamp.now(tz="UTC")
    st = _load()
    day = f"{now:%Y-%m-%d}"
    jh = (now + pd.Timedelta(hours=9)).hour
    every = 1500 if (jh >= 10 or jh < 2) else 3 * 3600 - 300      # 活動時間は30分ごと、時間外 (2〜10時) は3時間に1回
    if st.get("last") and time.time() - st.get("last_ts", 0) < every:
        return st.get("result")
    from . import gem
    if not gem.allowed("ニュース"):          # 無料枠の管理 (gem.py) で止められている
        return st.get("result") if time.time() - st.get("last_ts", 0) < 3 * 3600 else None
    if st.get("day") == day and st.get("count", 0) >= MAX_PER_DAY:
        return st.get("result") if time.time() - st.get("last_ts", 0) < 3 * 3600 else None
    items, seen = [], set()
    for q in QUERIES:
        for x in sp.headlines(query=q, hours=24)[:15]:
            if x["title"] not in seen:
                seen.add(x["title"]); items.append(x)
    items = sorted(items, key=lambda x: x["time"], reverse=True)[:60]
    if not items:
        return None
    lines = "\n".join(f"- {(x['time'] + pd.Timedelta(hours=9)):%m/%d %H:%M} {x['title']}" for x in items)
    prompt = (
        f"あなたは為替 (米ドル/円) の調査チームです。今は日本時間 {(now + pd.Timedelta(hours=9)):%Y-%m-%d %H:%M}、"
        f"ドル円は {price:.2f} 円です。以下は直近24時間のニュースの見出しです。\n{lines}\n\n"
        "次の6人の専門家それぞれの立場で、今後24時間のドル円への影響を判断してください: "
        + "、".join(ROLES) + "。\n"
        "bias は -1 (ドル円が下がりやすい=円高) 〜 +1 (上がりやすい=円安ドル高)、材料がなければ0。"
        "importance は 0〜1 (相場を大きく動かしうる度合い)。reason は日本語で40字以内、根拠にした見出しの内容を含める。"
        "「ドルか円か」は、最近の動きがドル側の理由 (米国の材料) か円側の理由 (日本の材料) かを reason に書き、bias はその材料の向き。"
        "「日本の政治・財政」は選挙・首相交代・財政拡大・財務大臣や財務官の発言を見る。"
        "加えて intervention_stage に、財務大臣・財務官の円安けん制の強さを 0〜4 の整数で入れる "
        "(0=発言なし, 1=注視している, 2=憂慮・行き過ぎ, 3=断固たる措置・あらゆる手段を排除しない, 4=介入の実施や確認)。"
        "news_time に、判断の根拠にした最も新しい見出しの時刻 (日本時間 MM/DD HH:MM) を入れる。"
        "見出しに無いことは推測しない。JSON だけを返す: "
        '{"roles": [{"role": "経済指標", "bias": 0.0, "importance": 0.0, "reason": ""}, ...], "summary": "全体のまとめ60字以内", '
        '"intervention_stage": 0, "news_time": "MM/DD HH:MM"}')
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}}
    res, model, errs, tokens = None, None, [], 0
    groq_tried = False
    try:   # 軽い処理 (見出しの読み取り・分類) は Groq を先に (2026-12-04 利用者の指示: 軽い処理は Groq、最終チェックは Gemini。config/ai.json)
        if "ニュース" in json.load(open(os.path.join(os.path.dirname(__file__), "..", "..", "config", "ai.json"))).get("light_first_groq", []):
            from . import groq as _gq
            groq_tried = True
            r0 = _gq.call("ニュースの読み取り", prompt)
            if isinstance(r0, dict) and r0.get("roles"):
                res, model = r0, "groq"
                gem.record("ニュース", "groq (先に)", "ok")
            elif r0 is not None:
                from .ai_review import log as _rv
                _rv("ニュースの読み取り", "groq", r0, kind="形が違う出力 (roles が無い)")
    except Exception as e:
        errs.append(f"Groq: {str(e)[:40]}")
    try:
        allm = _models() if res is None else []
        if allm:
            gem.set_models(len(allm), allm)
        cands = ([st["model"]] if st.get("model") in allm else []) + [m for m in allm if m != st.get("model")]
    except Exception as e:
        print("Gemini のモデル一覧を取れませんでした:", str(e)[:120])
        cands = [st["model"]] if st.get("model") else []
    cands = gem.usable(cands) if res is None else []
    busy = st.get("busy", {})
    cands = [m for m in cands if time.time() - busy.get(m, 0) > 3600] + [m for m in cands if time.time() - busy.get(m, 0) <= 3600]   # 1時間以内に混雑したモデルは後回し
    for m in cands[:3]:              # 無料枠が無い・使い切った・混雑したモデルは次の候補へ (1回の実行で3つまで)
        try:
            out = _get(f"{API}/{m}:generateContent", body)
            txt = out["candidates"][0]["content"]["parts"][0]["text"]
            try:
                res = json.loads(txt)
            except Exception:
                from .ai_review import log as _rv
                _rv("ニュース", m, txt)
                raise
            model = m
            tokens = out.get("usageMetadata", {}).get("totalTokenCount", 0)
            gem.record("ニュース", m, "ok", tokens=tokens)
            break
        except Exception as e:
            q = gem.learn(e, m)
            code = getattr(e, "code", None)
            gem.record("ニュース", m, "fail", code=f"429{q}" if q else str(code or type(e).__name__)[:20])
            if code == 404:
                gem.exhausted(m)
            if code in (500, 502, 503, 504) or "timed out" in str(e):
                # 2026-11-27 修正 (M016): 以前は混雑したらすぐやめていて、11/25〜26 は63回中0回しか読めていなかった。
                # 混雑はモデルごとなので次のモデルを試す (このモデルは今回の候補から外す)
                errs.append(f"{m.split('/')[-1]}: {code or 'timeout'}")
                busy = st.setdefault("busy", {}); busy[m] = time.time()
                continue
            if q == "day":
                gem.exhausted(m)
            errs.append(f"{m.split('/')[-1]}: {('429(' + q + ') ') if q else ''}{str(e)[:60]}")
    if res is None and not groq_tried:   # Gemini が使えない時は Groq で同じ読み取りをする (M016: ニュースの見張りが止まらないように)
        try:
            from . import groq
            r2 = groq.call("ニュースの読み取り", prompt)
            if isinstance(r2, dict) and r2.get("roles"):
                res, model = r2, "groq"
                gem.record("ニュース", "groq (予備)", "ok")
        except Exception as e:
            errs.append(f"Groq: {str(e)[:40]}")
    if res is None:   # 2026-12-13 利用者『予備に足す』: Gemini も Groq も読めなかった時だけ、同じ文を Gemma に読ませる (fxpred/org/gemma.py)
        try:
            from . import gemma
            r3 = gemma.backup("ニュースの読み取り", prompt)
            if isinstance(r3, dict) and r3.get("roles"):
                res, model = r3, "gemma (予備)"
        except Exception as e:
            errs.append(f"Gemma: {str(e)[:40]}")
    gem.note("ニュース", ok=res is not None, model=model, tokens=tokens,
             quota=res is None and not gem.usable(cands))
    if res is None:
        print("Gemini を呼べませんでした:", " / ".join(errs))
        st.update(last_ts=time.time() - 2400, model=None)    # 20分後にもう一度だけ試せるように
        os.makedirs(os.path.dirname(STATE) or ".", exist_ok=True)
        json.dump(st, open(STATE, "w"), ensure_ascii=False)
        return None
    res["model"] = model
    res["n_headlines"] = len(items)
    res["asked_at"] = f"{now:%Y-%m-%d %H:%M}"
    st = {"day": day, "count": (st.get("count", 0) if st.get("day") == day else 0) + 1, "last": f"{now:%Y-%m-%d %H:%M}",
          "last_ts": time.time(), "model": model, "result": res}
    os.makedirs(os.path.dirname(STATE) or ".", exist_ok=True)
    json.dump(st, open(STATE, "w"), ensure_ascii=False)
    return res


def opinions(price: float) -> list[dict]:
    res = ask(price)
    if not res:
        print("(AI情報) Gemini の結果なし" + ("" if os.getenv("GEMINI_API_KEY") else " (キー未設定)"))
        return []
    print(f"(AI情報) Gemini {res.get('model', '')} 見出し{res.get('n_headlines', 0)}本: {str(res.get('summary', ''))[:60]}")
    out = []
    for r in res.get("roles", []):
        if r.get("role") in ROLES:
            b = max(-1.0, min(1.0, float(r.get("bias", 0)))) * max(0.0, min(1.0, float(r.get("importance", 1))))
            out.append(dict(name=f"AI情報|{r['role']}", bias=b, reason=str(r.get("reason", ""))[:80]))
    if res.get("summary"):
        out.append(dict(name="AI情報|まとめ", bias=0.0, reason=str(res["summary"])[:100]))
    stg = res.get("intervention_stage")
    if isinstance(stg, (int, float)):
        out.append(dict(name="AI情報|介入けん制の段階", bias=0.0, stage=int(stg),
                        reason=["発言なし", "注視", "憂慮・行き過ぎ", "断固たる措置・あらゆる手段", "介入の実施・確認"][max(0, min(4, int(stg)))]))
    # 情報の鮮度: いつの情報にもとづく結論か (古い結果を使い回していないか)
    for o in out:
        o["as_of"] = res.get("asked_at", "")
    return out
