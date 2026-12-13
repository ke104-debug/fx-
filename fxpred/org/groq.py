"""Groq (無料枠) を補助のAIとして使う。ルールや重みは変えない (意見を記録・通知に添えるだけ)。

期限: なし (2026-11-30 利用者の指示: 試用期間の期限は撤廃。利用者が停止を指示するまで使い続ける)。
1日の上限 (2026-12-01 利用者の指示): Groq の本当の上限 (モデルごとの1日の上限の合計) の8割を自由に使い、2割は緊急用に残す。
使う順番 (2026-11-30 利用者の指示):
 1. 急ぎの仕事 (URGENT): ニュース速報・Gemini の失敗時の肩代わり・合図ごとの反対意見など。自分の確保分を超えても、空いている枠からいつでも使える
 2. 既存の定期の仕事 (REGULAR): 相談役・監査の補助・点検の補助など。自分の確保分 (JOBS) まで
 3. 量の多い新しい仕事 (それ以外の仕事名): 1日の切り替わりの前 (UTC 21時〜24時) に、その日の残りの枠だけ。急ぎの仕事の確保分の残りには手を付けない。
    1分ごとの上限に引っかからないよう、呼ぶ間を BULK_GAP 秒あける
使用は仕事ごとに journal/groq_usage.csv に残し、週次の見直しで報告する
費用を出さない決まり:
- キー (GitHub の Secret `GROQ_API_KEY`) が無ければ何もしない。支払い方法を登録しない前提 (無料枠を超えたら失敗するだけ)
- Groq は返事のヘッダーに「今日の残りの回数・上限」を返すので、それを覚えて、残りが2割を切ったら呼ばない。仕事ごとにも1日の上限
- 「使いすぎ (429)」が返ったら、そのモデルはその日使わない
送るのは公開ニュースの見出し・会議のまとめ・合図の中身だけ (利用者の個人の情報や取引は送らない)。
仕事: 統括補佐AIのもう一人の意見 / 反対意見 / 全部隊の相談役 (毎時) / 監査の補助 / 検証部隊の補助 (週次)。Groq が使えない時は Gemini"""
import json
import os
import urllib.error
import urllib.request

import pandas as pd

API = "https://api.groq.com/openai/v1"
BUDGET = os.getenv("FX_GROQ_BUDGET", "state/groq_budget.json")
USAGE = os.path.join(os.path.dirname(__file__), "..", "..", "journal", "groq_usage.csv")
# 既存の仕事の確保分 (1日)。実際の使用に合わせて見直す (週次の見直しが journal/groq_usage.csv から提案する)
# 2026-11-30: 『調査』380→150 (実際は1日100前後)、『5分監視』300→0 (統廃合で休止中)
JOBS = {"ニュース速報": 200, "ニュースの読み取り": 80, "合図の検討": 30, "教訓": 30, "反対意見": 16, "統括補佐": 12,
        "相談役": 50, "監査の補助": 4, "点検の補助": 12, "検証の補助": 2, "夜の復習": 2, "仮説のまとめ": 1, "指標の報告": 10,
        "調査": 400, "ボスとの会話": 40, "5分監視": 0, "点検の全体の見直し": 250, "流れの見立て": 100, "論文の読み取り": 150, "作戦の提案": 15, "週末のまとめ": 15, "研究の点検": 4, "速報の確認": 150, "買い派売り派の議論": 30, "次の課題": 4}
URGENT = ("ニュース速報", "速報の確認", "ニュースの読み取り", "反対意見", "統括補佐", "合図の検討")
REGULAR = tuple(k for k in JOBS if k not in URGENT)
# モデルごとの1日の上限 (Groq が返事のヘッダーで知らせる値で上書きする。2026-12-01 に調べた値)
MODEL_LIMITS = {"openai/gpt-oss-120b": 1000, "qwen/qwen3.8-27b": 1000, "openai/gpt-oss-20b": 1000, "allam-2-7b": 7000}
FREE_SHARE = 0.8     # 利用者の指示: 8割は自由に使ってよい
DAY_CAP = int(sum(MODEL_LIMITS.values()) * FREE_SHARE)    # 起動時の目安。実際は _caps() でモデルの上限から計算
BULK_HOURS = (21, 22, 23)   # (旧) 量の多い仕事の時間帯。2026-12-01 からは下の『ならし』で一日中使う
EMERGENCY = 0        # (旧) 固定の緊急用の枠。2026-12-01 からは本当の上限の2割 (_caps)
# 量の多い仕事 (3) は、緊急用を除いた枠 (650回) を一日にならして使う: その時刻までに使ってよい量 = 650 × (経過した時間+1)/24。
# 日付が変わる前の3時間 (UTC 21〜24時) は、緊急用を50回まで減らして残りを使い切る
BULK_GAP = 3.0       # 量の多い仕事は、呼ぶ間を3秒あける (1分ごとの上限に引っかからないよう)


def retry_conf(who: str) -> dict:
    """429 のやり直しの設定 (config/ai.json)。値の確認は起動時に config_check が行う"""
    p = os.path.join(os.path.dirname(__file__), "..", "..", "config", "ai.json")
    c = json.load(open(p))["retry_429"][who]
    return {"max_retries": int(c["max_retries"]), "wait_s": float(c["wait_s"]), "max_wait_s": float(c["max_wait_s"])}


def _day():
    return f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}"


def _load():
    try:
        b = json.load(open(BUDGET))
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.groq:52", _qe)
        b = {}
    if b.get("day") != _day():
        b = {"day": _day(), "count": 0, "by": {}, "errors": 0, "exhausted": {}, "model": b.get("model"), "limits": {}}
    if not isinstance(b.get("exhausted"), dict):      # 以前の形式 (1分の上限でも1日止めていた) は捨てる
        b["exhausted"] = {}
    # 今日の回数は、リポジトリに残る記録 (journal/groq_usage.csv) からも数え、多い方を使う。
    # 2026-11-30: 5分監視はキャッシュに state/quick.json しか保存せず、ここの回数が毎回0に戻っていた (1日の上限が効いていなかった)
    try:
        if os.path.exists(USAGE):
            u = pd.read_csv(USAGE)
            u = u[(u.outcome == "ok") & (u.time_utc.astype(str).str[:10] == _day())]
            if len(u) > b["count"]:
                b["count"] = len(u)
            for j, n in u.job.value_counts().items():
                b["by"][j] = max(b["by"].get(j, 0), int(n))
    except Exception as e:
        print("Groq の使用の記録を読めない:", e)
    return b


def _resting(b) -> set:
    import time as _t
    return {m for m, until in b.get("exhausted", {}).items() if until > _t.time()}


SMALL_MODELS = ("allam-2-7b",)     # 2026-12-12 実験の仕事 (AIの研究室) が使ってよいモデル
MAX_CHARS = {"allam-2-7b": 2500}      # モデルごとに送れる文の長さの目安 (日本語の文字数)
# 2026-12-06 速報は正確さが命 (利用者): 速報の仕事は賢い順に固定し、小さいモデル (allam-2-7b) は使わない
# (それまでは直前に使ったモデルを先にしていたため、速報の約3割を 7B のモデルが読み、インドの金の記事なども通知していた)
SMART = ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b")
SMART_JOBS = ("ニュース速報", "速報の確認", "買い派売り派の議論", "次の課題")   # 2026-12-10 議論は3人分の長い JSON。allam-2-7b は毎回 400 で失敗していた
BULK = ("調査", "5分監視", "仮説のまとめ")    # 回数の多い仕事は速くて枠の大きい小さなモデルを先に


def _json_text(txt: str):
    """返事の文から JSON を読む。前後の説明や ```json の囲みが付いていても、最初の { から最後の } までを読む (読めなければ None)"""
    try:
        return json.loads(txt)
    except Exception:
        pass
    t = str(txt or "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[4:] if t.lower().startswith("json") else t
    a, z = t.find("{"), t.rfind("}")
    if 0 <= a < z:
        try:
            return json.loads(t[a:z + 1])
        except Exception:
            return None
    return None


def _limit_kind(body: str) -> str:
    """429 の理由の種類 (Groq の返事の文から)。1分あたり・1日あたり、回数・トークン (文の量) のどれに当たったかをログに残す"""
    b = (body or "").lower()
    for key, name in (("tokens per day", "1日の文の量"), ("tpd", "1日の文の量"), ("tokens per minute", "1分の文の量"), ("tpm", "1分の文の量"),
                      ("requests per day", "1日の回数"), ("rpd", "1日の回数"), ("requests per minute", "1分の回数"), ("rpm", "1分の回数")):
        if key in b:
            return name
    return ""


def _save(b):
    os.makedirs(os.path.dirname(BUDGET) or ".", exist_ok=True)
    json.dump(b, open(BUDGET, "w"), ensure_ascii=False)


def _req(path, body=None, timeout=60):
    req = urllib.request.Request(f"{API}/{path}", data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}",
                                          "User-Agent": "fxpred"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r), dict(r.headers)


def models() -> list[str]:
    """文章を作れるモデルを、大きい (賢い) 順に。GROQ_MODEL があれば先頭に"""
    d, _ = _req("models")
    ids = [m["id"] for m in d.get("data", []) if m.get("active", True)]
    bad = ("whisper", "tts", "guard", "playai", "embed", "vision", "distil", "orpheus", "prompt")
    ids = [m for m in ids if not any(b in m.lower() for b in bad)]
    size = lambda m: max([int(x[:-1]) for x in m.lower().replace("-", " ").replace("_", " ").replace("/", " ").split()
                          if x.endswith("b") and x[:-1].isdigit()] or [0])
    ids.sort(key=lambda m: -size(m))
    if os.getenv("GROQ_MODEL"):
        ids = [os.environ["GROQ_MODEL"]] + [m for m in ids if m != os.environ["GROQ_MODEL"]]
    return ids


def tier(job: str) -> int:
    return 1 if job in URGENT else 2 if job in REGULAR else 3


def _urgent_left(b) -> int:
    """急ぎの仕事の確保分のうち、今日まだ使っていない回数 (量の多い仕事が食わないように取っておく)"""
    return sum(max(JOBS[j] - b["by"].get(j, 0), 0) for j in URGENT)


def _limits(b) -> dict:
    """モデルごとの1日の上限 (Groq が知らせた値があればそれ)"""
    lim = dict(MODEL_LIMITS)
    for m, v in b.get("limits", {}).items():
        if v.get("limit"):
            lim[m] = int(v["limit"])
    return lim


def _caps(b) -> tuple[int, int]:
    """(自由に使える上限 = 本当の上限の8割, 本当の上限)"""
    tot = sum(_limits(b).values())
    return int(tot * FREE_SHARE), tot


def _model_used(b) -> dict:
    """今日のモデルごとの使用回数 (journal/groq_usage.csv から)"""
    try:
        u = pd.read_csv(USAGE)
        u = u[(u.outcome == "ok") & (u.time_utc.astype(str).str[:10] == _day())]
        return u.model.value_counts().to_dict()
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.groq:139", _qe)
        return {}


# 実験の仕事 (通知・売買に使わない)。利用者の指示『今のシステムに影響なく』: 本業の邪魔をしない
# (2026-12-02 M029: AI の研究室が1日400回を超えて呼び、大きいモデルの1日の量 (トークン) を使い切って、08時から『調査』『点検の見直し』が呼べなくなった)
EXPERIMENT = {"AIの研究室": 160}   # 2026-12-03: 研究室の呼び方を減らした後の1日の量 (約150回、大きいモデルは約90回)
EXPERIMENT["外れる理由の研究"] = 3   # 2026-12-13 利用者の依頼 (fxpred/ai_why.py、手動)。小さいモデルだけ・1日3回まで


def allowed(job: str) -> bool:
    if not os.getenv("GROQ_API_KEY"):
        return False
    b = _load()
    if job in EXPERIMENT:
        if b["by"].get(job, 0) >= EXPERIMENT[job]:
            return False
        if _resting(b):              # どれかのモデルが断られて休んでいる (量が足りなくなっている) 間は、実験は譲る
            return False
    free, total = _caps(b)
    t = tier(job)
    if t == 1:                       # 急ぎの仕事は緊急用の2割も使える
        return b["count"] < total * 0.98
    if b["count"] >= free:           # それ以外は8割まで (2割は緊急用に残す)
        return False
    if t == 2 and b["by"].get(job, 0) >= JOBS.get(job, 0):
        return False
    if t == 3:                       # 量の多い仕事は、8割を一日にならして使う (朝に使い切らない)
        now = pd.Timestamp.now(tz="UTC")
        pace = free * min(1.0, (now.hour + now.minute / 60 + 1) / 24)
        if now.hour in BULK_HOURS:
            pace = free
        if b["count"] >= pace:
            return False
    return True


def spent() -> bool:
    """Groq の今日の枠を使い切ったか (自由に使える8割に届いた、または上限の分かっているモデルが全部断られて休んでいる)。
    2026-12-13 利用者『予備に足す』: Gemma の予備 (gemma.backup) を使ってよいかの判断。ならし (量の多い仕事の時間ごとの割り当て) で止まっているだけの時は使わない"""
    if not os.getenv("GROQ_API_KEY"):
        return True
    b = _load()
    free, _ = _caps(b)
    if b["count"] >= free:
        return True
    lim = set(_limits(b))
    return bool(lim) and lim <= _resting(b)


def status() -> str:
    b = _load()
    lim = b.get("limits", {}).get(b.get("model") or "", {})
    left = f"残り {lim.get('remaining')}/{lim.get('limit')}回" if lim.get("limit") else "残り不明"
    return (f"Groq 今日 {b['count']}回 ({(b.get('model') or '-').split('/')[-1]} {left}・失敗 {b.get('errors', 0)}回"
            + f"・自由に使える上限 {_caps(b)[0]}回 / 本当の上限 {_caps(b)[1]}回)")


TOKENS = os.path.join(os.path.dirname(__file__), "..", "..", "journal", "groq_tokens.csv")


def _log_tokens(job: str, model: str, out) -> None:
    """2026-12-12 (利用者『スペックに影響がないなら、いいよ』): 1回ごとに使った文の量 (トークン) を残す。
    Groq の無料枠で先に尽きるのは回数ではなく1日の文の量だった。次に配分を決める時、推定ではなく実際の数字で決めるため"""
    try:
        u = (out or {}).get("usage") or {}
        if not u:
            return
        new = not os.path.exists(TOKENS)
        os.makedirs(os.path.dirname(TOKENS), exist_ok=True)
        with open(TOKENS, "a") as f:
            if new:
                f.write("time_utc,job,model,prompt_tokens,completion_tokens,total_tokens\n")
            f.write(f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M},{job},{model.replace(',', ' ')},"
                    f"{u.get('prompt_tokens', '')},{u.get('completion_tokens', '')},{u.get('total_tokens', '')}\n")
    except Exception as e:
        print("Groq の文の量の記録に失敗:", e)


def _log(job: str, model: str, outcome: str, remaining=""):
    """仕事ごとの使用の記録 (週次の見直しで800回の使い道を報告する)"""
    try:
        new = not os.path.exists(USAGE)
        os.makedirs(os.path.dirname(USAGE), exist_ok=True)
        with open(USAGE, "a") as f:
            if new:
                f.write("time_utc,job,tier,model,outcome,remaining\n")
            f.write(f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M},{job},{tier(job)},{model.replace(',', ' ')},{outcome},{remaining}\n")
    except Exception as e:
        print("Groq の使用の記録に失敗:", e)


def call(job: str, prompt: str, as_json=True, prefer: str | None = None) -> dict | str | None:
    if not allowed(job):
        return None
    if tier(job) == 3:          # 量の多い仕事は間をあける
        import time as _t
        b0 = _load()
        gap = _t.time() - b0.get("last_bulk", 0)
        if gap < BULK_GAP:
            _t.sleep(BULK_GAP - gap)
    b = _load()
    try:
        ms = models()
    except Exception as e:
        print("Groq のモデル一覧を取れませんでした:", str(e)[:100])
        ms = [b["model"]] if b.get("model") else []
    # モデルの選び方 (2026-12-01): 各モデルの1日の上限の8割 (急ぎは98%) を超えたモデルは使わない。
    # 量の多い仕事は残りの多いモデルから (言語は気にしない: 利用者の指示)。それ以外は賢い順 (最後に使ったモデルを先に)
    lim, used = _limits(b), _model_used(b)
    share = 0.98 if tier(job) == 1 else FREE_SHARE
    ms = [m for m in ms if used.get(m, 0) < lim.get(m, 1000) * share]
    if job in EXPERIMENT:
        # 2026-12-12 (利用者『スペックに影響がないなら、いいよ』): 実験の仕事は小さいモデル (allam-2-7b) だけ。
        # 大きい3つのモデルは1日の文の量 (トークン) の上限で本業 (調査・議論・ニュース・点検) が断られていた。小さいモデルが使えなくても大きいモデルへは回さない
        ms = [m for m in ms if m in SMALL_MODELS]
    elif tier(job) == 3 or job in BULK:
        ms.sort(key=lambda m: -(lim.get(m, 1000) - used.get(m, 0)))
        if os.getenv("GROQ_MODEL") in ms:          # モデルを指定した呼び出し (AI の研究室のモデル比べ) はそれを先に
            ms.remove(os.environ["GROQ_MODEL"]); ms.insert(0, os.environ["GROQ_MODEL"])
    elif job in SMART_JOBS:
        ms = [m for m in SMART if m in ms] or [m for m in ms if m != "allam-2-7b"]      # モデルの名前が変わった時も小さいモデルは使わない
    else:
        ms = ([b["model"]] if b.get("model") in ms else []) + ms
    if prefer in ms:            # 2026-12-06 速報の確認: 2つの別のモデルに同じことを聞く
        ms.remove(prefer); ms.insert(0, prefer)
    import time as _t0
    rest = {m: u - _t0.time() for m, u in b.get("exhausted", {}).items() if u > _t0.time()}
    skipped = [f"{m.split('/')[-1]} 休み中 残り{rest[m]:.0f}秒" for m in dict.fromkeys(ms) if m in rest]
    ms = [m for m in ms if m not in _resting(b)]
    # 2026-12-02: allam-2-7b は扱える長さが短く (約4千トークン)、長い文は毎回 400 で断られていた → 長い文は送らない
    skipped += [f"{m.split('/')[-1]} 文が長すぎる" for m in dict.fromkeys(ms) if len(prompt) > MAX_CHARS.get(m, 10 ** 9)]
    ms = [m for m in ms if len(prompt) <= MAX_CHARS.get(m, 10 ** 9)]
    errs = []
    rc = retry_conf("groq")
    import time as _t
    for m in list(dict.fromkeys(ms))[:3]:
        body = {"model": m, "temperature": 0.2, "messages": [{"role": "user", "content": prompt}]}
        if as_json:
            body["response_format"] = {"type": "json_object"}
        for attempt in range(1 + rc["max_retries"]):
            try:
                out, hd = _req("chat/completions", body)
            except urllib.error.HTTPError as e:
                try:
                    ebody = e.read().decode("utf-8", "replace")
                except Exception:
                    ebody = ""
                if e.code == 429:
                    why429 = ebody[:300]
                    kind = _limit_kind(ebody)
                    kind = f"{kind}・" if kind else ""
                    if "too large" in why429.lower() or "reduce your message size" in why429.lower():
                        # 2026-12-10: 1回の文が1分あたりの上限 (TPM) より長いと 429 になる。これを『使いすぎ』と同じに扱って
                        # モデルを最長15分休ませていたため、ほかの仕事 (調査・議論・ニュース) まで『モデルなし』で止まっていた。
                        # → 長すぎる時はモデルを休ませず、次のモデルへ (文を短くするのは呼ぶ側の仕事)
                        errs.append(f"{m}: 429 (文が長すぎる・休ませない)")
                        break
                    # 1日の回数を使い切った時だけその日は休む。1分あたりの上限なら、設定 (config/ai.json retry_429.groq) の回数・間隔で
                    # 同じモデルをやり直し、それでもだめなら言われた秒数 (または2分) だけ休む
                    left = e.headers.get("x-ratelimit-remaining-requests")
                    retry = e.headers.get("retry-after")
                    daily = left is not None and str(left).strip() == "0"
                    ra = float(retry) if retry else rc["wait_s"]
                    if not daily and attempt < rc["max_retries"] and ra <= rc["max_wait_s"]:
                        errs.append(f"{m}: 429 ({kind}{ra:.0f}秒待ってやり直し)")
                        _t.sleep(ra)
                        continue
                    wait = 24 * 3600 if daily else min(float(retry) if retry else 120, 900)
                    b = _load()
                    b["exhausted"][m] = _t.time() + wait
                    _save(b)
                    errs.append(f"{m}: 429 ({kind}{'1日の上限' if daily else f'{wait:.0f}秒休む'})")
                    break
                if e.code == 400 and as_json and ("json_validate_failed" in ebody or "Failed to generate JSON" in ebody
                                                  or "Failed to validate JSON" in ebody):
                    # 2026-12-12 点検『実行ログのエラー』: JSON だけを返す指定 (response_format) で、モデルの出した JSON を Groq が受け付けず 400 になっていた
                    # (調査・議論・見出しの分類で1日 約20回)。① Groq が返す途中の出力 (failed_generation) が読めればそれを使う
                    # ② 読めなければ同じモデルに JSON の指定なしで1回だけ聞き直し、返事の文から JSON を読む。中身の決まり・使い道は変えない
                    try:
                        fg = json.loads(ebody).get("error", {}).get("failed_generation") or ""
                    except Exception:
                        fg = ""
                    got = _json_text(fg) if fg else None
                    if isinstance(got, (dict, list)):
                        b = _load()
                        b["count"] += 1
                        b["by"][job] = b["by"].get(job, 0) + 1
                        _save(b)
                        _log(job, m, "ok")
                        return got
                    if "response_format" in body and not body.get("_retried_plain"):
                        body = {k: v for k, v in body.items() if k != "response_format"}
                        body["messages"] = [{"role": "user", "content": prompt + "\n\n(JSON だけを返す。前後に説明や ``` を付けない)"}]
                        errs.append(f"{m}: 400 (JSON の形で断られた・指定なしで聞き直し)")
                        body["_retried_plain"] = True
                        try:
                            out, hd = _req("chat/completions", {k: v for k, v in body.items() if not k.startswith("_")})
                        except Exception as e2:
                            errs.append(f"{m}: 聞き直しも失敗 {str(e2)[:60]}")
                            break
                        txt = out["choices"][0]["message"]["content"]
                        _log_tokens(job, m, out)
                        got = _json_text(txt)
                        b = _load()
                        b["count"] += 1
                        b["by"][job] = b["by"].get(job, 0) + 1
                        _save(b)
                        _log(job, m, "ok" if got is not None else "fail")
                        if got is not None:
                            return got
                        from .ai_review import log as _rv
                        _rv(job, m, txt)
                        errs.append(f"{m}: 聞き直しの出力も読めない (REVIEW)")
                        break
                # 断られた理由 (400 など) をログに残す。原因を調べられるように (鍵などは含まれない)
                why = ebody[:120].replace("\n", " ")
                errs.append(f"{m}: {e.code} {why}".strip())
                break
            except Exception as e:
                errs.append(f"{m}: {str(e)[:60]}")
                break
            txt = out["choices"][0]["message"]["content"]
            _log_tokens(job, m, out)
            b = _load()
            b["count"] += 1
            b["by"][job] = b["by"].get(job, 0) + 1
            if job not in BULK:
                b["model"] = m
            if tier(job) == 3:
                b["last_bulk"] = _t.time()
            try:   # 返事のヘッダーから、今日の残りの回数と上限を覚える
                b.setdefault("limits", {})[m] = {"limit": int(hd.get("x-ratelimit-limit-requests") or hd.get("X-Ratelimit-Limit-Requests")),
                                                 "remaining": int(hd.get("x-ratelimit-remaining-requests") or hd.get("X-Ratelimit-Remaining-Requests"))}
            except Exception as _qe:
                __import__("fxpred.quiet", fromlist=["note"]).note("org.groq:234", _qe)
            _save(b)
            _log(job, m, "ok", b.get("limits", {}).get(m, {}).get("remaining", ""))   # Groq が返す、そのモデルの今日の残り
            if not as_json:
                return txt.strip()
            got = _json_text(txt)      # 2026-12-12: 前後に説明や ``` が付いた JSON も読む
            if got is not None:
                return got
            # 読めない出力は飛ばさず REVIEW に残し、次のモデルへ (2026-12-04 利用者の指示)
            from .ai_review import log as _rv
            _rv(job, m, txt)
            errs.append(f"{m}: 読めない出力 (REVIEW)")
            break
    b = _load()
    b["errors"] = b.get("errors", 0) + 1
    _save(b)
    _log(job, "-", "fail")
    # 2026-12-12: 『モデルなし』だけでは原因が分からなかった → 使えなかった理由 (休み中の残り秒数・文の長さ) を書く
    print(f"Groq ({job}) を呼べませんでした:", " / ".join(errs) or ("モデルなし" + (f" ({' / '.join(skipped[:4])})" if skipped else "")))
    return None


def ask(job: str, prompt: str, as_json=True):
    """Groq を先に使い、だめなら Gemini (無料枠の分担)"""
    r = call(job, prompt, as_json)
    if r is not None:
        return r, "Groq"
    from . import gem
    return gem.call(job, prompt, as_json), "Gemini"


def usage_report(days: int = 7) -> list[str]:
    """週次の見直し: 直近 days 日で、1日800回の枠をどの仕事にどれだけ使ったか。確保分の見直しの提案つき"""
    if not os.path.exists(USAGE):
        return ["Groq の使い道: まだ記録なし"]
    d = pd.read_csv(USAGE)
    d["t"] = pd.to_datetime(d.time_utc, utc=True)
    d = d[d.t >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)]
    if d.empty:
        return ["Groq の使い道: 直近の記録なし"]
    d["day"] = d.t.dt.strftime("%Y-%m-%d")
    ok = d[d.outcome == "ok"]
    nday = max(d.day.nunique(), 1)
    per = ok.groupby(ok.job).size().sort_values(ascending=False)
    daily_peak = ok.groupby(["job", "day"]).size().groupby("job").max()
    tot = ok.groupby("day").size()
    free, total = _caps(_load())
    out = [f"Groq の使い道 (直近{days}日・{nday}日分): 1日平均 {len(ok) / nday:.0f}回 / 自由に使える上限 {free}回 (本当の上限 {total}回の8割。2割は緊急用)・最多の日 {tot.max()}回、失敗 {int((d.outcome != 'ok').sum())}回"]
    out.append("・モデル別 (1日平均): " + " / ".join(f"{m.split('/')[-1]} {n / nday:.0f}回" for m, n in ok.model.value_counts().items()))
    if "remaining" in d and pd.to_numeric(d.remaining, errors="coerce").notna().any():
        out.append(f"・Groq が返した今日の残り (最後の記録): {int(pd.to_numeric(d.remaining, errors='coerce').dropna().iat[-1])}回")
    try:   # 2026-12-12 仕事ごとの文の量 (トークン)。無料枠で先に尽きるのは1日の文の量
        if os.path.exists(TOKENS):
            k = pd.read_csv(TOKENS)
            k["t"] = pd.to_datetime(k.time_utc, utc=True)
            k = k[k.t >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)]
            k["total_tokens"] = pd.to_numeric(k.total_tokens, errors="coerce")
            if not k.empty:
                kd = max(k.t.dt.strftime("%Y-%m-%d").nunique(), 1)
                big = k[~k.model.isin(SMALL_MODELS)]
                out.append("・大きいモデルの文の量 (1日平均・トークン): " + " / ".join(
                    f"{j} {n / kd / 1000:.0f}千" for j, n in big.groupby("job").total_tokens.sum().sort_values(ascending=False).head(8).items()))
    except Exception as e:
        print("Groq の文の量の集計のエラー:", e)
    names = {1: "急ぎ", 2: "定期", 3: "量の多い新しい仕事"}
    for job, n in per.items():
        cap = JOBS.get(job)
        peak = int(daily_peak.get(job, 0))
        sug = int(round(peak * 1.2 + 1))
        note = "" if cap is None else (f"・確保 {cap}回 → 提案 {sug}回" if abs(sug - cap) >= max(5, 0.3 * cap) else f"・確保 {cap}回")
        out.append(f"・{job} ({names[tier(job)]}): 1日平均 {n / nday:.0f}回 (枠の {n / nday / free:.0%})・最多の日 {peak}回{note}")
    return out
