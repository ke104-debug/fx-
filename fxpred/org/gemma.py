"""今の Gemini のキー (GEMINI_API_KEY、支払い方法なしの Google のプロジェクト) で使える、まだ使っていなかった無料のモデルを呼ぶ (2026-12-13)。
利用者『ほかにもAI詰めないか。というか進めて呉れね』。新しい登録は要らない。tools/ai_probe.py の下見 (12/13) で呼べたのは
gemma-4-26b-a4b-it・gemma-4-31b-it・gemini-4-hydrogen (gemini-4-carbon と neon は無料枠が0、argon は新規不可)。
- Gemma は「考え」の部分を先に返すので、考えでない最後の部分を答えとして読む。JSON は ``` で囲まれることがあるので外して読む
- 呼んだ結果は journal/gemma_usage.csv に1回1行で残す (1日の上限はまだ分からないので、429 の中身から覚える)
- 送るのは相場の数字と公開の情報だけ (利用者の取引や個人の情報は送らない)。今は記録だけの試しと過去の場面の再現にだけ使う"""
import json
import os
import re
import time
import urllib.error
import urllib.request

API = "https://generativelanguage.googleapis.com/v1beta"
MODELS = ["gemma-4-26b-a4b-it", "gemma-4-31b-it", "gemini-4-hydrogen"]
LEDGER = os.path.join(os.path.dirname(__file__), "..", "..", "journal", "gemma_usage.csv")


class Quota(Exception):
    """429。kind は day (その日はもう呼ばない) か minute (少し待てばよい)"""
    def __init__(self, kind, msg):
        super().__init__(msg)
        self.kind = kind


def _log(job, model, outcome, code="", tokens=0, secs=0.0):
    try:
        new = not os.path.exists(LEDGER)
        with open(LEDGER, "a", encoding="utf-8") as f:
            if new:
                f.write("time_utc,job,model,outcome,code,tokens,secs\n")
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())},{job},{model},{outcome},{code},{int(tokens or 0)},{secs:.1f}\n")
    except Exception:
        pass


def parse(txt: str):
    t = txt.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    if not t.startswith("{"):
        a, b = t.find("{"), t.rfind("}")
        t = t[a:b + 1] if a >= 0 and b > a else t
    return json.loads(t)


def ask(model: str, prompt: str, job="試し", as_json=True, timeout=90, temperature=0.2, log=True):
    """1回たずねる。答え (JSON なら dict) を返す。429 は Quota、それ以外の失敗は例外のまま"""
    body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": temperature}}
    if as_json and not model.startswith("gemma"):     # Gemma は JSON モードで混雑 (503) が出やすかったので、文で返させて読む
        body["generationConfig"]["responseMimeType"] = "application/json"
    req = urllib.request.Request(f"{API}/models/{model}:generateContent", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    t0 = time.time()
    try:
        out = json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")
        if log:
            _log(job, model, "fail", e.code, secs=time.time() - t0)
        if e.code == 429:
            raise Quota("day" if "per day" in msg or "PerDay" in msg else "minute", msg[:300])
        raise RuntimeError(f"{e.code} {msg[:200]}")
    except Exception as e:
        if log:
            _log(job, model, "fail", type(e).__name__, secs=time.time() - t0)
        raise
    parts = out["candidates"][0]["content"]["parts"]
    ans = [p.get("text", "") for p in parts if not p.get("thought")]
    txt = ans[-1] if ans else ""
    if log:
        _log(job, model, "ok", tokens=out.get("usageMetadata", {}).get("totalTokenCount", 0), secs=time.time() - t0)
    return parse(txt) if as_json else txt.strip()
