"""Mistral AI が使えるかの確かめ (手動・1回だけ短く呼ぶ)。鍵は GitHub Secrets の MISTRAL_AI。鍵そのものは表示しない。
1) 使えるモデルの一覧  2) 小さいモデルに短い質問を1回 (JSON で答えるか)  3) 上限の情報 (応答の見出し)"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

KEY = os.getenv("MISTRAL_AI", "").strip()
BASE = "https://api.mistral.ai/v1"


def req(path, body=None):
    r = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                               headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json", "User-Agent": "fxpred"})
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=40) as f:
            return f.status, dict(f.headers), json.load(f), time.time() - t
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode()[:300], time.time() - t


if not KEY:
    print("NG: MISTRAL_AI が空です (Secrets の名前を確かめてください)")
    sys.exit(1)
print(f"鍵: あり ({len(KEY)}文字)")
st, h, js, sec = req("/models")
print(f"モデル一覧: {st} ({sec:.1f}秒)")
if st != 200:
    print(js)
    sys.exit(1)
names = sorted({m["id"] for m in js.get("data", [])})
print("使えるモデル:", ", ".join(names))
model = next((m for m in ("mistral-small-latest", "mistral-large-latest", "open-mistral-nemo") if m in names), names[0])
q = {"model": model, "temperature": 0.2, "max_tokens": 120, "response_format": {"type": "json_object"},
     "messages": [{"role": "user", "content": 'ドル円が金利差で動く理由を20字以内で。JSON だけ: {"why": "..."}'}]}
st, h, js, sec = req("/chat/completions", q)
print(f"質問 ({model}): {st} ({sec:.1f}秒)")
if st == 200:
    print("答え:", js["choices"][0]["message"]["content"][:200])
    print("使った量:", js.get("usage"))
else:
    print(js)
lim = {k: v for k, v in h.items() if "ratelimit" in k.lower() or "limit" in k.lower()}
print("上限の情報:", json.dumps(lim, ensure_ascii=False) if lim else "見出しに無し")
print("OK" if st == 200 else "NG")
sys.exit(0 if st == 200 else 1)
