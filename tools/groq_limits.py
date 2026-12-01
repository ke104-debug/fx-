"""Groq の使えるモデルと、モデルごとの1日・1分の上限を調べる (利用者の質問 2026-12-01)。各モデルに1回だけ短く呼ぶ"""
import json, os, sys, urllib.request, urllib.error
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fxpred.org import groq
ms = groq.models()
print(f"文章を作れるモデル: {len(ms)}種類")
for m in ms:
    body = {"model": m, "messages": [{"role": "user", "content": "1"}], "max_tokens": 1}
    try:
        out, hd = groq._req("chat/completions", body, timeout=30)
        h = {k.lower(): v for k, v in hd.items()}
        print(f"{m}: 1日の上限 {h.get('x-ratelimit-limit-requests')}回 (残り {h.get('x-ratelimit-remaining-requests')}) / 1分のトークン上限 {h.get('x-ratelimit-limit-tokens')}")
    except urllib.error.HTTPError as e:
        print(f"{m}: 呼べない ({e.code})")
    except Exception as e:
        print(f"{m}: 呼べない ({str(e)[:60]})")
