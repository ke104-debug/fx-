"""新しい無料AIの下見 (2026-12-13 利用者『ほかにもAI詰めないか。というか進めて呉れね』)。記録は保存しない・通知しない。
今の GEMINI_API_KEY (支払い方法なしの Google のプロジェクト) で、まだ使っていない Gemma のモデルが呼べるか、
速さ・JSON で返せるか・1日の上限 (429 の中身) を1回ずつ確かめる。送るのは決まった短い文だけ (相場や利用者の情報は送らない)。
キーは画面に出さない。使い方: PYTHONPATH=. python tools/ai_probe.py"""
import json
import os
import time
import urllib.error
import urllib.request

API = "https://generativelanguage.googleapis.com/v1beta"
Q = ('ドル円が30分で+8pips上がり、直近60分の高値を更新した。30分後の向きを JSON だけで答える: '
     '{"向き30分": -1〜1, "確かさ": 0〜1, "理由": "20字以内"}')


def _req(url, body=None):
    r = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                               headers={"Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    return json.load(urllib.request.urlopen(r, timeout=60))


def main():
    if not os.getenv("GEMINI_API_KEY"):
        print("GEMINI_API_KEY なし"); return
    ms = _req(f"{API}/models?pageSize=200").get("models", [])
    names = [m["name"] for m in ms if "generateContent" in m.get("supportedGenerationMethods", [])]
    print(f"generateContent が使えるモデル {len(names)}個")
    for m in ms:
        if "generateContent" in m.get("supportedGenerationMethods", []):
            print(f"  {m['name']}  入力上限 {m.get('inputTokenLimit')}  出力上限 {m.get('outputTokenLimit')}")
    gem = [n for n in names if "gemma" in n]
    print(f"\nGemma の候補 {len(gem)}個: {gem}")
    for m in gem:
        for js in (True, False):
            body = {"contents": [{"parts": [{"text": Q}]}], "generationConfig": {"temperature": 0.2, **({"responseMimeType": "application/json"} if js else {})}}
            t = time.time()
            try:
                out = _req(f"{API}/{m}:generateContent", body)
                txt = out["candidates"][0]["content"]["parts"][0]["text"]
                print(f"[ok] {m} JSONモード={js} {time.time() - t:.1f}秒 tokens={out.get('usageMetadata', {}).get('totalTokenCount')} 答え: {txt.strip()[:160]!r}")
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")
                print(f"[NG] {m} JSONモード={js} {e.code} {time.time() - t:.1f}秒 {msg[:600]}")
            except Exception as e:
                print(f"[NG] {m} JSONモード={js} {type(e).__name__} {str(e)[:200]}")
            time.sleep(2)
        time.sleep(2)


if __name__ == "__main__":
    main()
