"""今の Gemini のキー (GEMINI_API_KEY、支払い方法なしの Google のプロジェクト) で使える、まだ使っていなかった無料のモデルを呼ぶ (2026-12-13)。
利用者『ほかにもAI詰めないか。というか進めて呉れね』。新しい登録は要らない。tools/ai_probe.py の下見 (12/13) で呼べたのは
gemma-4-26b-a4b-it・gemma-4-31b-it・gemini-4-hydrogen (gemini-4-carbon と neon は無料枠が0、argon は新規不可)。
- Gemma は「考え」の部分を先に返すので、考えでない最後の部分を答えとして読む。JSON は ``` で囲まれることがあるので外して読む
- 呼んだ結果は journal/gemma_usage.csv に1回1行で残す (1日の上限はまだ分からないので、429 の中身から覚える)
- 送るのは相場の数字と公開の情報だけ (利用者の取引や個人の情報は送らない)
- 30分の見立ては過去の場面で不合格 (reports/ai_replay.md、勢いの後追い) なので使わない。
- 2026-12-13 利用者『予備に足す』: Gemini と Groq の枠を使い切った時だけ、読み取りの仕事 (BACKUP_JOBS) の予備として backup() で呼ぶ。
  答えの形は Gemini・Groq と同じなので、売買のルールや通知の作りは変わらない。予備が動いた回は journal/gemma_usage.csv に job が「〜 (予備)」で残る"""
import json
import os
import re
import time
import urllib.error
import urllib.request

API = "https://generativelanguage.googleapis.com/v1beta"
MODELS = ["gemma-4-26b-a4b-it", "gemma-4-31b-it", "gemini-4-hydrogen"]
LEDGER = os.path.join(os.path.dirname(__file__), "..", "..", "journal", "gemma_usage.csv")


BACKUP_JOBS = ("ニュースの読み取り", "見出しの分類", "調査")   # 読み取りの仕事だけ。売買の判断・合図・速報の通知を決める仕事には使わない
BACKUP_ORDER = ["gemma-4-26b-a4b-it", "gemma-4-31b-it"]       # 26b の方が速い (12/13 の下見で15秒前後、31b は20〜40秒)
STATE = os.getenv("FX_GEMMA_STATE", "state/gemma.json")
DAY_CAP = int(os.getenv("GEMMA_DAY_CAP", "300"))               # 1日の上限はまだ分からないので、予備は1日300回まで
PER_RUN = int(os.getenv("GEMMA_PER_RUN", "3"))                 # 応答が遅いので、1回の実行で3回まで (5分監視・毎時の分析を遅らせない)
_run = {"n": 0}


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


def _st() -> dict:
    try:
        b = json.load(open(STATE))
    except Exception:
        b = {}
    day = time.strftime("%Y-%m-%d", time.gmtime())
    if b.get("day") != day:
        b = {"day": day, "count": 0, "rest": {k: v for k, v in b.get("rest", {}).items() if v > time.time()}}
    return b


def _save_st(b):
    try:
        os.makedirs(os.path.dirname(STATE) or ".", exist_ok=True)
        json.dump(b, open(STATE, "w"), ensure_ascii=False)
    except Exception:
        pass


def backup(job: str, prompt: str, as_json=True):
    """Gemini と Groq の両方が使えなかった時の予備。決めた読み取りの仕事だけ。呼べなければ None"""
    if job not in BACKUP_JOBS or not os.getenv("GEMINI_API_KEY") or os.getenv("GEMMA_BACKUP", "1") == "0":
        return None
    b = _st()
    if b["count"] >= DAY_CAP or _run["n"] >= PER_RUN:
        print(f"Gemma の予備 ({job}) は今回の上限で見送り (今日 {b['count']}/{DAY_CAP}回)")
        return None
    for m in BACKUP_ORDER:
        if b["rest"].get(m, 0) > time.time():
            continue
        _run["n"] += 1
        try:
            r = ask(m, prompt, job=f"{job} (予備)", as_json=as_json, timeout=60)
            b["count"] += 1
            _save_st(b)
            print(f"Gemma の予備で {job} を読めた ({m}、今日 {b['count']}回目)")
            return r
        except Quota as e:
            b["rest"][m] = time.time() + (6 * 3600 if e.kind == "day" else 120)
            print(f"Gemma の予備 {m}: 429 ({e.kind})")
        except Exception as e:
            print(f"Gemma の予備 {m}: {str(e)[:80]}")
        if _run["n"] >= PER_RUN:
            break
    _save_st(b)
    return None


def report(days: int = 7) -> list[str]:
    """予備が動いたかの確かめ: python -m fxpred.org.gemma"""
    try:
        import pandas as pd
        d = pd.read_csv(LEDGER)
    except Exception:
        return ["Gemma の予備: まだ一度も動いていない (journal/gemma_usage.csv なし)"]
    d = d[d.job.astype(str).str.endswith("(予備)")]
    d = d[pd.to_datetime(d.time_utc, utc=True) >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)]
    if d.empty:
        return [f"Gemma の予備: 直近{days}日は動いていない (Gemini と Groq で足りていた)"]
    g = d.groupby([d.time_utc.astype(str).str[:10], "job", "outcome"]).size().unstack(fill_value=0)
    return [f"Gemma の予備: 直近{days}日の回数 (日付・仕事ごと)", g.to_string()]


if __name__ == "__main__":
    print("\n".join(report()))
