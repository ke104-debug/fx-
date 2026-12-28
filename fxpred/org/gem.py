"""Gemini (無料枠) を、ニュース以外の仕事にも使うための共通の呼び出しと「無料枠の残りの管理」。

無料枠の管理 (state/gemini_budget.json):
- 1日の上限 DAILY_CAP 回 (Google の無料枠の1日の区切りは米国太平洋時間の0時 ≒ 日本時間17時)。Google から上限の数字が返ってきたらそれを覚えて使う
- 普段の仕事は上限の NORMAL_SHARE (7割) まで。残り3割は緊急用 (急変の原因・重要指標の結果) にとっておき、普段の分を使い切っても緊急時だけは動ける
- 仕事ごとにも上限を置き、残りが減ったら優先度の低い仕事から止める
- 回数に加えて、送った文字の量 (トークン) も数える。Google から「使いすぎ (429)」が返ったら、その日はもう呼ばない
- どのモデルが使えたかを覚えておく。支払い方法は登録していないので、無料枠を超えても失敗するだけで請求は起きない
送るのは公開ニュースの見出し・指標の名前・相場の数字・会議のまとめだけ (利用者の取引や個人の情報は送らない)。"""
import json
import os
import time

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

BUDGET = os.getenv("FX_GEMINI_BUDGET", "state/gemini_budget.json")
DAILY_CAP = int(os.getenv("GEMINI_DAILY_CAP", "200"))   # Google の上限が分からない間の想定
NORMAL_SHARE = 0.7
# 仕事ごとの1日の上限と優先度 (小さいほど優先)。上限に近づくと優先度の低いものから止める
JOBS = {"急変の原因": (8, 0), "統括補佐": (12, 1), "指標の結果": (16, 1), "ニュース": (30, 2), "朝の見立て": (2, 2), "監査の補助": (4, 2),
        "相談役": (10, 3), "反省": (2, 2), "反対意見": (16, 3), "週次の振り返り": (2, 3),
        "15分の見立て": (96, 3), "相談役G": (12, 3), "調査の確認": (24, 3),
        "夜の復習": (2, 1), "仮説のまとめ": (1, 3), "指標の報告": (10, 1), "合図の最終確認": (30, 1), "作戦の提案": (15, 3), "週末のまとめ": (15, 3), "研究の点検": (4, 3), "次の課題": (4, 3), "速報の確認": (20, 1),
        "点検の全体の見直し": (12, 1),
        "30分の見立ての試し": (16, 3)}   # 2026-12-13 利用者『結論が寄りすぎ問題は解決しないとな』: 会議の向きを渡さない見立ての試し (記録だけ・一番低い優先度)   # 2026-12-10 利用者『AI 全体の見直しは問題が起こらないように』: Groq が休んでいる時の受け皿として優先度を上げる


LEDGER = os.path.join(os.path.dirname(__file__), "..", "..", "journal", "gemini_usage.csv")
DEFAULT_RPD = 20     # Google が上限を返す前の、1モデル1日の想定 (2026-11 に実際に返ってきた値)


def record(job: str, model: str, outcome: str, code="", tokens=0):
    """Gemini への呼び出しを1回ずつ台帳 (journal/gemini_usage.csv) に残す。
    Google は残り回数を教えてくれないので、5分監視・毎時の分析のどちらから呼んでも、ここで数える (リポジトリに保存されるので両方で共有)"""
    try:
        now = pd.Timestamp.now(tz="UTC")
        row = {"time_utc": f"{now:%Y-%m-%d %H:%M:%S}", "pt_day": _day(now), "job": job, "model": (model or "").split("/")[-1],
               "outcome": outcome, "code": code, "tokens": int(tokens or 0)}
        _append(LEDGER, pd.DataFrame([row]))
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.gem:49", _qe)
        pass


def ledger_today() -> pd.DataFrame:
    try:
        d = pd.read_csv(LEDGER)
        return d[d.pt_day.astype(str) == _day()]
    except Exception:
        return pd.DataFrame(columns=["job", "model", "outcome", "code", "tokens"])


def model_limits() -> dict:
    try:
        return json.load(open(BUDGET)).get("model_rpd", {})
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.gem:64", _qe)
        return {}


def usage() -> dict:
    """今日 (Google の1日の区切り = 米国太平洋時間) のモデル別の使用回数・上限・残り"""
    d = ledger_today()
    ok = d[d.outcome == "ok"]
    lims = model_limits()
    b = _load()
    try:
        names = [m.split("/")[-1] for m in json.load(open(BUDGET)).get("model_names", [])]
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.gem:76", _qe)
        names = []
    names = list(dict.fromkeys(names + list(ok.model.unique())))
    ex = {m.split("/")[-1] for m in b.get("exhausted", [])}
    per = {}
    for m in names:
        lim = int(lims.get(m, b.get("learned_rpd") or DEFAULT_RPD))
        used = int((ok.model == m).sum())
        per[m] = {"used": used, "limit": lim, "left": 0 if m in ex else max(lim - used, 0)}
    return {"ok": len(ok), "fail": int((d.outcome != "ok").sum()), "tokens": int(d.tokens.sum()) if len(d) else 0,
            "left": sum(v["left"] for v in per.values()), "limit": sum(v["limit"] for v in per.values()), "per": per,
            "by_job": ok.job.value_counts().to_dict()}


def _day(now=None):
    now = now or pd.Timestamp.now(tz="UTC")
    return f"{(now.tz_convert('America/Los_Angeles')):%Y-%m-%d}"


def _load():
    try:
        b = json.load(open(BUDGET))
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.gem:98", _qe)
        b = {}
    if b.get("day") != _day():
        b = {"day": _day(), "count": 0, "by": {}, "blocked": False, "model": b.get("model"),
             "learned_rpd": b.get("learned_rpd"), "n_models": b.get("n_models", 1), "exhausted": []}
    return b


def _save(b):
    os.makedirs(os.path.dirname(BUDGET) or ".", exist_ok=True)
    json.dump(b, open(BUDGET, "w"), ensure_ascii=False)


def limit() -> int:
    """1日の上限 = 使えるモデルごとの上限の合計 (Google が返した数字、無ければ1モデル20回)"""
    try:
        u = usage()
        if u["per"]:
            return u["limit"]
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.gem:117", _qe)
        pass
    return DAILY_CAP


def usable(cands: list[str]) -> list[str]:
    """今日の枠を使い切ったモデルを外す"""
    ex = set(_load().get("exhausted", []))
    return [m for m in cands if m not in ex]


def exhausted(model: str):
    b = _load()
    b.setdefault("exhausted", [])
    if model and model not in b["exhausted"]:
        b["exhausted"].append(model)
    _save(b)


def set_models(n, names=None):
    b = _load()
    b["n_models"] = n
    if names:
        b["model_names"] = list(names)
    _save(b)


def allowed(job: str) -> bool:
    if not os.getenv("GEMINI_API_KEY"):
        return False
    b = _load()
    cap, pri = JOBS.get(job, (5, 3))
    if b.get("blocked"):
        # 上限に達した後も、急変の原因だけは1時間に1回は試す (別のモデルの枠が残っていることがある。失敗しても請求は起きない)
        if pri == 0 and time.time() - b.get("emergency_try", 0) > 3600:
            b["emergency_try"] = time.time()
            _save(b)
            return True
        return False
    if b["by"].get(job, 0) >= cap:
        return False
    lim = limit()
    normal = int(lim * NORMAL_SHARE)
    try:
        b["count"] = max(b["count"], usage()["ok"])     # 台帳 (両方の監視で共有) の方が正確
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.gem:162", _qe)
        pass
    if pri == 0 or (pri == 1 and b["by"].get(job, 0) < 4):
        return b["count"] < lim - 2          # 緊急 (急変の原因・指標の結果の最初の数回) は予備の分まで使える
    left = normal - b["count"]
    # 普段の分の残りが3割を切ったら優先度3を、1割を切ったら優先度2以上を止める
    if left <= 0 or (left < normal * 0.3 and pri >= 3) or (left < normal * 0.1 and pri >= 2):
        return False
    return True


def note(job: str, ok=True, quota=False, model=None, tokens=0):
    b = _load()
    b["count"] += 1
    b["by"][job] = b["by"].get(job, 0) + 1
    b["tokens"] = b.get("tokens", 0) + int(tokens or 0)
    if not ok:
        b["errors"] = b.get("errors", 0) + 1
    if quota:
        b["blocked"] = True
    if ok and model:
        b["model"] = model
    _save(b)


def learn(err, model: str = "") -> str:
    """429 の返事の中身から上限の数字を読み取って覚える。
    戻り値: "day" (今日の枠を使い切った) / "minute" (1分あたりの上限。少し待てば使える) / "429" (種類不明) / "" (429 以外)"""
    try:
        import urllib.error
        if not isinstance(err, urllib.error.HTTPError) or err.code != 429:
            return ""
        body = json.loads(err.read() or b"{}")
        b = _load()
        kind = "429"
        for d in body.get("error", {}).get("details", []):
            for v in d.get("violations", []):
                qid, val = str(v.get("quotaId", "")), v.get("quotaValue")
                if "PerDay" in qid:
                    kind = "day"
                    if val:
                        b["learned_rpd"] = int(val)
                        m = str((v.get("quotaDimensions") or {}).get("model") or model).split("/")[-1]
                        if m:
                            b.setdefault("model_rpd", {})[m] = int(val)
                elif "PerMinute" in qid:
                    kind = "minute" if kind != "day" else kind
                    if val:
                        b["learned_rpm"] = int(val)
        b["last_429"] = f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} {kind}"
        _save(b)
        return kind
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.gem:214", _qe)
        return "429"


def status() -> str:
    """台帳から数えた今日の使用状況 (Google の1日の区切り = 日本時間 17時頃)"""
    u = usage()
    b = _load()
    top = sorted(u["per"].items(), key=lambda kv: -kv[1]["used"])[:3]
    per = " ".join(f"{m.replace('gemini-', '')} {v['used']}/{v['limit']}" for m, v in top if v["used"])
    src = "Googleの上限" if (b.get("learned_rpd") or model_limits()) else "想定"
    return (f"Gemini 今日 {u['ok']}回 (失敗 {u['fail']})・残り約{u['left']}/{u['limit']}回 ({src}・{len(u['per'])}モデル)"
            + (f"・多い順 {per}" if per else "") + f"・約{u['tokens'] // 1000}千トークン"
            + (" (無料枠の上限に達したため停止中)" if b.get("blocked") else ""))


def busy_last(cands: list[str], now=None) -> list[str]:
    """直近24時間に4回以上たずねて2割も答えなかったモデルは後ろへ回す (外しはしない)。順番のほかは変えない。
    2026-12-29: 新しいモデル2つ (3.8・3.7 flash) が混雑で100回近く続けて失敗し、『2つ続けて混雑ならやめる』決まりで、
    答えられるモデルまで届かず、調査・点検・夜の復習の多くが失敗していた"""
    try:
        d = pd.read_csv(LEDGER, dtype=str, on_bad_lines="skip").tail(1500)
        now = now or pd.Timestamp.now(tz="UTC")
        d = d[pd.to_datetime(d.time_utc, utc=True, errors="coerce") >= now - pd.Timedelta(hours=24)]
        g = d.assign(ok=d.outcome.eq("ok")).groupby(d.model.str.split("/").str[-1]).ok.agg(["size", "mean"])
        bad = set(g[(g["size"] >= 4) & (g["mean"] < 0.2)].index)
    except Exception as e:
        print("モデルの順番の見直しに失敗:", e)
        return cands
    return sorted(cands, key=lambda m: m.split("/")[-1] in bad)


def call(job: str, prompt: str, as_json=True, temperature=0.2, quiet=False) -> dict | str | None:
    """Gemini に1回たずねる。無料枠の管理を通し、呼べなければ None"""
    if not allowed(job):
        print(f"Gemini ({job}) は無料枠の管理で見送り: {status()}")
        return None
    from . import llm
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature, **({"responseMimeType": "application/json"} if as_json else {})}}
    b = _load()
    try:
        allm = llm._models()
        set_models(len(allm), allm)
        first = os.getenv("GEMINI_MODEL") if os.getenv("GEMINI_MODEL") in allm else b.get("model")     # 指定したモデル (研究の点検の上位モデル) を先に
        cands = ([first] if first in allm else []) + [m for m in allm if m != first]
    except Exception:
        cands = [b["model"]] if b.get("model") else []
    cands = busy_last(usable(cands))
    if not cands:
        note(job, ok=False, quota=True)
        return None
    quota_hits, errs = 0, []
    busy_n = 0
    from .groq import retry_conf
    import time as _t
    rc = retry_conf("gemini")
    seq = [m for m in cands[:3] for _ in range(1 + rc["max_retries"])]
    again = None
    for k_, m in enumerate(seq):
        if k_ and seq[k_ - 1] == m and again != m:
            continue          # 同じモデルのやり直しは、1分あたりの上限 (429) の時だけ (config/ai.json retry_429.gemini)
        again = None
        try:
            out = llm._get(f"{llm.API}/{m}:generateContent", body)
            txt = out["candidates"][0]["content"]["parts"][0]["text"]
            tk = out.get("usageMetadata", {}).get("totalTokenCount", 0)
            note(job, ok=True, model=m, tokens=tk)
            record(job, m, "ok", tokens=tk)
            if not as_json:
                return txt.strip()
            try:
                return json.loads(txt)
            except Exception:      # 読めない出力は飛ばさず REVIEW に残し、次のモデルへ (2026-12-04 利用者の指示)
                from .ai_review import log as _rv
                _rv(job, m, txt)
                errs.append(f"{m.split('/')[-1]}: 読めない出力 (REVIEW)")
                again = "x"
                continue
        except Exception as e:
            kind = learn(e, m)
            if kind == "minute" and k_ + 1 < len(seq) and seq[k_ + 1] == m:
                record(job, m, "fail", code="429minute")
                errs.append(f"{m.split('/')[-1]}: 429 ({rc['wait_s']:.0f}秒待ってやり直し)")
                _t.sleep(min(rc["wait_s"], rc["max_wait_s"]))
                again = m
                continue
            code = getattr(e, "code", None)
            record(job, m, "fail", code=f"429{kind}" if kind else str(code or type(e).__name__)[:20])
            if code == 404:
                exhausted(m)          # 一覧に出ても使えないモデル → その日は使わない
            if code in (500, 502, 503, 504) or "timed out" in str(e):
                errs.append(f"{m.split('/')[-1]}: {code or 'timeout'} (混雑)")
                busy_n += 1
                if busy_n >= 2:
                    break             # 2つのモデルが続けて混雑なら、その回はやめる (M016: 以前は1つ目でやめて、ほとんど読めていなかった)
                continue
            if kind:
                quota_hits += 1
            if kind == "day":
                exhausted(m)          # このモデルは今日の枠を使い切った → 次のモデルへ (1分の上限なら次の回に回す)
            errs.append(f"{m.split('/')[-1]}: {str(e)[:80]}")
            continue
    if quiet:   # 呼ぶ側がやり直す・代わりを用意する時は、失敗の記録 (点検部隊が数える) を出さない
        print(f"Gemini ({job}) は今回だめ (呼ぶ側でやり直す):", " / ".join(errs) or "候補のモデルなし")
    else:
        print(f"Gemini ({job}) を呼べませんでした:", " / ".join(errs) or "候補のモデルなし")
    note(job, ok=False, quota=not usable(cands))     # 全部のモデルが使い切った時だけ、その日は止める
    return None
