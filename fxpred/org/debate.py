"""買い派と売り派の議論 (裏の検証・2026-12-07 利用者の指示: 『案として考えるレベル。裏でテストさせて成果を確認』)。
通知・売買の判断には一切使わない。毎時1回、記録 (journal/debate.csv) だけ残し、後で答え合わせする。

1. 買い派: 会議の材料だけを根拠に、この後ドル円が上がる理由を一番強く主張する (確信 0〜1)
2. 売り派: 同じ材料と買い派の主張を読み、反論しながら下がる理由を主張する (確信 0〜1)
3. まとめ役: 両方を読み、24時間後の向き (-1 下げ〜+1 上げ) と決め手を出す
答え合わせ (score): まとめ役の向きが 4時間後・24時間後の値動きと合ったか。同じ時刻の『方向の会議』(検証済みの点数) と比べ、
会議より当たる状態が続いた時だけ、判断に入れるかを利用者に相談する (勝手に入れない)。
過去23年では確かめられない (AI は過去の結末を知っているので、過去で試すと見せかけの高精度になる) ので、これからの実際の相場だけで確かめる。
AI は Groq の無料枠だけ (1時間1回・1日 約24回。2026-12-08 に3回→1回にまとめた)。枠が無い時は記録を飛ばす (Gemini の枠は使わない)"""
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
LOG = os.path.join(ROOT, "journal", "debate.csv")
JOB = "買い派売り派の議論"
WAIT_GAP, WAIT_RETRY = 20, 60     # 買い派・売り派・まとめ役の間をあける秒数 / 断られた時に待つ秒数 (Groq の1分あたりの上限)
TH = 0.25          # 向きありとみなす強さ (方向の会議と同じ)


def _ask(prompt: str, who: str):
    """答えが辞書でない時 (リストに包まれた・文字だけ) も読めれば使い、読めなければ理由を出して REVIEW に残す (2026-12-07 初回: 買い派の答えのあと黙って止まった)"""
    import time as _t
    from . import groq
    r = groq.call(JOB, prompt)
    if r is None:      # 2026-12-07: 毎時の分析の中は AI の呼び出しが重なり、1分あたりの上限 (429) で売り派が断られた → 1分おいて1回だけやり直す
        _t.sleep(WAIT_RETRY)
        r = groq.call(JOB, prompt)
    if isinstance(r, list) and r and isinstance(r[0], dict):
        r = r[0]
    if not isinstance(r, dict):
        print(f"(買い派と売り派の議論) {who}の答えを読めず: {type(r).__name__} {str(r)[:80]}")
        try:
            from .ai_review import log as _rv
            if r is not None:
                _rv(JOB, who, str(r)[:500])
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("debate", _qe)
        return None
    return r


def run(res: dict, price: float, now: pd.Timestamp | None = None) -> dict | None:
    from . import meeting
    now = now or pd.Timestamp.now(tz="UTC")
    key = f"{now.floor('h'):%Y-%m-%d %H:%M}"
    if os.path.exists(LOG) and key in set(pd.read_csv(LOG, usecols=["time_utc"]).time_utc):
        __import__("fxpred.heartbeat", fromlist=["beat"]).beat("買い派と売り派の議論")
        return None
    mat = meeting.text(res)[:1800]     # 1分あたりの上限に当たりにくいよう短めに
    rule = "根拠は下の材料だけ (材料に無い出来事を作らない)。JSON だけを返す。"
    # 2026-12-08: 3回に分けて呼ぶと Groq の上限 (429) で毎時の大半が失敗していた (12/07〜08 の記録 6回だけ) → 1回の呼び出しで3人分を順に書かせる
    r = _ask("ドル円について、3人の役で順に議論する。" + rule + "\n"
             "1) 買い派: この後24時間でドル円が上がる理由を一番強い順に主張する。\n"
             "2) 売り派: 買い派の主張に反論しながら、下がる理由を一番強い順に主張する。\n"
             "3) まとめ役 (中立): 両方を材料に照らし、声の大きさではなく根拠の確かさで判定し、24時間後の向きを -1 (下げ)〜+1 (上げ) で出す (五分五分なら0)。\n"
             '形の例: {"bull": {"arg": "主張100字以内", "key": "一番の根拠20字以内", "conf": 0.6}, '
             '"bear": {"arg": "主張100字以内 (買い派への反論を含む)", "key": "一番の根拠20字以内", "conf": 0.5}, '
             '"judge": {"dir": -0.3, "winner": "売り派", "why": "決め手60字以内"}}  (conf は確信 0〜1、winner は 買い派・売り派・引き分け のどれか)\n\n'
             + mat, "議論")
    if not isinstance(r, dict):
        __import__("fxpred.heartbeat", fromlist=["beat"]).beat("買い派と売り派の議論", False, "AI の答えが無い・読めない")
        return None
    bull, bear, judge = (r.get(k) if isinstance(r.get(k), dict) else {} for k in ("bull", "bear", "judge"))
    if not judge or judge.get("dir") is None:
        print("(買い派と売り派の議論) まとめ役の向きが無い:", str(r)[:120])
        return None

    def num(x, lo, hi):
        try:
            return round(max(lo, min(hi, float(x))), 3)
        except Exception:
            return None
    row = {"time_utc": key, "price": round(float(price), 3), "meeting": round(float(res["overall"]), 3),
           "judge": num(judge.get("dir"), -1, 1), "winner": str(judge.get("winner", ""))[:6], "why": str(judge.get("why", ""))[:80],
           "bull_conf": num(bull.get("conf"), 0, 1), "bull_key": str(bull.get("key", ""))[:30], "bull": str(bull.get("arg", ""))[:140],
           "bear_conf": num(bear.get("conf"), 0, 1), "bear_key": str(bear.get("key", ""))[:30], "bear": str(bear.get("arg", ""))[:140]}
    from fxpred import jlog
    jlog.append(LOG, pd.DataFrame([row]))
    __import__("fxpred.heartbeat", fromlist=["beat"]).beat("買い派と売り派の議論")
    return row


def score(h: pd.DataFrame | None = None) -> pd.DataFrame:
    """答え合わせ: 各行の 4時間後・24時間後の値動き (1時間足の終値) と、まとめ役・会議の向き"""
    if not os.path.exists(LOG):
        return pd.DataFrame()
    d = pd.read_csv(LOG)
    if h is None:
        from .. import scan
        h = scan.load_recent()
    c = h.Close
    t = pd.to_datetime(d.time_utc, utc=True)
    for k in (4, 24):
        fut = []
        for x in t:
            j = c.index.searchsorted(x + pd.Timedelta(hours=k))
            fut.append(float(c.iat[j]) if j < len(c) and c.index[j] - (x + pd.Timedelta(hours=k)) <= pd.Timedelta(hours=3) else None)
        d[f"move{k}"] = (pd.Series(fut, dtype=float) - d.price) * 100
    return d


def report(h: pd.DataFrame | None = None) -> list[str]:
    d = score(h)
    if d.empty:
        return ["買い派と売り派の議論 (裏の検証): まだ記録なし"]
    out = [f"買い派と売り派の議論 (裏の検証・通知には使わない): 記録 {len(d)}回"]
    for k in (4, 24):
        x = d.dropna(subset=[f"move{k}"])
        x = x[x[f"move{k}"] != 0]
        parts = []
        for name, col in (("議論のまとめ役", "judge"), ("方向の会議", "meeting")):
            y = x[x[col].abs() >= TH]
            if len(y):
                hit = ((y[col] > 0) == (y[f"move{k}"] > 0)).mean()
                pips = (y[col].apply(lambda v: 1 if v > 0 else -1) * y[f"move{k}"]).mean()
                parts.append(f"{name} {hit:.0%} ({len(y)}回・平均 {pips:+.1f}pips)")
            else:
                parts.append(f"{name} 向きあり0回")
        both = x[(x.judge.abs() >= TH) & (x.meeting.abs() >= TH) & ((x.judge > 0) == (x.meeting > 0))]
        if len(both):
            parts.append(f"両方そろった時 {((both.judge > 0) == (both[f'move{k}'] > 0)).mean():.0%} ({len(both)}回)")
        out.append(f"・{k}時間後の正解率: " + " / ".join(parts))
    n = len(d.dropna(subset=["move24"]))
    out.append(f"・勝ち: 買い派 {(d.winner == '買い派').sum()} / 売り派 {(d.winner == '売り派').sum()} / 引き分け {(d.winner == '引き分け').sum()}"
               + ("　※答え合わせが30回未満のうちは偶然の可能性が高い" if n < 30 else ""))
    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        from .. import scan
        from . import meeting
        h = scan.load_recent()
        print(run(meeting.final(h), float(h.Close.iat[-1])))
    print("\n".join(report()))
