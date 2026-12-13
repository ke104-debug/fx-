"""会議の向きを渡さない30分の見立ての試し (2026-12-13、記録だけ)。
利用者『結論が寄りすぎ問題は解決しないとな』。前の5分監視の見立て (fxpred/org/quick_ai.py、休止中) は会議の向きを材料に渡していて、
AI が会議と同じ向きに寄っていた (reports/ai_why.md・reports/meeting_bias.md)。会議の向きを渡さないと寄りが消えるかを確かめる。
- Gemini だけに聞く (Groq は1日の上限に当たっているので使わない)。材料は前の見立てと同じで、会議の向きと結論だけ外す
- 1時間に1回・1日16回まで (Gemini の無料枠は他の仕事でもほぼ使い切っているため。優先度は一番低く、足りない日は先に止まる)
- journal/view_trial.csv に記録するだけ。通知・売買・本番の設定には使わない
- 答え合わせ: 次の回が、1つ前の回の時刻から30分後の値段を1分足から読んで一緒に記録する (前の行は書き換えない)
使い方: python -m fxpred.org.view_trial [--dry (AI を呼ばず材料だけ表示)] [--test (AI を呼ぶが記録しない)] / --score (答え合わせを表示)"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from fxpred import jlog as _jlog

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
PATH = os.path.join(ROOT, "journal", "view_trial.csv")
JOB = "30分の見立ての試し"
DAY_CAP = 16


def _levels() -> dict:
    try:
        return json.load(open(os.getenv("FX_LEVELS", os.path.join(ROOT, "state", "levels.json"))))
    except Exception:
        return {}


def prompt_for(bars, levels: dict, live=True) -> str:
    """前の見立て (quick_ai.read) と同じ材料から、会議の向きと結論を外したもの。
    live=False は過去の場面の再現用 (fxpred/org/ai_replay.py): 今の調査班・指標の予定は混ぜない (未来の情報が入らないように)"""
    c = bars[-1][4]
    ch = {k: (c - bars[-1 - k][4]) * 100 for k in (5, 15, 30, 60) if len(bars) > k}
    hi60, lo60 = max(b[2] for b in bars[-60:]), min(b[3] for b in bars[-60:])
    rr, ev = [], ""
    if live:
        try:
            from . import research
            rr = research.recent(hours=3, n=3)
        except Exception:
            rr = []
        try:
            from .. import calendar as cal
            ev = " / ".join(cal.fmt(e, False) for e in cal.upcoming(pd.Timestamp.now(tz="UTC"), 2, impacts=("High", "Medium")))
        except Exception:
            ev = ""
    return ("FX (ドル円) の5分監視の補佐。以下だけを根拠に、今の状況を短く判断する。推測で材料を足さない。JSON だけ: "
            '{"状況": "30字以内", "向き30分": -1〜1 (30分後に上がりそう=+), "注意": "30字以内 (無ければ空)", '
            '"チャンス": "なし" か "買い候補" か "売り候補", "確かさ": 0〜1}\n\n'
            f"今 {c:.3f}。動き: 5分 {ch.get(5, 0):+.1f} / 15分 {ch.get(15, 0):+.1f} / 30分 {ch.get(30, 0):+.1f} / 60分 {ch.get(60, 0):+.1f} pips。"
            f"直近60分の高値 {hi60:.3f} 安値 {lo60:.3f}\n"
            f"下値 {levels.get('support', '-')} / 上値 {levels.get('resistance', '-')} / 相場の状態 {levels.get('regime', '-')}\n"
            f"2時間以内の指標: {ev or 'なし'}\n調査班 (直近3時間): " + (" / ".join(rr) if rr else "なし"))


def _close_at(bars, epoch: float):
    """epoch 以後で一番近い1分足の終値 (5分以内に無ければ None)"""
    for b in bars:
        if b[0] >= epoch:
            return b[4] if b[0] - epoch <= 300 else None
    return None


def run(dry=False, test=False) -> dict | None:
    from .. import quick
    bars = quick.fetch_1m()
    if len(bars) < 61:
        print("1分足が足りない")
        return None
    now = bars[-1][0]
    if time.time() - now > 20 * 60:
        if not (dry or test):
            print(f"最新の1分足が {(time.time() - now) / 60:.0f}分前 (市場が閉まっている)。聞かずに終わる")
            return None
        print(f"最新の1分足が {(time.time() - now) / 60:.0f}分前 (市場が閉まっている)。確かめの実行なので続ける")
    p = prompt_for(bars, _levels())
    if dry:
        print(p)
        return None
    old = pd.read_csv(PATH) if os.path.exists(PATH) else pd.DataFrame()
    day = time.strftime("%Y-%m-%d", time.gmtime())
    if len(old) and (old.time_utc.astype(str).str[:10] == day).sum() >= DAY_CAP and not test:
        print("今日の回数の上限")
        return None
    from . import gem
    g = gem.call(JOB, p)
    print("Gemini:", g)
    if not isinstance(g, dict):
        return None
    try:
        v = max(-1.0, min(1.0, float(g.get("向き30分", 0))))
        conf = max(0.0, min(1.0, float(g.get("確かさ", 0))))
    except Exception:
        v, conf = 0.0, 0.0
    row = {"time_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime(now)), "price": round(bars[-1][4], 3),
           "view30": round(v, 2), "conf": round(conf, 2), "chance": str(g.get("チャンス", ""))[:6],
           "state": str(g.get("状況", ""))[:40], "move30_before": round((bars[-1][4] - bars[-31][4]) * 100, 1)}
    if len(old):   # 1つ前の回の答え合わせ用: その時刻から30分後の値段
        pt = pd.Timestamp(old.time_utc.iat[-1], tz="UTC").timestamp()
        p30 = _close_at(bars, pt + 1800)
        row.update(prev_time=old.time_utc.iat[-1], prev_p30=round(p30, 3) if p30 else "")
    if test:
        print("記録しない (--test):", row)
        return row
    _jlog.append(PATH, row)
    return row


def score() -> list[str]:
    if not os.path.exists(PATH):
        return ["会議なしの見立ての試し: まだ記録なし"]
    d = pd.read_csv(PATH)
    if "prev_p30" not in d:
        return ["会議なしの見立ての試し: 答え合わせできる記録がまだない"]
    a = d[["prev_time", "prev_p30"]].dropna().rename(columns={"prev_time": "time_utc", "prev_p30": "p30"}).drop_duplicates("time_utc")
    m = d.drop(columns=["prev_p30"]).merge(a, on="time_utc", how="inner")
    k = m.view30.abs() >= 0.3
    out = [f"会議なしの見立ての試し: 全{len(d)}回、向きを出した{int((d.view30.abs() >= 0.3).sum())}回のうち下げの予想 "
           f"{(d.view30[d.view30.abs() >= 0.3] < 0).mean():.0%}"]
    if k.sum() >= 10:
        hit = ((m.view30[k] > 0) == (m.p30[k] > m.price[k])).mean()
        out.append(f"30分後の当たり {hit:.0%} ({int(k.sum())}回)。比べる相手: 会議を渡していた時の Gemini 47〜48%・下げの予想96%")
    else:
        out.append(f"答え合わせできたのは {int(k.sum())}回 (10回たまるまで当たりは出さない)")
    return out


if __name__ == "__main__":
    if "--score" in sys.argv:
        print("\n".join(score()))
    else:
        run(dry="--dry" in sys.argv, test="--test" in sys.argv)
