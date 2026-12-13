"""シミュレーション・検証部隊の週次の再検証: 改善研究部隊の進言AIが挙げた候補を、記録で検証して重みを決め直す。
- 重み0なのに当たっている担当: 実際の記録で 80回以上・的中55%超・平均+3pips超、かつ偶然では説明しにくい (符号検定 p<0.05) なら
  小さな重み (0.3) を与える。23年の履歴がある担当は、次に Claude が23年で再検証するまで 0.3 を上限にする
- 重みがあるのに外れている担当: 実際の記録で 100回以上・平均がマイナスなら重みを半分に (2回続けば0)
- 決めたことは journal/org_decisions.csv に残す (監査AIが変えすぎを見張る)"""
import json
import math
import os

import pandas as pd

from .advisor import live_scores

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
W_PATH = os.path.join(ROOT, "config", "org_weights.json")
DEC = os.path.join(ROOT, "journal", "org_decisions.csv")
# 2026-12-13 利用者の判断で自動の書き換えを止めた: live_scores の1時間ごとの記録は24時間先の値動きで採点するため隣どうしが重なり、
# 300件でも独立な証拠は十数日分しかない。12/5・12/12 に上げた14件は変更後に外れた (reports/policy_review.md)。
# いまは候補を週次の振り返りに載せるだけ。重みを変えるのは利用者が決めてから
AUTO_APPLY = False


def _sign_p(n, hit):
    """的中率 hit が偶然 (50%) で出る確率 (片側、正規近似)"""
    if n <= 0:
        return 1.0
    z = (hit - 0.5) * math.sqrt(n) / 0.5
    return 0.5 * math.erfc(z / math.sqrt(2))


def run(apply=True) -> list[str]:
    s = live_scores()
    if s.empty:
        return ["再検証: 記録がまだ少ないため見送り"]
    allw = json.load(open(W_PATH))
    W = allw.setdefault("weights", {})
    msgs, rows = [], []
    now = pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d")
    # 過学習を防ぐ決まり: 同じ担当の重みは4週間に1回まで、1回の変化は0.3まで (上げる時)
    try:
        past = pd.read_csv(DEC)
        recent = set(past[pd.to_datetime(past.date) >= pd.Timestamp(now) - pd.Timedelta(days=28)].name)
    except Exception:
        recent = set()
    for r in s.itertuples():
        if r.name.startswith("統括AI") or r.name in recent:
            continue
        from .meeting import TECH_SECTIONS
        if r.name.split("|")[0] in TECH_SECTIONS:      # K003: テクニカルは方向の票を持たない (会議で0にする)。重みを上げても使われず、点検の NG になるだけ (2026-12-06)
            continue
        w0 = W.get(r.name, 0.0)
        p = _sign_p(r.n, r.hit)
        new, why = w0, ""
        # 外部レビューの指摘: 50%台の違いを見分けるには数百件必要 → 上げるのは300件以上・偶然の確率1%未満、下げるのは200件以上
        if w0 == 0 and r.n >= 300 and r.hit > 0.55 and r.pips > 3 and p < 0.01:
            new, why = 0.3, f"重み0だが記録で当たっている ({r.n}回・的中{r.hit:.0%}・平均{r.pips:+.1f}pips・偶然の確率{p:.1%})"
        elif w0 > 0 and r.n >= 200 and r.pips < 0:
            new = 0.0 if w0 <= 0.3 else round(w0 / 2, 2)
            why = f"重みがあるのに記録で外れている ({r.n}回・平均{r.pips:+.1f}pips)"
        if new != w0:
            msgs.append(f"「{r.name.split('|')[-1]}」重み {w0} → {new}{'' if AUTO_APPLY else ' の候補 (自動では変えない)'}: {why}")
            rows.append(dict(date=now, name=r.name, before=w0, after=new, reason=why))
            W[r.name] = new
    if rows and apply and AUTO_APPLY:
        json.dump(allw, open(W_PATH, "w"), ensure_ascii=False, indent=1)
        pd.DataFrame(rows).to_csv(DEC, mode="a", header=not os.path.exists(DEC), index=False)
        from . import proposals
        for r in rows:   # 手続きの記録: 重みの変更も「提案 → 使っていない期間 (重みを決めた後の実際の記録) で確認 → 採用」
            proposals.add("シミュレーション・検証部隊 (進言の再検証)", f"重み変更: {r['name']} {r['before']}→{r['after']}",
                          built_on="23年の採点 (〜2026-11)", holdout=r["reason"], compared="重みを変える前", status="採用")
    return msgs or ["再検証: 重みを変える担当はなし"]
