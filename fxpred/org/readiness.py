"""自動売買への準備度 (利用者の方針: チャンス通知が成果を挙げていれば、少額で自動売買を試したい)。
進む条件を先に数字で決めておき、毎週の見直しで採点する。全部そろうまで自動売買には進まない (進む時も利用者の承認を得る)。

段階: ① 通知の成績を確かめる (ルール凍結後) → ② デモ口座で自動発注を試す (2週間) → ③ 少額の本番
① の条件 (ルール凍結 2026-11-25 以降の記録だけで数える):
  - 期間 4週間以上 (通知する作戦の決まりが最後に変わった日 RULE_SINCE から)、送った合図 30回以上 (答えが出たもの)
  - 合計がプラス、総利益/総損失 1.2以上、1回平均 +0.1R以上
  - 最大の連敗が 10回以内、合計の最大の落ち込みが -8R 以内
  - 運用の安定: 直近2週間の監視の実行がそろっている (朝の通知の稼働の行) ・止まる不具合が無い
ミスのない安定運用 (2026-12-02 利用者の方針: まずミスをなくす。ミスなく安定して運用できるようになれば自動売買の段階に入る) = stability()"""
import os

import numpy as np
import pandas as pd

FREEZE = pd.Timestamp("2026-11-25", tz="UTC")
# 作戦ごとに、合図・損切り・決済の決まりを最後に変えた日時 (UTC)。それより前の合図は別の決まりの成績なので数えない (2026-12-24 見直し4)。
# 決まりを変えたら、ここも必ず書き換える
RULE_SINCE = {"TL": "2026-12-03 19:30", "TLB": "2026-12-03 19:30", "MC": "2026-12-08 14:40", "MC4": "2026-12-04 07:50", "D1": "2026-12-04 07:50",
              "GT": "2026-12-10 03:40", "GTB": "2026-12-10 03:40"}


def rule_since(key: str) -> pd.Timestamp:
    return max(FREEZE, pd.Timestamp(RULE_SINCE.get(str(key), FREEZE)).tz_localize("UTC") if key in RULE_SINCE else FREEZE)


def check(h: pd.DataFrame) -> list[str]:
    from ..periodic import evaluate_signals
    ev = evaluate_signals(h)
    if ev.empty:
        return ["自動売買への準備度: 送った合図の記録がまだない (条件: 4週間以上・30回以上)"]
    ev["t"] = pd.to_datetime(ev.time_utc, utc=True)
    since = ev.key.map(rule_since) if "key" in ev else FREEZE
    s = ev[(ev.t >= since) & (ev.sent.astype(str) == "True") & ev.pips.notna()].sort_values("t").copy()
    from .. import scan
    start = max([rule_since(k) for k in scan.notify_keys()] or [FREEZE])       # 通知している作戦の決まりが全部そろった日から数える
    weeks = (pd.Timestamp.now(tz="UTC") - start).total_seconds() / 86400 / 7
    risk = (s.entry.astype(float) - s.stop.astype(float)).abs() * 100
    s["R"] = s.pips / risk.replace(0, np.nan)
    n = len(s)
    win, loss = s.R[s.R > 0].sum(), -s.R[s.R < 0].sum()
    pf = win / loss if loss > 0 else (np.inf if win > 0 else 0)
    streak = mx = 0
    for r in s.R:
        streak = streak + 1 if r < 0 else 0
        mx = max(mx, streak)
    eq = s.R.cumsum()
    dd = float((eq - eq.cummax()).min()) if n else 0.0
    gates = [("期間 4週間以上", weeks >= 4, f"{weeks:.1f}週"),
             ("送った合図 30回以上", n >= 30, f"{n}回"),
             ("合計がプラス", n > 0 and s.R.sum() > 0, f"{s.R.sum():+.1f}R" if n else "-"),
             ("総利益/総損失 1.2以上", pf >= 1.2, f"{pf:.2f}" if n else "-"),
             ("1回平均 +0.1R以上", n > 0 and s.R.mean() >= 0.1, f"{s.R.mean():+.2f}R" if n else "-"),
             ("最大の連敗 10回以内", mx <= 10, f"{mx}回"),
             ("最大の落ち込み -8R以内", dd >= -8, f"{dd:+.1f}R")]
    ok = sum(g[1] for g in gates)
    sg = stability()
    sok = sum(g[1] for g in sg)
    both = ok == len(gates) and sok == len(sg)
    out = [f"自動売買への準備度: 段階① 通知の成績 {ok}/{len(gates)}・ミスのない安定運用 {sok}/{len(sg)} 条件クリア"
           + (" → 段階② (デモ口座) を相談できる" if both else " (両方そろうまで自動売買には進まない)")]
    out += [f"{'○' if g else '×'} {name}: {val}" for name, g, val in gates]
    out += ["(ミスのない安定運用: 直近4週間)"] + [f"{'○' if g else '×'} {name}: {val}" for name, g, val in sg]
    return out


def stability(weeks: int = 4) -> list[tuple[str, bool, str]]:
    """ミスのない安定運用 (2026-12-02 利用者の方針: 自動売買を目指す上で、まずミスをなくす。ミスなく安定して運用できれば自動売買の段階に入る)。
    直近4週間の記録で数える。どれも、自動売買で起きれば実際のお金の損になる種類のミス"""
    import json
    root = os.path.join(os.path.dirname(__file__), "..", "..")
    J = lambda *p: os.path.join(root, *p)
    now = pd.Timestamp.now(tz="UTC")
    since = now - pd.Timedelta(weeks=weeks)
    try:
        iss = pd.read_csv(J("journal", "issues.csv"))
        iss["f"] = pd.to_datetime(iss.first_utc, utc=True, errors="coerce")
        iss["r"] = pd.to_datetime(iss.resolved_utc, utc=True, errors="coerce")
        w = iss[iss.f >= since]
        late = w[(w.r.fillna(now) - w.f) > pd.Timedelta(hours=24)]
        n_iss = len(w)
    except Exception as _e:
        print('ミスのない安定運用: 記録を読めない (1) →この条件は不合格にする:', _e)
        late, n_iss = pd.DataFrame(), -1
    try:
        nl = pd.read_csv(J("journal", "notify_log.csv"))
        nl = nl[pd.to_datetime(nl.time_utc, utc=True, errors="coerce") >= since]
        lost = int(nl.title.astype(str).str.contains("見張りから消えていた").sum())
        insp_stop = int(nl.title.astype(str).str.contains("点検部隊が止まっています").sum())
    except Exception as _e:
        print('ミスのない安定運用: 記録を読めない (2) →この条件は不合格にする:', _e)
        lost = insp_stop = -1
    try:     # 2026-12-24 見直し4: 点検の記録 (inspector.csv) は最新の5000行 = 約3日分しか残らず、4週間の NG 0回が自動で合格になっていた → 台帳から数える
        ng = pd.read_csv(J("journal", "issues.csv"), dtype=str).fillna("")
        ng = ng[~ng.status.str.startswith("重複")]
        ng = ng[pd.to_datetime(ng.last_utc, utc=True, errors="coerce") >= since].drop_duplicates(["check", "first_utc"])
        rec = int((ng.check == "記録の消え方").sum())
        watch = int(ng.check.isin(["利用者の取引の見張り", "見張り中の取引", "合図・見張り・決済の突き合わせ", "見張りの通し試験"]).sum())
    except Exception as _e:
        print('ミスのない安定運用: 記録を読めない (3) →この条件は不合格にする:', _e)
        rec = watch = -1
    try:
        km = json.load(open(J("config", "known_mistakes.json")))
        new_m = [m["id"] for m in km if pd.Timestamp(str(m.get("date", "1900-01-01"))[:10], tz="UTC") >= now - pd.Timedelta(weeks=2)]   # 日付は YYYY-MM-DD (日本時間の日付。数時間のずれは2週間の判定に影響しない)
    except Exception as _e:
        print('ミスのない安定運用: 記録を読めない (4) →この条件は不合格にする:', _e)
        new_m = ["?"]
    return [("未解決の問題を24時間以内にすべて解決", n_iss >= 0 and late.empty, f"問題 {n_iss}件のうち24時間を超えた {len(late)}件"),
            ("見張りから取引が消えた 0回", lost == 0, f"{lost}回"),
            ("見張り・突き合わせの点検の NG 0回", watch == 0, f"{watch}回"),
            ("記録が消えた・書き換わった 0回", rec == 0, f"{rec}回"),
            ("点検部隊が止まった 0回", insp_stop == 0, f"{insp_stop}回"),
            ("新しいミス (M) が直近2週間に 0件", len(new_m) == 0, f"{len(new_m)}件 {' '.join(new_m[-6:])}")]
