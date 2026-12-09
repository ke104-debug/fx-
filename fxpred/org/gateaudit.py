"""関門の仮の成績 (2026-12-09 ChatGPT・Gemini との議論 A8)。

送らなかった合図を、送った合図と同じ損切り・利確・保有時間で取っていたらどうだったかを、止めた理由 (verdict) ごとに出す。
関門が損を防いでいるのか、利益を捨てているのかを推測ではなく数字で見るため。判定は periodic.evaluate_signals と同じ (1時間足・同じ足で両方に触れたら損切り)。
python -m fxpred.org.gateaudit で表示。週次の見直しにも載せる。
"""
import re

import numpy as np
import pandas as pd


def _reason(v: str) -> str:
    v = str(v)
    if v in ("買い", "売り"):
        return "送った"
    if "保有中" in v:
        return "同じ向きを保有中"
    if "動いた後" in v:
        return "動いた後"
    if "取り消し" in v:
        return "取り消し"
    if "見張り" in v:
        return "見張りだけの組織"
    if v.startswith("記録のみ"):
        return "通知しない作戦"
    if v.startswith("見送り"):
        return "見送り"
    return re.sub(r"\s.*", "", v) or "その他"


def table(h: pd.DataFrame, days: int | None = None) -> pd.DataFrame:
    from ..periodic import evaluate_signals
    ev = evaluate_signals(h)
    if ev.empty:
        return pd.DataFrame()
    ev = ev[ev.pips.notna()].copy()
    if days:
        ev = ev[pd.to_datetime(ev.time_utc, utc=True) >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)]
    risk = (ev.entry.astype(float) - ev.stop.astype(float)).abs() * 100
    ev["R"] = ev.pips / risk.replace(0, np.nan)
    ev["関門"] = ev.verdict.map(_reason)
    g = ev.groupby("関門").R.agg(回数="count", 合計="sum", 平均="mean")
    g["勝率"] = ev.groupby("関門").R.apply(lambda x: float((x > 0).mean()))
    return g.sort_values("回数", ascending=False)


def report(h: pd.DataFrame | None = None, days: int | None = 28) -> list[str]:
    if h is None:
        from .. import scan
        h = scan.load_recent()
    t = table(h, days)
    if t.empty:
        return ["判定できた合図がまだない"]
    out = [f"{"直近" + str(days) + "日" if days else "全期間"}・送らなかった合図を同じ条件で取ったら (R・手数料なし・回数が少ないうちは偶然の幅が大きい)"]
    for k, r in t.iterrows():
        out.append(f"{k}: {int(r['回数'])}回 合計 {r['合計']:+.1f}R・平均 {r['平均']:+.2f}R・勝率 {r['勝率']:.0%}")
    return out


if __name__ == "__main__":
    print("\n".join(report()))
