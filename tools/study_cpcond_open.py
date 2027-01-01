"""封印を1回だけ開ける: 1時間足+4時間足・9種類の形の抜け・静か (0.8未満)・20日の流れに順・損1/2Rで建値/4で追う/96本・15分遅れ・3通貨まとめて。帳簿 journal/lab_reserve.csv"""
import sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd, study_cpcond_check as Q
from fxpred import lab_tests as lt
E = Q.E; go = lambda full: pd.concat([(lambda m: m.go(*m.sig(), lag=15))(Q.Mk(p, t, full)) for p in E.PAIRS for t in ("1h", "4h")]).sort_values("t")
b = go(False); d = (b.x - b.t).dt.total_seconds() / 86400
print("封印前", Q.w(b), "・持つ日数 平均", round(d.mean(), 2), "勝ち", round(d[b.R > 0].mean(), 2))
a = go(True); s = a[(a.t >= lt.SEAL0) & (a.t < lt.SEAL1)]
print(lt.open_once("チャートパターン|1h+4h|9種類の抜け|静か0.8|20日の流れに順|損1・建値2・追4・96本|15分遅れ|3通貨", "study_cpcond", s.R.values))
f = lambda r: f"{len(r)}回 {r.R.mean():+.3f}R 勝{(r.R > 0).mean():.0%} t{E.tt(r.R):.2f} 合計{r.R.sum():+.0f}R"
print("封印の中 (2024-01〜2026-11)", f(s)); [print(" ", E.PAIRS[p][0], t, f(x)) for (p, t), x in s.groupby(["p", "tf"])]; print("年", {y: f(x) for y, x in s.groupby(s.t.dt.year)})
