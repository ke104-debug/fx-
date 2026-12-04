"""TradingAgents から取り入れた仕組みの試験 (手動。記録は保存しない)。合図の検討 (Groq → Gemini の最終チェック) と教訓を1回ずつ実際に呼ぶ"""
import pandas as pd
from fxpred.org import council, lessons

now = pd.Timestamp.now(tz="UTC")
o = council.run("MC", 1, 160.90, 160.77, ["流れ: 3日上・半日上・15分上", "15分足の MACD ヒストグラムが0を越えた"], now=now)
print("=== 合図の検討 ===", f"(by {o['by']} / 最終チェック {o['checked'] or 'なし'})")
print("\n".join(o["lines"]))
import fxpred.org.lessons as L
L._cfg = (lambda f: (lambda: {**f(), "lessons": {**f()["lessons"], "max_per_run": 2}}))(L._cfg)
print("=== 教訓 ===", lessons.process(), "件")
import os
for f in ("journal/lessons.csv", "journal/ai_review.csv"):
    if os.path.exists(f):
        print(f"--- {f}"); print(open(f).read()[-1500:])
