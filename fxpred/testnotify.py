"""通知のテスト: 過去の場面を再現して「チャンスの通知」と「反省の報告」を [テスト] 付きで送る。
運用の記録 (journal/・state/) には一切書き込まない。"""
import json
import os
import tempfile

import pandas as pd

from . import dailyplan as dp, notify, regime as rg, scan

_send = notify.send


def tagged(title, body, **kw):
    return _send("[テスト] " + title, body, **kw)


def run(dry=False):
    tmp = tempfile.mkdtemp()
    notify.send = (lambda t, b, **k: print("[テスト] " + t + "\n" + b)) if dry else tagged
    full = scan.load_recent()

    # 1) (2026-12-03 削除) 11/23 の場面の再現は、今の時刻と比べて『価格が更新されていない』の停止の通知になり紛らわしいため、下の 3) の見本に置き換えた
    # 2) 反省の報告: 11/20 朝10時 (日本時間) の予想を、その後24時間の実際の値動きで答え合わせ
    dp.J = tmp
    dp.FORECAST, dp.REVIEW, dp.LEARN = (os.path.join(tmp, f) for f in ("f.csv", "r.csv", "l.json"))
    h = rg.prepare(full)
    for t in pd.date_range("2026-10-26 01:00", "2026-11-20 01:00", freq="D", tz="UTC"):
        sub = h.loc[:t - pd.Timedelta(hours=1)]
        learn = dp.load_learning()
        dp.forecast(sub, dp.analyze(sub, learn), learn)
        if t < pd.Timestamp("2026-11-20 01:00", tz="UTC"):
            dp.review(sub, dp.load_learning())
    reviews = dp.review(h, dp.load_learning())   # 金曜の予想は週明けの足までの24本で答え合わせ
    learn = dp.load_learning()
    a = dp.analyze(h, learn)
    fc = dp.forecast(h, a, learn)
    title, body = dp.morning_short(h, a, fc, reviews[-1:])
    note = "(テスト: 2026-12-03 からの短い朝の報告。値は今の相場、振り返りは過去の日の再現)\n\n"
    notify.send(title, note + body, color=3447003)

    # 3) 流れ×タイミングの合図の見本 (2026-12-03 からの短い形)。値は今の値段で作った見本
    from . import fmt
    c = float(h.Close.iat[-1]); a15 = 0.15
    t, b = fmt.signal(1, c, round(c - a15, 3), None, 0,
                      ["流れ: 大きな流れ (3日) 上 / 中くらい (半日) 上 / 15分足 上 → 上でそろう → 押し目で買う形を探す",
                       "押し目 (戻り) のトレンド転換ラインを15分足で抜けた"],
                      ["🇯🇵 介入警戒中 (段階3): 実弾介入では数十pips 一気に下がり、損切りが滑ることがある。損切り注文は必ず入れる",
                       "手数料の目安 0.2pips (損切り幅 15pips の 1%)", "統括AI: 承認 (検証済みの作戦・点検の問題なし)"],
                      "(見本) から15分以内", None, key="TL", state="good")
    try:   # 2026-12-09: 張りの自動決定 (org/riskauto.py) の行も見本に入れ、送る直前の置き換えまで確かめる
        from . import sizing
        from .org import council
        b += "\n" + sizing.marker(c, round(c - a15, 3), "TL", None, council.cap_for("TL"))
    except Exception as e:
        b += f"\n(通貨数の見本を作れませんでした: {e})"
    notify.send(t, "(テスト: 合図の見本。実際の合図ではありません)\n\n" + b, color=5763719)
