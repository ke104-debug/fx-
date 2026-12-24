"""課題の列 (fxpred/lab_agenda.py・lab_tests.py) の試験。使い方: python -m tests.test_lab_agenda (1分足は要らない。約1分)
見ること: 平文の1行を受け取る / 同時に保存されて2行になっても壊れない / 途中から続く / 先の値が混ざらない / 力の無い相場で合格が出ない / 封印した期間を勝手に見ない"""
import json
import os
import tempfile

import numpy as np
import pandas as pd

from fxpred import lab_agenda as la, lab_tests as lt, zoo


def fake_market(years=(2013, 2019), seed=3, drift_hour=None, trend=0.0):
    """力の無いでたらめな相場 (5分足を1分足の代わりに使う)。drift_hour を渡すと、その時刻 (日本時間) だけ上がる癖、trend を渡すと、数時間続く流れを入れる"""
    ix = pd.date_range(f"{years[0]}-01-01", f"{years[1]}-12-31", freq="5min", tz="UTC")
    ix = ix[(ix.weekday < 5)]
    rng = np.random.default_rng(seed); r = rng.normal(0, 0.03, len(ix))
    if drift_hour is not None:
        r[np.asarray((ix + pd.Timedelta(hours=9)).hour) == drift_hour] += 0.012
    r += trend * np.repeat(rng.choice((-1, 1), len(ix) // 60 + 1), 60)[:len(ix)]
    c = 110 + np.cumsum(r); o = np.r_[110, c[:-1]]; w = np.abs(rng.normal(0, 0.01, (2, len(ix))))
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) + w[0], "Low": np.minimum(o, c) - w[1], "Close": c}, index=ix)


def test_file():
    q = {"id": "K4-1", "状態": "未着手", "持ち主": "固定", "分野": "K4", "問い": "古い", "更新": "2026-12-26 01:00", "計算": {"試し": ["2σ逆張り|5分|運用|なし|損1・利1|"]}}
    lines = [json.dumps(la.DEFAULT, ensure_ascii=False), json.dumps(q, ensure_ascii=False), json.dumps({**q, "状態": "答え済み", "更新": "2026-12-26 03:00"}, ensure_ascii=False),
             "月末の夕方は円安になりやすいか", "- 月末の夕方は円安になりやすいか？", '{"問い": "id の無い課題"}']
    open(la.FILE, "w", encoding="utf-8").write("# 説明\n" + "\n".join(lines) + "\n")
    cf, qs = la.load()
    assert len(qs) == 3 and qs[0]["状態"] == "答え済み", qs
    u = [x for x in qs if x["持ち主"] == "利用者"]
    assert len(u) == 2 and len({x["id"] for x in qs}) == 3
    la.save(cf, qs)
    open(la.FILE, "a", encoding="utf-8").write("月末の夕方は円安になりやすいか\n")          # 保存と書き足しが重なった時
    assert len(la.load()[1]) == 3
    r = la.Runner.__new__(la.Runner); r.cf, r.qs, r.week, r.room = cf, [dict(q, id="K4-2"), dict(q, id="U9", 持ち主="利用者"), dict(q, id="M1", 持ち主="機械"), dict(q, id="K3-1", 分野="K3")], "2026-12-26", lambda q: 1
    assert [x["id"] for x in r.queue()] == ["U9", "K4-2", "K3-1", "M1"]


def test_rules():
    k = "2σ逆張り(直前6本にMACDの0越え)|5分|運用|流れ3日|損1.5・利1|静か+レンジ"
    assert lt.key(lt.parse(k)).endswith("|レンジ+静か")
    for bad in ("2σ逆張り|5分|運用|なし|損1・利1|レンジ+上昇トレンド", "2σ逆張り|2分|運用|なし|損1・利1|", "x|5分"):
        try:
            lt.parse(bad); raise AssertionError(bad)
        except ValueError:
            pass
    a, b = (lt.near(lt.parse(f"ブレイク{n}本|5分|運用|なし|損1・利1|")) for n in (20, 55)); assert a == b
    assert lt.line_for(20000) > lt.line_for(15000) > 4.2


def test_market():
    m = fake_market(); full, part = lt.Ctx(m), lt.Ctx(m[m.index < "2018-03-01"])
    fa, pa = full.attrs("5分"), part.attrs("5分")
    n = len(pa["h"]) - 1                                                     # 先の足を足しても、過去の場面と合図は変わらない
    for k in pa:
        x, y = np.asarray(fa[k])[:n], np.asarray(pa[k])[:n]
        same = (x == y) | (pd.isna(x) & pd.isna(y))
        assert same.all(), (k, int((~same).sum()))
    ks = ["2σ逆張り|5分|運用|なし|損1.5・利1|レンジ", "MACDの0越え|5分|運用|なし|損1・2Rで建値・追4|1時間の勢いに付く", "転換線を抜ける(直前12本に2σ逆張り)|5分|運用|なし|損1・利1|", "RSI押し目|5分|運用|流れ3日|損1・利1.5|静か"]
    for k in ks:
        s = lt.parse(k); x, y = lt.signal(full, s)[1][:n], lt.signal(part, s)[1][:n]
        assert (x == y).all() and (x != 0).sum() > 100, k
        d = full.bars("5分")[0]; t = d.index[np.where(lt.signal(full, s)[1] != 0)[0]] + pd.Timedelta(minutes=5)
        ny = t.tz_convert("America/New_York"); assert not (((ny.hour * 60 + ny.minute) - 510).to_series().abs() <= 5).any()      # 8時30分の前後5分に入らない
        assert lt.evaluate(full, k, 4.3)["verdict"] in ("不合格", "回数不足"), k
    assert lt.open_part(fake_market((2023, 2024))).index.max() < lt.SEAL0


def test_power():
    """本物の力があれば見つけられるか。時刻だけの力は『場面の力』として見込みどまりにするか"""
    a = lt.evaluate(lt.Ctx(fake_market(trend=0.02)), "平均クロス5/20|5分|運用|なし|損1.5・利1|", 4.3)
    assert a["verdict"] == "合格", a
    b = lt.evaluate(lt.Ctx(fake_market(drift_hour=16)), "転換線を抜ける|5分|ロンドンの始まり|なし|損1.5・利1|買いだけ", 4.3)
    assert b["verdict"] == "見込みあり" and b["note"].startswith("入り方ではなく"), b


def test_resume():
    m = fake_market(); q = {"id": "K4-1", "状態": "未着手", "持ち主": "固定", "分野": "K4", "問い": "試験", "計算": {"試し": ["2σ逆張り|5分|運用|なし|損1・利1|", "2σ逆張り|5分|運用|なし|損1.5・利1|", "2σ逆張り|5分|運用|なし|損2・利1|"]}}
    cf = {**la.DEFAULT, "1週末に試す数": 82, "利用者の課題のための残し": 80}
    now = pd.Timestamp("2026-12-26 03:00", tz="UTC"); la.save(cf, [q])
    r = la.Runner(m, 3, cf, [q], now=now, ai=False); assert r.do_tests(q) is False and q["状態"] == "途中" and r.week_n() == 2      # 数の上限で止まる
    cf["1週末に試す数"] = 90
    r = la.Runner(m, 3, cf, [q], now=now, ai=False); assert r.do_tests(q) and q["状態"] == "答え済み" and r.week_n() == 3 and q["答え"].startswith("いいえ")
    assert not os.path.exists(lt.RESERVE)
    p = {"id": "U1", "状態": "未着手", "持ち主": "利用者", "分野": "", "問い": "同じ試し", "計算": {"試し": q["計算"]["試し"][:2]}}
    r = la.Runner(m, 3, cf, [q, p], now=now, ai=False); assert r.do_tests(p) and r.week_n() == 3                                   # 同じ試しは数えない


def test_reserve():
    m = fake_market((2022, 2026), drift_hour=16); full = lt.Ctx(m); now = pd.Timestamp("2026-12-26", tz="UTC")
    a = lt.open_reserve(full, "転換線を抜ける|5分|運用|なし|損1.5・利1|買いだけ", "K4-1", now); b = lt.open_reserve(full, "転換線を抜ける|5分|運用|なし|損1.5・利1|売りだけ", "K4-1", now)
    assert b["need_t"] > a["need_t"] and lt.open_reserve(full, a["key"], "K4-1", now)["opened"] == 1


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        lt.TRIALS, lt.RESERVE = os.path.join(d, "t.csv"), os.path.join(d, "r.csv")
        la.FILE, la.LOG, la.REPORT = (os.path.join(d, x) for x in ("a.jsonl", "l.csv", "r.md"))
        for t in (test_file, test_rules, test_market, test_power, test_resume, test_reserve):
            t(); print("ok", t.__name__, flush=True)
