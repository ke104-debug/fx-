"""python -m tests.test_selfheal (通信しない)"""
import json
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd

from fxpred import selfheal as s
from fxpred.org import allocator as a


def _repo():
    d = tempfile.mkdtemp()
    g = lambda *x: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *x], cwd=d, check=True, capture_output=True)
    for p in ("fxpred", "config", "tests", "journal"):
        os.makedirs(os.path.join(d, p)); open(os.path.join(d, p, "keep"), "w").write("1")
    w = lambda f, t: open(os.path.join(d, f), "w").write(t)
    w("requirements.txt", "x"); w("fxpred/m.py", "good"); w("journal/p.json", "[1]"); w("config/lab_agenda.jsonl", "a")
    g("init", "-q"); g("add", "-A"); g("commit", "-qm", "1")
    return d, g, w


def test_json_restored():
    d, g, w = _repo(); w("journal/p.json", "[1,")
    done, bad = s.heal_json(d); assert len(done) == 1 and not bad and json.load(open(os.path.join(d, "journal/p.json"))) == [1]


def test_code_reverted_only_after_two_failures():
    d, g, w = _repo(); ck = lambda r: "" if open(os.path.join(r, "fxpred/m.py")).read() == "good" else "壊れた"
    st = {}; s.heal_code(st, d, ck); assert st["good_sha"]
    w("fxpred/m.py", "bad"); w("journal/p.json", "[2]"); w("config/lab_agenda.jsonl", "b"); g("add", "-A"); g("commit", "-qm", "2")
    assert s.heal_code(st, d, ck) == ([], [])
    done, bad = s.heal_code(st, d, ck); assert len(done) == 1 and not bad
    rd = lambda f: open(os.path.join(d, f)).read()
    assert rd("fxpred/m.py") == "good" and rd("journal/p.json") == "[2]" and rd("config/lab_agenda.jsonl") == "b"      # 記録と利用者の課題は戻さない
    st2 = dict(good_sha=st["good_sha"], good_code="x", bad_code=s.code_id(d)); assert s.heal_code(st2, d, lambda r: "通信")[1]      # 環境の問題なら戻さない


def test_watch_and_rerun():
    calls = []
    run = lambda *x: (calls.append(x), (0, "[]"))[1]
    done, _ = s.heal_watch({}, True, lambda w: 90, run); assert len(done) == 1 and ("workflow", "run", "fx-quick.yml", "--ref", "main") in calls
    assert s.heal_watch({}, False, lambda w: 999, run) == ([], []) and s.heal_watch({}, True, lambda w: 5, run) == ([], [])
    rows = json.dumps([dict(databaseId=1, name="AI_FX 作戦の進化", attempt=1, createdAt="2026-12-30T10:00:00Z"), dict(databaseId=2, name="自分の取引を登録", attempt=1, createdAt="2026-12-30T10:00:00Z")])
    st, now = {}, pd.Timestamp("2026-12-30 11:00", tz="UTC").timestamp(); r = lambda *x: (0, rows if x[1] == "list" else "")
    assert len(s.heal_runs(st, r, now)[0]) == 1 and st["rerun"] == [1] and s.heal_runs(st, r, now) == ([], [])


def test_allocation_bounds():
    r = np.random.default_rng(0); h = pd.DataFrame({"AB": r.normal(0, 3, 3000), "F": r.normal(.3, 1, 3000)}, index=pd.bdate_range("2010-01-01", periods=3000))
    t = a.target(h); assert t["F"] == 1 and 0 <= t["AB"] < .2
    assert a.target(h * -1 - .5) == {"AB": 0, "F": 0}                 # どれも負けるなら張らない
    a.OUT = os.path.join(tempfile.mkdtemp(), "o"); json.dump({"R": {"AB": .9, "F": .1}}, open(a.OUT, "w")); a.history = lambda n=None: h
    n = a.update("2026-12-30")["R"]; assert abs(n["F"] - .3) < 1e-9 and abs(n["AB"] - .7) < 1e-9      # 1週間に 0.2R まで


def test_day_loss_never_over_3R():
    """通知どおりの通貨数で入り続けて全部損切りになっても、24時間の損は 3R = 1.5% を超えない"""
    import re
    from fxpred import sizing
    from fxpred.org import money, riskauto
    a.load = lambda: {"R": {"AB": .09, "F": 1.}}
    sizing._balance = lambda: 1e7; sizing._bal_note = lambda: ""
    riskauto.level = lambda dd=None: {"level": "normal", "factor": 1., "dd": {}}
    r = np.random.default_rng(1)
    for _ in range(200):
        lost = held = 0.
        money.today_R = lambda now=None: -lost
        money.open_risk_R = lambda: held
        for _ in range(12):
            k = ("GT", "GTB", "TL", "TLB")[int(r.integers(4))]
            u = int(re.search(r"通貨数の指定: ([\d,]+)通貨", sizing.render_size(f"price=160 stop=159.85 cap=0.5 key={k}")).group(1).replace(",", ""))
            x = u * .15 / 1e7 * 100 / a.UNIT_PCT
            assert x <= 1.0001
            if r.random() < .5: lost += x
            else: held += x
            assert lost + held <= 3.0001, (lost, held)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("OK", k)
