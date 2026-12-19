"""練習用口座の自動発注 (fxpred/autotrade/engine.py) の試験。偽の口座で、建てる・損切りの移動・決済・証券会社での損切り・止める決まりを確かめる。
python tools/autotrade_selftest.py  (鍵も通信も要らない)"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import fxpred.jlog  # noqa: F401
from fxpred.autotrade.engine import Trader
from fxpred.autotrade.fake import FakeBroker
from fxpred.autotrade import tokens

CFG = {"env": "sim", "enabled": True, "amount": 1000, "max_open": 2, "max_age_min": 15, "max_adverse_r": 0.5,
       "max_tp_yen": 3.0, "day_loss_r": 3, "exclude_keys": ["U", "TF"]}
ok = 0


def check(cond, what):
    global ok
    if not cond:
        raise SystemExit(f"NG: {what}")
    ok += 1
    print("OK:", what)


def new(tmp, **kw):
    b = FakeBroker(bid=150.000)
    t = Trader(b, dict(CFG, **kw), log_path=os.path.join(tmp, f"log{time.time_ns()}.csv"), notify=lambda *a: None, sleep=lambda s: None)
    return b, t


def sig(i, side=1, entry=150.003, stop=149.850, target=None, age=60, **kw):
    now = time.time()
    return {"id": f"TL-{i}", "side": side, "entry": entry, "stop": stop, "target": target if target is not None else entry + side * 50,
            "key": "TL", "opened": now - age, **kw}


with tempfile.TemporaryDirectory() as tmp:
    b, t = new(tmp)
    p = sig(1)
    t.step([p], {}, set())
    pos = b.positions()
    check(len(pos) == 1 and pos[0]["ref"] == "afx:TL-1", "新しい合図で1つ建てる")
    check([o["type"] for o in pos[0]["related"]] == ["StopIfTraded"], "+50円の仮の利確は置かず、損切りだけ置く")
    t.step([p], {}, set())
    check(len(b.positions()) == 1, "同じ合図で2回建てない")
    b.tick(150.100)
    p2 = dict(p, stop=150.010)
    t.step([p2], {}, set())
    check(b.positions()[0]["related"][0]["price"] == 150.010, "システムが損切りを動かしたら証券会社の損切りも動かす")
    t.step([], {"TL-1": {"exit": "150.20", "result": "追いかけの損切り"}}, set())
    check(not b.positions() and t._last("TL-1", "close"), "システムが決済したら閉じて記録する")
    t.step([p2], {}, set())
    check(not b.positions(), "閉じた取引を建て直さない")

    b, t = new(tmp)
    p = sig(2, target=150.300)
    t.step([p], {}, set())
    check(len(b.positions()[0]["related"]) == 2, "本当の利確 (3円以内) は置く")
    b.tick(149.840)
    t.step([p], {}, set())
    r = t._last("TL-2", "broker_closed")
    check(r is not None and r["exit_price"] == 149.85, "証券会社で損切りに届いたら、その決済値を記録する")
    check(r["R"] < -0.9, "R を記録する")
    t.step([p], {}, set())
    check(not b.positions(), "証券会社で閉じた取引を建て直さない")

    b, t = new(tmp)
    t.step([sig(3, age=20 * 60), sig(4, silent=True), dict(sig(5), key="U"), sig(6)], {}, {"TL-6"})
    check(not b.positions(), "古い合図・記録だけ・利用者の取引・見送り済みは建てない")
    check(len([r for r in t.rows if r["event"] == "skip"]) == 4, "建てなかった理由を記録する")

    b, t = new(tmp, enabled=False)
    t.step([sig(7)], {}, set())
    check(not b.positions(), "スイッチが切れていたら建てない")

    b, t = new(tmp)
    t.guards = lambda: "直近24時間の損失が上限"
    t.step([sig(8)], {}, set())
    check(not b.positions(), "システムの1日の損失の上限で建てない")

    b, t = new(tmp)
    t.step([sig(9, entry=150.20, stop=150.05)], {}, set())
    check(not b.positions(), "合図から損切り幅の半分より不利に動いていたら建てない")

    b, t = new(tmp)
    t.step([sig(10, side=-1, entry=150.0, stop=149.9)], {}, set())
    check(not b.positions(), "今の値段が損切りを越えていたら建てない")

    b, t = new(tmp)
    t.step([sig(11), sig(12), sig(13)], {}, set())
    check(len(b.positions()) == 2, "同時に持つ数の上限 (2)")

    b, t = new(tmp)
    a14 = sig(14)
    t.step([a14], {}, set())
    t.step([a14, sig(15, side=-1, entry=150.0, stop=150.2)], {}, set())
    check(len(b.positions()) == 1, "逆向きは建てない")

    b, t = new(tmp)
    for i in range(3):
        p = sig(20 + i)
        t.step([p], {}, set())
        b.tick(149.80)
        t.step([p], {}, set())
        b.tick(150.0)
    check(t.day_R(time.time()) <= -3, "この口座の今日の損を数える")
    t.step([sig(30)], {}, set())
    check(not b.positions(), "この口座の今日の損失が -3R に届いたら建てない")

    b, t = new(tmp)
    t.step([sig(31)], {}, set())
    t.cfg["flatten"] = True
    t.step([sig(31)], {}, set())
    check(not b.positions(), "flatten で全部閉じる")

    b, t = new(tmp)
    b.reject_precheck = True
    t.step([sig(32)], {}, set())
    check(not b.positions() and t._last("TL-32", "open_fail"), "事前確認で断られたら建てずに記録する")

    try:
        st = tokens.MemoryStore()
        enc = tokens.encrypt({"refresh_token": "abc"}, "s3cret")
        check(tokens.decrypt(enc, "s3cret")["refresh_token"] == "abc" and "abc" not in enc, "鍵の暗号化と復号")
        try:
            tokens.decrypt(enc, "wrong")
            check(False, "違う秘密では読めない")
        except SystemExit:
            raise
        except Exception:
            check(True, "違う秘密では読めない")
    except ImportError:
        print("(cryptography が無いので暗号の試験は飛ばす)")

print(f"全部 OK ({ok}件)")
