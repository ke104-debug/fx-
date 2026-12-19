"""サクソ実行系の安全装置と経路の試験 (通信はすべて偽物。SIMにもつながない)"""
import os, sys, tempfile, importlib
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def load(tmp):
    os.environ.update(SAXO_STATE_DIR=tmp, SAXO_KILL_FILE=os.path.join(tmp, "kill"), SAXO_ENV="sim",
                      SAXO_APP_KEY="k", SAXO_APP_SECRET="s", SAXO_REFRESH_TOKEN="r")
    import fxpred.saxo_exec as m
    return importlib.reload(m)

class Fake:
    def __init__(self, fill=1000):
        self.calls, self.fill, self.placed = [], fill, False
    def __call__(self, method, url, headers=None, body=None, form=None):
        self.calls.append((method, url.split("openapi")[-1]))
        if "token" in url: return 200, {"access_token": "a", "refresh_token": "r2", "expires_in": 1200}
        if "accounts/me" in url: return 200, {"Data": [{"AccountKey": "AK"}]}
        if "positions/me" in url:
            d = [{"PositionId": "P1", "PositionBase": {"Uic": 42, "Amount": self.fill}}] if self.placed and self.fill else []
            return 200, {"Data": d}
        if "precheck" in url: return 200, {}
        if method == "POST" and url.endswith("/trade/v2/orders"):
            self.placed = True; return 200, {"OrderId": "O1"}
        if method == "DELETE": return 200, {}
        return 404, {}


def run():
    from datetime import timezone, timedelta
    JST = timezone(timedelta(hours=9))
    at = lambda h: (lambda: datetime(2026, 12, 21, h, 0, tzinfo=JST))
    sig = lambda **k: __import__("fxpred.saxo_exec", fromlist=["Signal"]).Signal(**{**dict(pair="USDJPY", side="Buy", amount=1000, sl=150.0, tp=150.5, ref="t"), **k})
    out = []
    with tempfile.TemporaryDirectory() as d:
        m = load(d); n = []
        ex = lambda f, h=10: m.Executor(transport=f, now=at(h), sleep=lambda s: None, notify=lambda *a: n.append(a))
        out.append(("約定", ex(Fake()).execute(sig()).status == "filled"))
        out.append(("早朝禁止", ex(Fake(), 5).execute(sig()).status == "blocked"))
        out.append(("SL/TP逆", ex(Fake()).execute(sig(sl=151.0)).status == "blocked"))
        out.append(("数量単位", ex(Fake()).execute(sig(amount=1500)).status == "blocked"))
        f = Fake(fill=400); r = ex(f).execute(sig())
        out.append(("部分約定→残り取消", r.status == "partial" and any(c[0] == "DELETE" for c in f.calls)))
        f = Fake(fill=0); r = ex(f).execute(sig())
        out.append(("未約定→取消", r.status == "unfilled" and any(c[0] == "DELETE" for c in f.calls)))
        m.record_r(-3.0, at(10)()); out.append(("日次-3R停止", ex(Fake()).execute(sig()).status == "blocked"))
        open(os.path.join(d, "kill"), "w").close(); out.append(("キルスイッチ", ex(Fake(), 12).execute(sig()).status == "blocked"))
        os.environ["SAXO_ENV"] = "live"
        try: m.Executor(transport=Fake()); out.append(("LIVE承認なし拒否", False))
        except m.ExecError: out.append(("LIVE承認なし拒否", True))
        os.environ["SAXO_ENV"] = "sim"
    for k, v in out: print("OK " if v else "NG ", k)
    assert all(v for _, v in out)

if __name__ == "__main__":
    run()
