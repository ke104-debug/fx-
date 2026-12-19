"""練習用口座の自動発注を見張り続ける入口 (GitHub Actions の『練習用口座の自動発注』から動かす)。
使い方:
  python -m fxpred.autotrade.run --mode run --minutes 335   # 見張り続け、最後に鍵を保存して終わる (次の回は Actions が起動)
  python -m fxpred.autotrade.run --mode readonly            # 鍵の取り直しと口座・値段の読み取りだけ
  python -m fxpred.autotrade.run --mode precheck            # 1,000通貨の買いを事前確認だけ (発注しない)
  python -m fxpred.autotrade.run --mode roundtrip           # 1,000通貨を建てて、すぐ閉じる (全経路の試運転。市場が開いている時だけ)
  python -m fxpred.autotrade.run --dry --once               # 偽の口座で1回だけ (鍵も Secrets も要らない)
鍵が切れて取り直せない時は Discord (運用のチャンネル) に『再ログインが必要』を1回だけ送り、何もせず終わる"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

from . import saxo, tokens
from .engine import Trader, ROOT

DEFAULT_APP_KEY = "dc0c038df9a44afaa9705b5f81728e1d"   # SIM アプリ ai-fx-sim-trade-0210 のアプリ番号 (公開してよい値。秘密は AppSecret)
CFG = os.path.join(ROOT, "config", "autotrade.json")
REFRESH_EVERY = 10 * 60          # 使う鍵は20分、取り直す鍵は40分ほどで切れる → 10分ごとに取り直して保存


def load_cfg() -> dict:
    cfg = json.load(open(CFG))
    if cfg.get("env") != "sim":
        raise SystemExit("config/autotrade.json の env は sim だけ (本番への切り替えは利用者の承認が出てから)")
    if cfg.get("live_enabled"):
        raise SystemExit("live_enabled=true になっているが、本番の接続はまだ作っていない。止める")
    return cfg


def notify(title, desc):
    try:
        from fxpred import notify as n
        n.send(title, desc, color=15105570 if "⚠" in title or "再ログイン" in title else 3447003, ops=True)
    except Exception as e:
        print("[通知に失敗]", title, e)


def out(k, v):
    p = os.environ.get("GITHUB_OUTPUT")
    if p:
        open(p, "a").write(f"{k}={v}\n")


class Session:
    """鍵の取り直しと保存。鍵の値は画面にもログにも出さない"""

    def __init__(self, store, app_key, secret, secret_token):
        self.store, self.app_key, self.secret, self.secret_token = store, app_key, secret, secret_token
        self.state = store.load() or {}
        self.tok = None
        self.app_rejected = False

    def start(self) -> bool:
        cands = []
        if self.state.get("refresh_token"):
            cands.append(("saxo-state", self.state["refresh_token"]))
        fp = tokens.fingerprint(self.secret_token)
        if self.secret_token and fp not in self.state.get("bad_fps3", []):
            cands.append(("Secret", self.secret_token))
        for src, rt in cands:
            try:
                self.tok = saxo.refresh(self.app_key, self.secret, rt)
                print(f"鍵を取り直した ({src} の鍵から)")
                self.state.pop("alerted", None)
                if src == "Secret":
                    self.state["secret_fp_used"] = fp
                self.save()
                return True
            except Exception as e:
                print(f"{src} の鍵では取り直せない: {str(e)[:200]}")
                if isinstance(e, saxo.SaxoError) and e.status == 401 and isinstance(e.body, dict) and "raw" in e.body:
                    # 鍵ではなくアプリの番号・AppSecret が断られた (Saxo は HTML の 401 を返す)。鍵は悪くないので印を付けない
                    self.app_rejected = True
                    continue
                if src == "Secret":
                    self.state.setdefault("bad_fps3", []).append(fp)
                    self.state["bad_fps3"] = self.state["bad_fps3"][-5:]
                else:
                    self.state.pop("refresh_token", None)
        if self.app_rejected:
            notify("🔑 練習用口座: AppSecret が合いません",
                   "Saxo がアプリの番号と AppSecret の組を断りました (自動発注は止まっています。お金は動いていません)。\n"
                   "Saxo の開発者ページの AppSecret と、GitHub の Secret `SAXO_SIM_APP_SECRET` が同じか確かめてください。"
                   "AppSecret を作り直した時は Secret も登録し直し、鍵も `tools/saxo_sim_auth.py` で取り直します")
            return False
        if not self.state.get("alerted"):
            notify("🔑 練習用口座: 再ログインが必要です",
                   "Saxo の練習用口座の鍵が切れました (自動発注は止まっています。お金は動いていません)。\n"
                   "パソコンで `python tools/saxo_sim_auth.py` を動かし、出てきた鍵を GitHub の Secret `SAXO_SIM_REFRESH_TOKEN` に登録してください。"
                   "登録後、Actions の『練習用口座の自動発注』を Run workflow で起動します (鍵は登録から40分ほどで切れます)")
            self.state["alerted"] = time.time()
        self.store.save(self.state)
        return False

    def access(self) -> str:
        if self.tok is None or time.time() - self.tok["obtained_at"] > REFRESH_EVERY:
            self.tok = saxo.refresh(self.app_key, self.secret, self.tok["refresh_token"])
            self.save()
        return self.tok["access_token"]

    def save(self):
        self.state.update(refresh_token=self.tok["refresh_token"], saved_at=time.time(),
                          refresh_expires_in=self.tok.get("refresh_token_expires_in"))
        self.store.save(self.state)


def sys_inputs():
    from fxpred import positions
    ps = positions.load()
    closed = {}
    if os.path.exists(positions.CLOSED):
        for r in csv.reader(open(positions.CLOSED)):
            if len(r) >= 6 and r[0] != "id":
                closed[r[0]] = {"exit": r[3], "result": r[5]}
    return ps, closed, positions._user_skipped()


def guards():
    try:
        from fxpred.org import money
        return money.day_stop()
    except Exception as e:
        print("1日の損失の上限を確かめられない:", e)
        return "1日の損失の上限を確かめられない (安全のため新規を止める)"


def git_pull():
    subprocess.run(["git", "pull", "-q", "--rebase", "--autostash"], cwd=ROOT, capture_output=True, timeout=120)


def save_log():
    subprocess.run(["bash", "tools/save.sh", f"練習用口座の自動発注の記録 {time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime())}",
                    "journal/auto_orders.csv"], cwd=ROOT, timeout=300)


def readiness_line() -> str:
    try:
        from fxpred.org import readiness
        sg = readiness.stability()
        return f"ミスのない安定運用 {sum(g[1] for g in sg)}/{len(sg)}" + "".join(f" / ×{n}" for n, g, _ in sg if not g)
    except Exception as e:
        return f"準備度を読めない ({e})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="run", choices=["run", "readonly", "precheck", "roundtrip"])
    ap.add_argument("--minutes", type=float, default=335)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    from fxpred import market

    if a.dry:
        from .fake import FakeBroker
        b = FakeBroker()
        tr = Trader(b, cfg, log_path=os.path.join(ROOT, "journal", "auto_orders_dry.csv"), guards=guards)
        ps, closed, sk = sys_inputs()
        print(tr.step(ps, closed, sk, market_open=True))
        return 0

    raw_secret = os.environ.get("SAXO_SIM_APP_SECRET", "")
    raw_rt = os.environ.get("SAXO_SIM_REFRESH_TOKEN", "")
    secret, rt0 = raw_secret.strip(), raw_rt.strip()
    print(f"Secret の長さ: AppSecret {len(secret)}文字" + (" (前後の空白・改行を除いた)" if secret != raw_secret else "")
          + f" / 鍵 {len(rt0)}文字" + (" (前後の空白・改行を除いた)" if rt0 != raw_rt else ""))
    if not secret:
        print("Secret の SAXO_SIM_APP_SECRET が未登録。何もせず終わる")
        out("status", "no_secret")
        return 0
    s = Session(tokens.BranchStore(secret, cwd=ROOT), os.environ.get("SAXO_SIM_APP_KEY") or DEFAULT_APP_KEY, secret,
                rt0)
    if not s.start():
        out("status", "need_auth")
        return 0
    b = saxo.Saxo(s.access())
    info = b.account()
    bid, ask = b.price()
    print(f"練習用口座に接続: 口座 {info['n_accounts']}件 ({info['currency']})・USD/JPY {bid:.3f}/{ask:.3f}・"
          f"建玉 {len(b.positions())}件・注文 {len(b.orders())}件・市場 {'開' if market.is_open() else '閉'}")
    print("自動売買への準備度:", readiness_line(), "(練習用口座では止めない。本番の切り替えの条件)")
    tr = Trader(b, cfg, notify=notify, guards=guards)

    if a.mode == "readonly":
        out("status", "ok")
        return 0
    if a.mode == "precheck":
        amt = int(cfg.get("amount", 1000))
        for name, side, typ in (("買い 損切り Stop", 1, "Stop"), ("買い 損切り StopIfBid", 1, "StopIfBid"),
                                ("売り 損切り Stop", -1, "Stop"), ("売り 損切り StopIfOffered", -1, "StopIfOffered"),
                                ("成行だけ", 1, None)):
            time.sleep(3)
            b.sl_type = typ or "Stop"
            sl = (round(bid - 0.2, 3) if side == 1 else round(ask + 0.2, 3)) if typ else None
            tp = (round(ask + 0.2, 3) if side == 1 else round(bid - 0.2, 3)) if typ else None
            print(f"事前確認 {name}:", json.dumps(b.precheck(side, amt, sl, tp, "afx:PRECHECK"), ensure_ascii=False)[:600])
        time.sleep(3)
        b.sl_type = saxo.Saxo.sl_type
        pc = b.precheck(1, amt, round(bid - 0.2, 3), round(ask + 0.2, 3), "afx:PRECHECK")
        out("status", "ok" if pc["ok"] else "precheck_ng")
        return 0 if pc["ok"] else 1
    if a.mode == "roundtrip":
        if not market.is_open():
            print("市場が閉まっているので試運転しない")
            return 0
        sid = f"SMOKE-{int(time.time())}"
        p = {"id": sid, "side": 1, "entry": ask, "stop": round(bid - 0.2, 3), "target": round(ask + 0.2, 3), "opened": time.time(), "key": "SMOKE"}
        smoke_cfg = dict(cfg, enabled=True, max_open=99)
        tr.cfg = smoke_cfg
        tr.guards = lambda: None
        tr.step([p], {}, set())
        time.sleep(5)
        tr.step([], {sid: {"exit": "", "result": "試運転の決済"}}, set())
        left = [x for x in b.positions() if x["ref"] == "afx:" + sid]
        print("試運転:", "建玉が残っている!" if left else "発注→約定→決済まで通った")
        save_log()
        return 1 if left else 0

    # ---- 見張り続ける
    deadline = time.time() + a.minutes * 60
    last_save, errs = time.time(), 0
    notified_err = False
    while time.time() < deadline:
        t0 = time.time()
        try:
            b.set_token(s.access())
            git_pull()
            cfg = load_cfg()
            tr.cfg = cfg
            ps, closed, sk = sys_inputs()
            r = tr.step(ps, closed, sk, market_open=market.is_open())
            if any(r.values()):
                save_log(); last_save = time.time()
            errs = 0
        except saxo.SaxoError as e:
            errs += 1
            print("Saxo の答えがエラー:", e)
            if e.status == 401 or "token refresh" in str(e):
                if not s.start():
                    out("status", "need_auth")
                    save_log()
                    return 0
        except Exception as e:
            errs += 1
            print("見張りのエラー:", type(e).__name__, str(e)[:300])
        if errs >= 5 and not notified_err:
            notify("⚠️ 練習用口座の見張りでエラーが続いています", f"5回続けて失敗。最後: {str(sys.exc_info()[1])[:300]}")
            notified_err = True
        if time.time() - last_save > 15 * 60:
            save_log(); last_save = time.time()
        if a.once:
            break
        time.sleep(max(5, float(cfg.get("poll_sec", 60)) - (time.time() - t0)))
    s.access()      # 引き継ぐ前に取り直して保存 (次の回に40分の余裕を残す)
    save_log()
    out("status", "handoff")
    return 0


if __name__ == "__main__":
    sys.exit(main())
