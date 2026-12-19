"""システムの保有中 (journal/positions.json) を練習用口座に写す。
決まり (config/autotrade.json):
- 写すのは、送った合図の取引だけ (記録だけの silent・利用者の取引 U・長期の流れ買い TF などは除く)。
  合図から max_age_min 分を過ぎた取引、見つけた時に利用者が見送り済み (仮) の取引、値段が合図から risk の max_adverse_r 倍より不利に動いた取引は新しく建てない
- 損切りは合図と同じ値段で証券会社に置く。利確は合図に本当の利確がある時だけ (+50円のような仮の値は置かない)
- システムが損切りを動かしたら証券会社の損切りも動かす。システムが決済したら成行で閉じる
- 1日の損失の上限 (システムの -3R の停止 + この口座の今日の -day_loss_r R)、同時に持つ数の上限、止めるスイッチ (enabled=false / flatten=true)
すべての発注・約定は journal/auto_orders.csv に残す (合図の値段・送った時の値段・約定値・ずれ)。口座の番号・金額は残さない"""
import os
import time

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
LOG = os.path.join(ROOT, "journal", "auto_orders.csv")
PREFIX = "afx:"
JST = 9 * 3600


def pips(x):
    return None if x is None else round(float(x) * 100, 1)


class Trader:
    def __init__(self, broker, cfg: dict, log_path: str = LOG, notify=None, guards=None, sleep=time.sleep):
        self.b, self.cfg, self.log_path = broker, cfg, log_path
        self.notify = notify or (lambda t, d: print("[通知]", t, d))
        self.guards = guards or (lambda: None)       # 新規を止める理由 (システムの1日の損失の上限など)。無ければ None
        self.sleep = sleep
        self.seen: dict[str, float] = {}             # 取引 id → この見張りで最初に見た時刻
        self._load_log()

    # ---- 記録
    def _load_log(self):
        self.rows = pd.read_csv(self.log_path).to_dict("records") if os.path.exists(self.log_path) and os.path.getsize(self.log_path) else []

    def log(self, event, sid="", **kw):
        from fxpred import jlog
        row = {"time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "env": self.b.env, "id": sid, "event": event,
               "side": "", "amount": "", "signal_price": "", "send_price": "", "fill_price": "", "slip_pips": "", "slip_send_pips": "",
               "stop": "", "target": "", "exit_price": "", "sys_exit": "", "R": "", "note": ""}
        row.update({k: v for k, v in kw.items() if k in row})
        jlog.append(self.log_path, row)
        self.rows.append(row)
        print(f"[auto] {event} {sid} " + " ".join(f"{k}={v}" for k, v in kw.items() if v not in ("", None)))
        return row

    def _ids(self, *events):
        return {str(r["id"]) for r in self.rows if r.get("event") in events and r.get("env") == self.b.env}

    def _last(self, sid, event):
        for r in reversed(self.rows):
            if str(r["id"]) == sid and r.get("event") == event and r.get("env") == self.b.env:
                return r
        return None

    def day_R(self, now) -> float:
        """この口座の、日本時間の今日に閉じた取引の合計 (R)"""
        day = time.strftime("%Y-%m-%d", time.gmtime(now + JST))
        tot = 0.0
        for r in self.rows:
            if r.get("env") != self.b.env or r.get("event") not in ("close", "broker_closed", "orphan_close"):
                continue
            try:
                t = pd.Timestamp(r["time_utc"], tz="UTC").timestamp()
                if time.strftime("%Y-%m-%d", time.gmtime(t + JST)) == day and str(r.get("R", "")) not in ("", "nan"):
                    tot += float(r["R"])
            except Exception:
                pass
        return tot

    # ---- 1回の見張り
    def step(self, sys_positions: list[dict], closed: dict, skipped: set, now: float | None = None, market_open: bool = True) -> dict:
        now = now or time.time()
        cfg = self.cfg
        mine = {p["ref"][len(PREFIX):]: p for p in self.b.positions() if str(p.get("ref", "")).startswith(PREFIX)}
        sysd = {p["id"]: p for p in sys_positions}
        opened = self._ids("open")
        done = self._ids("close", "broker_closed", "orphan_close", "open_fail")
        out = {"opened": 0, "closed": 0, "moved": 0}
        shut: set[str] = set()

        # 止めるスイッチ: 全部閉じる
        if cfg.get("flatten"):
            for sid, pos in mine.items():
                self._close(sid, pos, "止めるスイッチ (flatten)", sysd.get(sid), event="orphan_close")
                out["closed"] += 1
            return out

        for sid, pos in mine.items():
            p = sysd.get(sid)
            if p is None:                                    # システムが決済した (または見張りの一覧から外れた)
                self._close(sid, pos, closed.get(sid, {}).get("result", "システムが決済"), None, sys_row=closed.get(sid))
                out["closed"] += 1
                shut.add(sid)
                continue
            sl = next((o for o in pos.get("related", []) if "stop" in str(o.get("type", "")).lower()), None)
            want = round(float(p["stop"]), 3)
            if sl and sl.get("price") is not None and abs(float(sl["price"]) - want) >= 0.002:
                try:
                    bid, ask = self.b.price()
                    px = bid if pos["side"] == 1 else ask
                    if pos["side"] * (px - want) <= 0:       # 新しい損切りをもう越えている → すぐ閉じる (システムも損切りで閉じる場面)
                        self._close(sid, pos, "損切りの移動先を既に越えていた", p)
                        out["closed"] += 1
                        shut.add(sid)
                        continue
                    self.b.modify(sl["order_id"], sl.get("type") or "StopIfTraded", want, pos["amount"],
                                  "Sell" if pos["side"] == 1 else "Buy")
                    self.log("stop_move", sid, side=pos["side"], stop=want, note=f"{float(sl['price']):.3f}→{want:.3f}")
                    out["moved"] += 1
                except Exception as e:
                    self.log("error", sid, note=f"損切りの移動に失敗: {str(e)[:150]}")

        # 証券会社側で閉じた (損切り・利確に届いた)
        gone = [sid for sid in opened - done if sid not in mine]
        if gone:
            cl = {}
            try:
                cl = {c["open_pos_id"]: c for c in self.b.closed()}
            except Exception as e:
                print("決済済みの一覧を読めない:", e)
            for sid in gone:
                o = self._last(sid, "open") or {}
                c = cl.get(str(o.get("note", "")).split("pos=")[-1].split()[0]) if "pos=" in str(o.get("note", "")) else None
                self._record_exit(sid, o, c.get("close_price") if c else None, "broker_closed",
                                  "証券会社で損切り・利確に届いた" + ("" if c else " (決済値を読めなかった)"))

        # 新しく建てる
        why_stop = None
        if not cfg.get("enabled", False):
            why_stop = "スイッチが切れている (enabled=false)"
        elif not market_open:
            why_stop = "市場が閉まっている"
        elif self.day_R(now) <= -float(cfg.get("day_loss_r", 3)):
            why_stop = f"この口座の今日の損失が上限 (-{cfg.get('day_loss_r', 3)}R)"
        else:
            why_stop = self.guards()
        mine = {k: v for k, v in mine.items() if k not in shut}
        held = len(mine)
        for sid, p in sysd.items():
            if sid not in self.seen:
                self.seen[sid] = now
            if sid in opened or sid in done or self._last(sid, "skip"):
                continue
            reason = self._skip_reason(p, skipped, now, why_stop, held, mine)
            if reason is None:
                reason = self._open(sid, p)
                if reason is None:
                    out["opened"] += 1
                    held += 1
                    mine[sid] = {"side": p["side"]}
                    continue
            if reason != "_wait":
                self.log("skip", sid, side=p["side"], signal_price=p["entry"], stop=p["stop"], note=reason)
        return out

    def _skip_reason(self, p, skipped, now, why_stop, held, mine):
        cfg = self.cfg
        if p.get("silent"):
            return "記録だけの合図 (silent)"
        if p.get("key") in cfg.get("exclude_keys", []):
            return f"写さない作戦 ({p.get('key')})"
        age = now - float(p.get("opened", 0))
        if age > float(cfg.get("max_age_min", 15)) * 60:
            return f"合図から {age / 60:.0f}分たっている (上限 {cfg.get('max_age_min', 15)}分)"
        if p["id"] in skipped and self.seen.get(p["id"], now) >= now - 1:
            return "見つけた時に利用者が見送り済み (仮)"
        if why_stop:
            return "_wait" if why_stop == "市場が閉まっている" else why_stop
        if held >= int(cfg.get("max_open", 2)):
            return f"同時に持つ数の上限 ({cfg.get('max_open', 2)})"
        if any(m["side"] == -p["side"] for m in mine.values()):
            return "逆向きの取引を練習用口座で保有中"
        return None

    def _target(self, p):
        tg = p.get("target")
        if tg is None:
            return None
        d = p["side"] * (float(tg) - float(p["entry"]))
        return float(tg) if 0 < d <= float(self.cfg.get("max_tp_yen", 3.0)) else None   # +50円などの仮の値は置かない

    def _open(self, sid, p):
        side, entry, stop = int(p["side"]), float(p["entry"]), float(p["stop"])
        risk = abs(entry - stop)
        amount = int(self.cfg.get("amount", 1000))
        try:
            bid, ask = self.b.price()
        except Exception as e:
            self.log("error", sid, note=f"値段を読めない: {str(e)[:150]}")
            return "_wait"
        send = ask if side == 1 else bid
        exitpx = bid if side == 1 else ask
        if side * (exitpx - stop) <= 0:
            return f"今の値段 {exitpx:.3f} が損切り {stop:.3f} を越えている"
        if risk > 0 and side * (entry - send) / risk < -float(self.cfg.get("max_adverse_r", 0.5)):
            return f"合図の値段から不利に {abs(entry - send) * 100:.1f}pips 動いた (損切り幅の {self.cfg.get('max_adverse_r', 0.5)}倍まで)"
        tp = self._target(p)
        if tp is not None and side * (tp - send) <= 0:
            return "今の値段が利確を越えている"
        ref = PREFIX + sid
        pc = self.b.precheck(side, amount, stop, tp, ref)
        if not pc["ok"]:
            self.log("open_fail", sid, side=side, amount=amount, signal_price=entry, send_price=send, stop=stop, target=tp or "",
                     note=f"事前確認で断られた: {str(pc.get('detail'))[:150]}")
            self.notify("⚠️ 練習用口座: 発注の事前確認で断られた", f"{sid} {pc.get('status')} {str(pc.get('detail'))[:300]}")
            return "_wait"
        t0 = time.time()
        try:
            res = self.b.open(side, amount, stop, tp, ref)
        except Exception as e:
            self.log("open_fail", sid, side=side, amount=amount, signal_price=entry, send_price=send, stop=stop, target=tp or "",
                     note=f"発注に失敗: {str(e)[:150]}")
            self.notify("⚠️ 練習用口座: 発注に失敗", f"{sid}: {str(e)[:300]}")
            return "_wait"
        pos = None
        for _ in range(8):
            pos = next((x for x in self.b.positions() if x.get("ref") == ref), None)
            if pos:
                break
            self.sleep(1.5)
        fill = pos["open_price"] if pos else None
        slip = round(side * (fill - entry) * 100, 1) if fill else ""
        slip_s = round(side * (fill - send) * 100, 1) if fill else ""
        self.log("open", sid, side=side, amount=amount, signal_price=entry, send_price=send, fill_price=fill or "", slip_pips=slip,
                 slip_send_pips=slip_s, stop=stop, target=tp or "",
                 note=f"order={res.get('order_id')} pos={pos['pos_id'] if pos else '?'} 待ち{time.time() - t0:.1f}秒"
                      + ("" if pos else " 建玉をまだ確認できない"))
        self.notify("🤖 練習用口座で発注", f"{'買い' if side == 1 else '売り'} {sid}\n合図 {entry:.3f} / 約定 {fill if fill else '確認中'}"
                    f" (ずれ {slip if slip != '' else '?'} pips)\n損切り {stop:.3f}" + (f" / 利確 {tp:.3f}" if tp else " / 利確なし (追いかけ)"))
        return None

    def _close(self, sid, pos, why, p, sys_row=None, event="close"):
        try:
            bid, ask = self.b.price()
        except Exception:
            bid = ask = None
        try:
            self.b.close(pos)
        except Exception as e:
            self.log("error", sid, note=f"決済に失敗: {str(e)[:150]}")
            self.notify("⚠️ 練習用口座: 決済に失敗", f"{sid}: {str(e)[:300]}")
            return
        exitpx = None
        for _ in range(6):
            try:
                c = next((c for c in self.b.closed() if c["open_pos_id"] == pos["pos_id"]), None)
            except Exception:
                c = None
            if c and c.get("close_price") is not None:
                exitpx = float(c["close_price"])
                break
            self.sleep(1.0)
        if exitpx is None:
            exitpx = (bid if pos["side"] == 1 else ask)
            why += " (決済値は送った時の値段)"
        o = self._last(sid, "open") or {"side": pos["side"], "fill_price": pos["open_price"]}
        self._record_exit(sid, o, exitpx, event, why, sys_row=sys_row)

    def _record_exit(self, sid, o, exitpx, event, why, sys_row=None):
        side = int(float(o.get("side") or 0) or 1)
        fill = o.get("fill_price")
        R = ""
        try:
            fill = float(fill)
            risk = abs(fill - float(o.get("stop")))
            if exitpx is not None and risk > 0:
                R = round(side * (float(exitpx) - fill) / risk, 2)
        except Exception:
            pass
        sys_exit = (sys_row or {}).get("exit", "")
        self.log(event, sid, side=side, fill_price=o.get("fill_price", ""), exit_price=exitpx if exitpx is not None else "",
                 sys_exit=sys_exit, R=R, note=why)
        pp = ""
        try:
            pp = f" ({side * (float(exitpx) - float(fill)) * 100:+.1f}pips, {R:+.2f}R)"
        except Exception:
            pass
        self.notify("🤖 練習用口座で決済", f"{sid}: {why}\n決済 {exitpx}{pp}" + (f"\nシステムの記録の決済値 {sys_exit}" if sys_exit != "" else ""))
