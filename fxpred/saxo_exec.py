"""サクソ OpenAPI 発注実行系 (C-011 試作)。

設計: docs/saxo_execution_design.md
- 既定の接続先は SIM。LIVE は SAXO_ENV=live と SAXO_ALLOW_LIVE=1 の両方がある時だけ (オーナー承認事項)
- 自動売買は readiness.stability を満たすまで本番では使わない (CLAUDE.md)
- 判断ロジック・シグナル生成には触らない。Signal を受け取って発注するだけ
- 認証情報は環境変数 (GitHub Secrets / ローカル) からだけ読む。コードと記録に値を書かない
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

JST = timezone(timedelta(hours=9))
ENDPOINTS = {
    "sim": ("https://gateway.saxobank.com/sim/openapi", "https://sim.logonvalidation.net/token"),
    "live": ("https://gateway.saxobank.com/openapi", "https://live.logonvalidation.net/token"),
}
UICS = {"USDJPY": 42}
MIN_AMOUNT = 1000
NO_ENTRY_JST = (4, 8)          # 4:00〜7:59 はスプレッド拡大 (60銭) のため新規禁止
DAILY_STOP_R = -3.0            # CLAUDE.md: 1日 -3R で当日の新規をすべて止める
TOKEN_MARGIN_S = 120           # 期限の2分前に更新
FILL_WAIT_S = 20
STATE_DIR = os.environ.get("SAXO_STATE_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "journal", "saxo"))
KILL_FILE = os.environ.get("SAXO_KILL_FILE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "saxo_kill"))


class ExecError(Exception):
    pass


class Blocked(ExecError):
    """安全装置で発注しなかった (異常ではない)"""


@dataclass
class Signal:
    pair: str
    side: str          # "Buy" / "Sell"
    amount: int
    sl: float          # 価格
    tp: float          # 価格
    risk_r: float = 1.0
    ref: str = ""      # シグナルID (ExternalReference に入れて突き合わせる)


@dataclass
class Result:
    status: str                       # filled / partial / unfilled / blocked / error
    detail: str = ""
    order_id: str = ""
    position_id: str = ""
    filled: float = 0.0
    log: list = field(default_factory=list)


def environment() -> str:
    env = os.environ.get("SAXO_ENV", "sim")
    if env == "live" and os.environ.get("SAXO_ALLOW_LIVE") != "1":
        raise ExecError("LIVE はオーナー承認 (SAXO_ALLOW_LIVE=1) がないと使えない")
    if env not in ENDPOINTS:
        raise ExecError(f"不明な接続先: {env}")
    return env


# ------------------------------------------------------------------ 通信
def http(method, url, headers=None, body=None, form=None, timeout=20):
    data = None
    headers = dict(headers or {})
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    elif form is not None:
        data = urllib.parse.urlencode(form).encode()
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw[:300].decode(errors="replace")}
    except (urllib.error.URLError, TimeoutError) as e:
        return 0, {"error": type(e).__name__}


class Tokens:
    """リフレッシュトークンで access_token を保つ。値は環境変数とローカルの状態ファイルだけに置く。"""

    def __init__(self, token_url, transport=http, now=time.time):
        self.url, self.t, self.now = token_url, transport, now
        self.path = os.path.join(STATE_DIR, "tokens.json")   # .gitignore 対象
        self.tok = self._load()

    def _load(self):
        try:
            with open(self.path) as f:
                return json.load(f)
        except Exception:
            rt = os.environ.get("SAXO_REFRESH_TOKEN")
            return {"refresh_token": rt, "expires_at": 0} if rt else {}

    def _save(self):
        os.makedirs(STATE_DIR, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.tok, f)
        os.chmod(self.path, 0o600)

    def access(self) -> str:
        if self.tok.get("access_token") and self.tok.get("expires_at", 0) - self.now() > TOKEN_MARGIN_S:
            return self.tok["access_token"]
        if not self.tok.get("refresh_token"):
            raise ExecError("トークンがない: tools/saxo_sim_test.py で認可を通してから SAXO_REFRESH_TOKEN を設定する")
        key, secret = os.environ.get("SAXO_APP_KEY"), os.environ.get("SAXO_APP_SECRET")
        if not key or not secret:
            raise ExecError("SAXO_APP_KEY / SAXO_APP_SECRET が未設定")
        auth = base64.b64encode(f"{key}:{secret}".encode()).decode()
        st, res = self.t("POST", self.url, headers={"Authorization": f"Basic {auth}"},
                         form={"grant_type": "refresh_token", "refresh_token": self.tok["refresh_token"]})
        if st not in (200, 201) or "access_token" not in res:
            raise ExecError(f"トークン更新に失敗 (status {st})")
        self.tok = {"access_token": res["access_token"],
                    "refresh_token": res.get("refresh_token", self.tok["refresh_token"]),
                    "expires_at": self.now() + int(res.get("expires_in", 1200))}
        self._save()
        return self.tok["access_token"]


# ------------------------------------------------------------------ 安全装置
def day_file(now):
    return os.path.join(STATE_DIR, f"day-{now.astimezone(JST):%Y%m%d}.json")


def day_state(now):
    try:
        with open(day_file(now)) as f:
            return json.load(f)
    except Exception:
        return {"realized_r": 0.0, "orders": []}


def record_r(r: float, now=None):
    """決済で確定した R を当日分に足す (決済の監視側から呼ぶ)"""
    now = now or datetime.now(JST)
    s = day_state(now)
    s["realized_r"] = round(s["realized_r"] + r, 4)
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(day_file(now), "w") as f:
        json.dump(s, f, ensure_ascii=False)


def check_guards(sig: Signal, now: datetime, open_positions: int):
    if os.path.exists(KILL_FILE) or os.environ.get("SAXO_KILL") == "1":
        raise Blocked("キルスイッチが入っている")
    h = now.astimezone(JST).hour
    if NO_ENTRY_JST[0] <= h < NO_ENTRY_JST[1]:
        raise Blocked("早朝 4:00〜7:59 JST は新規発注禁止 (スプレッド拡大)")
    if day_state(now)["realized_r"] <= DAILY_STOP_R:
        raise Blocked(f"当日の損失が {DAILY_STOP_R}R に達した")
    if sig.pair not in UICS:
        raise Blocked(f"未対応の通貨ペア {sig.pair}")
    if sig.side not in ("Buy", "Sell") or sig.amount < MIN_AMOUNT or sig.amount % MIN_AMOUNT:
        raise Blocked("売買方向か数量が不正 (1,000通貨単位)")
    if (sig.side == "Buy" and not sig.sl < sig.tp) or (sig.side == "Sell" and not sig.sl > sig.tp):
        raise Blocked("損切りと利確の位置が逆")
    if open_positions > 0:
        raise Blocked("同じペアの建玉が残っている (1ペア1建玉)")


# ------------------------------------------------------------------ 実行
class Executor:
    def __init__(self, transport=http, now=lambda: datetime.now(JST), sleep=time.sleep, notify=None):
        env = environment()
        self.base, token_url = ENDPOINTS[env]
        self.env = env
        self.t, self.now, self.sleep = transport, now, sleep
        self.tokens = Tokens(token_url, transport)
        self.notify = notify or _notify
        self.account_key = None

    def call(self, method, path, body=None):
        h = {"Authorization": f"Bearer {self.tokens.access()}", "Accept": "application/json"}
        st, res = self.t(method, self.base + path, headers=h, body=body)
        if st == 401:   # 期限切れの取りこぼし: 1回だけ更新してやり直す
            self.tokens.tok["expires_at"] = 0
            h["Authorization"] = f"Bearer {self.tokens.access()}"
            st, res = self.t(method, self.base + path, headers=h, body=body)
        if st == 0 or st >= 500:
            raise ExecError(f"API障害 {method} {path} (status {st})")
        return st, res

    def account(self):
        if not self.account_key:
            st, res = self.call("GET", "/port/v1/accounts/me")
            data = res.get("Data") or []
            if st != 200 or not data:
                raise ExecError("口座が取れない")
            self.account_key = data[0]["AccountKey"]
        return self.account_key

    def positions(self, uic):
        st, res = self.call("GET", "/port/v1/positions/me?FieldGroups=PositionBase")
        return [p for p in res.get("Data", []) if p.get("PositionBase", {}).get("Uic") == uic]

    def execute(self, sig: Signal) -> Result:
        now = self.now()
        uic = UICS.get(sig.pair)
        try:
            check_guards(sig, now, len(self.positions(uic)) if uic else 0)
            acc = self.account()
            close_side = "Sell" if sig.side == "Buy" else "Buy"
            gtc = {"DurationType": "GoodTillCancel"}
            body = {
                "AccountKey": acc, "Uic": uic, "AssetType": "FxSpot", "BuySell": sig.side,
                "Amount": sig.amount, "OrderType": "Market", "ManualOrder": False,
                "OrderDuration": {"DurationType": "DayOrder"}, "ExternalReference": sig.ref[:50],
                "Orders": [
                    {"AccountKey": acc, "Uic": uic, "AssetType": "FxSpot", "BuySell": close_side,
                     "Amount": sig.amount, "OrderType": "StopIfTraded", "OrderPrice": sig.sl,
                     "ManualOrder": False, "OrderDuration": gtc},
                    {"AccountKey": acc, "Uic": uic, "AssetType": "FxSpot", "BuySell": close_side,
                     "Amount": sig.amount, "OrderType": "Limit", "OrderPrice": sig.tp,
                     "ManualOrder": False, "OrderDuration": gtc},
                ],
            }
            st, pre = self.call("POST", "/trade/v2/orders/precheck", body)
            if st != 200 or pre.get("ErrorInfo"):
                raise ExecError(f"事前チェックで拒否: {pre.get('ErrorInfo', {}).get('ErrorCode', st)}")
            st, placed = self.call("POST", "/trade/v2/orders", body)
            oid = str(placed.get("OrderId", ""))
            if st not in (200, 201) or not oid:
                raise ExecError(f"発注に失敗 (status {st})")
            res = self._confirm(uic, sig, oid)
        except Blocked as e:
            res = Result("blocked", str(e))
        except ExecError as e:
            res = Result("error", str(e))
        self._journal(sig, res, now)
        if res.status != "blocked" or "キルスイッチ" not in res.detail:
            self.notify(f"[サクソ {self.env}] {sig.pair} {sig.side} {res.status}", res.detail or res.order_id)
        return res

    def _confirm(self, uic, sig, oid) -> Result:
        deadline = FILL_WAIT_S
        while deadline > 0:
            pos = self.positions(uic)
            if pos:
                amt = abs(float(pos[0]["PositionBase"].get("Amount", 0)))
                pid = str(pos[0].get("PositionId", ""))
                if amt >= sig.amount:
                    return Result("filled", f"約定 {amt:g}通貨", oid, pid, amt)
                # 部分約定: 関連注文は元の数量のままなので、残りは取り消して建玉分だけ残す
                self._cancel(oid)
                return Result("partial", f"部分約定 {amt:g}/{sig.amount}。残りを取消、SL/TPの数量を要確認", oid, pid, amt)
            self.sleep(2)
            deadline -= 2
        self._cancel(oid)
        return Result("unfilled", f"{FILL_WAIT_S}秒で約定せず取消", oid)

    def _cancel(self, oid):
        try:
            self.call("DELETE", f"/trade/v2/orders/{oid}?AccountKey={urllib.parse.quote(self.account())}")
        except ExecError:
            pass

    def _journal(self, sig, res, now):
        os.makedirs(STATE_DIR, exist_ok=True)
        s = day_state(now)
        s["orders"].append({"t": now.isoformat(), "ref": sig.ref, "pair": sig.pair, "side": sig.side,
                            "amount": sig.amount, "status": res.status, "detail": res.detail,
                            "order_id": res.order_id})
        with open(day_file(now), "w") as f:
            json.dump(s, f, ensure_ascii=False)


def _notify(title, text):
    try:
        from . import notify
        notify.send(title, text, ops=True)
    except Exception as e:
        print("[saxo_exec] 通知できず:", type(e).__name__, title, text)
