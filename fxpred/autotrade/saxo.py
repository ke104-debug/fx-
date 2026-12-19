"""Saxo OpenAPI への接続。練習用 (SIM) だけ。本番 (LIVE) の接続先はここに書かない (利用者の承認が出てから足す)。
口座の番号・金額・鍵は記録やログに出さない (公開リポジトリ)。"""
import base64
import json
import time
import urllib.error
import urllib.parse
import urllib.request

AUTH_URL = "https://sim.logonvalidation.net/authorize"
TOKEN_URL = "https://sim.logonvalidation.net/token"
BASE_URL = "https://gateway.saxobank.com/sim/openapi"
UIC_USDJPY = 42
assert "/sim/" in BASE_URL and "sim." in TOKEN_URL, "SIM 以外の接続先は禁止"


class SaxoError(Exception):
    def __init__(self, status, body, what=""):
        super().__init__(f"{what} {status} {str(body)[:300]}")
        self.status, self.body = status, body


def http(method, url, headers=None, body=None, form=None, timeout=30):
    headers = dict(headers or {})
    data = None
    if form is not None:
        data = urllib.parse.urlencode(form).encode()
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    elif body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            return r.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode(errors="replace")
        try:
            return e.code, (json.loads(raw) if raw.strip() else {})
        except json.JSONDecodeError:
            return e.code, {"raw": raw[:500]}


def _brief(res: dict) -> dict:
    """鍵を含まない形で、断られた理由だけを残す (HTML の時は題名と本文の頭)"""
    if "raw" in res:
        import re
        t = re.sub(r"<[^>]+>", " ", res["raw"])
        return {"raw": " ".join(t.split())[:300]}
    return {k: v for k, v in res.items() if "token" not in k}


def _basic(app_key, secret):
    return "Basic " + base64.b64encode(f"{app_key}:{secret}".encode()).decode()


def refresh(app_key, secret, refresh_token) -> dict:
    """リフレッシュトークンで新しい鍵の組を得る。返す dict には obtained_at を足す。失敗は SaxoError"""
    st, res = http("POST", TOKEN_URL, headers={"Authorization": _basic(app_key, secret)},
                   form={"grant_type": "refresh_token", "refresh_token": refresh_token})
    if st not in (200, 201) or "access_token" not in res:
        raise SaxoError(st, _brief(res), "token refresh")
    res.setdefault("refresh_token", refresh_token)
    res["obtained_at"] = time.time()
    return res


def exchange_code(app_key, secret, code, redirect_uri) -> dict:
    st, res = http("POST", TOKEN_URL, headers={"Authorization": _basic(app_key, secret)},
                   form={"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri})
    if st not in (200, 201) or "access_token" not in res:
        raise SaxoError(st, _brief(res), "code exchange")
    res["obtained_at"] = time.time()
    return res


def r3(x):
    return round(float(x) + 1e-9, 3)


def _side(buysell) -> int:
    return 1 if str(buysell).lower().startswith("b") else -1


class Saxo:
    """engine が使う口座の操作。USD/JPY だけを扱う。ref は発注に付ける ExternalReference (システムの取引 id)"""
    env = "sim"

    def __init__(self, access_token):
        self.h = {"Authorization": f"Bearer {access_token}", "Accept": "application/json"}
        self.account_key = None
        self.raw = {}          # 最後に受け取った生の答え (うまく読めない時の調べ用。口座番号は記録に出さない)

    def set_token(self, access_token):
        self.h["Authorization"] = f"Bearer {access_token}"

    def _http(self, method, url, body=None):
        st, res = http(method, url, headers=self.h, body=body)
        if st == 429:            # 回数の制限 → 少し待って1回だけやり直す
            time.sleep(3)
            st, res = http(method, url, headers=self.h, body=body)
        return st, res

    def call(self, method, path, body=None, ok=(200, 201, 202, 204)):
        st, res = self._http(method, BASE_URL + path, body)
        if st not in ok:
            raise SaxoError(st, res, f"{method} {path.split('?')[0]}")
        return res

    # ---- 読み取り
    def account(self) -> dict:
        acc = self.call("GET", "/port/v1/accounts/me").get("Data", [])
        if not acc:
            raise SaxoError(200, "口座が無い", "accounts")
        self.account_key = acc[0]["AccountKey"]
        return {"currency": acc[0].get("Currency"), "n_accounts": len(acc)}

    def price(self) -> tuple[float, float]:
        q = self.call("GET", f"/trade/v1/infoprices?Uic={UIC_USDJPY}&AssetType=FxSpot&AccountKey={urllib.parse.quote(self.account_key)}"
                      "&FieldGroups=Quote").get("Quote") or {}
        if q.get("Bid") is None or q.get("Ask") is None:
            raise SaxoError(200, q, "price")
        return float(q["Bid"]), float(q["Ask"])

    def positions(self) -> list[dict]:
        d = self.call("GET", "/port/v1/positions/me?FieldGroups=PositionBase,PositionView&$top=200").get("Data", [])
        self.raw["positions"] = d
        out = []
        for p in d:
            b = p.get("PositionBase", {})
            if b.get("Uic") != UIC_USDJPY or not b.get("Amount"):
                continue
            amt = float(b["Amount"])
            rel = b.get("RelatedOpenOrders") or []
            out.append({"pos_id": str(p.get("PositionId") or b.get("PositionId")), "ref": b.get("ExternalReference") or "",
                        "side": 1 if amt > 0 else -1, "amount": abs(amt), "open_price": float(b.get("OpenPrice") or 0),
                        "source_order": str(b.get("SourceOrderId") or ""),
                        "related": [{"order_id": str(o.get("OrderId")), "type": o.get("OpenOrderType") or o.get("OrderType"),
                                     "price": o.get("OrderPrice")} for o in rel]})
        return out

    def orders(self) -> list[dict]:
        d = self.call("GET", "/port/v1/orders/me?$top=200").get("Data", [])
        self.raw["orders"] = d
        out = []
        for o in d:
            if o.get("Uic") != UIC_USDJPY:
                continue
            out.append({"order_id": str(o.get("OrderId")), "ref": o.get("ExternalReference") or "",
                        "type": o.get("OpenOrderType") or o.get("OrderType"), "price": o.get("Price") or o.get("OrderPrice"),
                        "amount": o.get("Amount"), "buysell": o.get("BuySell"), "position_id": str(o.get("RelatedPositionId") or ""),
                        "related_order": str(o.get("RelatedOpenOrders", [{}])[0].get("OrderId", "")) if o.get("RelatedOpenOrders") else ""})
        return out

    def closed(self) -> list[dict]:
        """決済済みの建玉 (今日の分)。証券会社側で損切り・利確に届いた時の決済値を知るのに使う"""
        d = self.call("GET", "/port/v1/closedpositions/me?FieldGroups=ClosedPosition&$top=200").get("Data", [])
        self.raw["closed"] = d
        out = []
        for c in d:
            cp = c.get("ClosedPosition", {})
            if cp.get("Uic") not in (None, UIC_USDJPY):
                continue
            out.append({"open_pos_id": str(cp.get("OpeningPositionId") or ""), "close_price": cp.get("ClosingPrice"),
                        "open_price": cp.get("OpenPrice"), "amount": cp.get("Amount"), "time": cp.get("ExecutionTimeClose")})
        return out

    # ---- 発注
    sl_type = "Stop"     # 2026-12-19 練習用口座の事前確認: FxSpot では StopIfTraded・StopIfBid は断られ、Stop が通った

    def _entry(self, side, amount, sl, tp, ref):
        body = {"AccountKey": self.account_key, "Uic": UIC_USDJPY, "AssetType": "FxSpot", "Amount": amount,
                "BuySell": "Buy" if side == 1 else "Sell", "OrderType": "Market",
                "OrderDuration": {"DurationType": "DayOrder"}, "ManualOrder": False, "ExternalReference": ref[:50]}
        kids = []
        exit_bs = "Sell" if side == 1 else "Buy"
        if sl is not None:
            kids.append({"AccountKey": self.account_key, "Uic": UIC_USDJPY, "AssetType": "FxSpot", "Amount": amount, "BuySell": exit_bs,
                         "OrderType": self.sl_type, "OrderPrice": r3(sl), "ManualOrder": False,
                         "OrderDuration": {"DurationType": "GoodTillCancel"}})
        if tp is not None:
            kids.append({"AccountKey": self.account_key, "Uic": UIC_USDJPY, "AssetType": "FxSpot", "Amount": amount, "BuySell": exit_bs,
                         "OrderType": "Limit", "OrderPrice": r3(tp), "ManualOrder": False,
                         "OrderDuration": {"DurationType": "GoodTillCancel"}})
        if kids:
            body["Orders"] = kids
        return body

    def precheck(self, side, amount, sl, tp, ref) -> dict:
        st, res = self._http("POST", BASE_URL + "/trade/v2/orders/precheck", self._entry(side, amount, sl, tp, ref))
        kids = [o.get("ErrorInfo") or o.get("PreCheckResult") for o in (res.get("Orders") or [])]
        return {"ok": st in (200, 201) and str(res.get("PreCheckResult", "Ok")) == "Ok" and not res.get("ErrorInfo")
                and all(k in (None, "Ok") for k in kids), "status": st,
                "detail": res.get("ErrorInfo") or res.get("PreCheckResult") or "", "related": kids}

    def open(self, side, amount, sl, tp, ref) -> dict:
        res = self.call("POST", "/trade/v2/orders", body=self._entry(side, amount, sl, tp, ref))
        return {"order_id": str(res.get("OrderId", "")), "related": [str(o.get("OrderId")) for o in res.get("Orders", [])]}

    def modify(self, order_id, order_type, price, amount, buysell) -> None:
        self.call("PATCH", "/trade/v2/orders", body={
            "AccountKey": self.account_key, "OrderId": order_id, "AssetType": "FxSpot", "Uic": UIC_USDJPY,
            "OrderType": order_type, "OrderPrice": r3(price), "Amount": amount, "BuySell": buysell,
            "OrderDuration": {"DurationType": "GoodTillCancel"}})

    def cancel(self, order_ids) -> None:
        if order_ids:
            self.call("DELETE", f"/trade/v2/orders/{','.join(order_ids)}?AccountKey={urllib.parse.quote(self.account_key)}")

    def close(self, pos) -> dict:
        """建玉を成行で閉じる。先に付いている損切り・利確の注文を取り消す (残すと逆向きの建玉ができる)"""
        self.cancel([o["order_id"] for o in pos.get("related", []) if o.get("order_id")])
        body = {"AccountKey": self.account_key, "Uic": UIC_USDJPY, "AssetType": "FxSpot", "Amount": pos["amount"],
                "BuySell": "Sell" if pos["side"] == 1 else "Buy", "OrderType": "Market",
                "OrderDuration": {"DurationType": "DayOrder"}, "ManualOrder": False, "PositionId": pos["pos_id"],
                "ExternalReference": ("close:" + pos.get("ref", ""))[:50]}
        st, res = self._http("POST", BASE_URL + "/trade/v2/orders", body)
        if st not in (200, 201):      # 建玉を指定した決済を受け付けない設定なら、指定なしの反対売買で閉じる
            body.pop("PositionId")
            res = self.call("POST", "/trade/v2/orders", body=body)
        return {"order_id": str(res.get("OrderId", ""))}
