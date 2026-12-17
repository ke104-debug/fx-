#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Saxo OpenAPI SIM 試運転スクリプト（C-011 Stage 1: 全経路確認）

やること:
  1. 認可コードフロー（localhost:12345 でコード受信 → トークン交換 → リフレッシュ保存）
  2. ユーザー／口座／USD/JPY価格の取得
  3. 成行 1,000通貨の発注（プリチェック付き、SL/TP -20pips/+20pips を関連注文で同時発注）
  4. 約定・ポジション・注文状態の確認（シグナル価格と約定価格の差を記録）
  5. ポジション決済＋残注文キャンセル → フラット確認

安全装置:
  - 接続先は SIM（gateway.saxobank.com/sim）固定。LIVEには絶対に繋がない
  - AppSecret は標準入力（非表示）か環境変数 SAXO_SIM_APP_SECRET から読む。ファイルには保存しない
  - トークンは saxo_sim_tokens.json に保存する（このファイルは絶対にコミットしない）

前提:
  - SIMアプリ「ai-fx-sim-trade-0210」（取引可）を使う
  - 初回実行時はブラウザが開くので、SIMアカウントでログインして認可する

使い方:
  python saxo_sim_test.py            # 全経路（発注→決済まで）
  python saxo_sim_test.py --keep     # 決済せずポジションを残す（確認用）
  python saxo_sim_test.py --readonly # 認可と読み取りだけ（発注しない）
"""

import base64
import getpass
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import urllib.error
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

# ---------------------------------------------------------------- 設定
APP_KEY = os.environ.get("SAXO_SIM_APP_KEY", "dc0c038df9a44afaa9705b5f81728e1d")
REDIRECT_URI = "http://localhost:12345/redirect"
AUTH_URL = "https://sim.logonvalidation.net/authorize"
TOKEN_URL = "https://sim.logonvalidation.net/token"
BASE_URL = "https://gateway.saxobank.com/sim/openapi"  # SIM固定
UIC_USDJPY = 42
AMOUNT = 1000
SL_PIPS = 0.20   # USD/JPY: 20pips = 0.20円
TP_PIPS = 0.20
TOKEN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saxo_sim_tokens.json")

assert "/sim/" in BASE_URL, "SIM以外の接続先は禁止"

LOG = []


def log(event, data=None):
    rec = {"t": datetime.now(timezone.utc).isoformat(), "event": event, "data": data}
    LOG.append(rec)
    print(f"[{rec['t']}] {event}" + (f" :: {json.dumps(data, ensure_ascii=False)[:400]}" if data is not None else ""), flush=True)


def http(method, url, headers=None, body=None, form=None):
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
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read().decode()
            return r.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return e.code, parsed


# ---------------------------------------------------------------- 認可
def basic_auth_header(secret):
    return "Basic " + base64.b64encode(f"{APP_KEY}:{secret}".encode()).decode()


def get_secret():
    s = os.environ.get("SAXO_SIM_APP_SECRET")
    if s:
        return s
    return getpass.getpass("SIMアプリのAppSecretを入力（画面に表示されません）: ")


def save_tokens(tok):
    tok = dict(tok)
    tok["obtained_at"] = time.time()
    with open(TOKEN_FILE, "w", encoding="utf-8") as f:
        json.dump(tok, f)
    log("tokens_saved", {"expires_in": tok.get("expires_in")})


def load_tokens():
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, encoding="utf-8") as f:
            return json.load(f)
    return None


def refresh_tokens(tok, secret):
    status, res = http("POST", TOKEN_URL,
                       headers={"Authorization": basic_auth_header(secret)},
                       form={"grant_type": "refresh_token", "refresh_token": tok["refresh_token"]})
    if status == 200 and "access_token" in res:
        res.setdefault("refresh_token", tok["refresh_token"])
        save_tokens(res)
        log("token_refreshed")
        return res
    log("token_refresh_failed", {"status": status, "res": res})
    return None


def authorize(secret):
    """認可コードフロー: ローカルサーバーで code を受け取る"""
    result = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            if "code" in q:
                result["code"] = q["code"][0]
                self.send_response(200)
                self.end_headers()
                self.wfile.write("認可を受け付けました。このタブは閉じてよいです。".encode())
            else:
                result["error"] = q
                self.send_response(400)
                self.end_headers()
                self.wfile.write("code がありません".encode())

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 12345), Handler)
    state = base64.urlsafe_b64encode(os.urandom(9)).decode()
    url = AUTH_URL + "?" + urllib.parse.urlencode({
        "response_type": "code",
        "client_id": APP_KEY,
        "redirect_uri": REDIRECT_URI,
        "state": state,
    })
    print("\nブラウザでSIMアカウントにログインして認可してください:")
    print(url + "\n")
    webbrowser.open(url)
    server.handle_request()  # 1回だけ受信
    server.server_close()
    if "code" not in result:
        raise SystemExit(f"認可コードを取得できませんでした: {result}")
    log("auth_code_received")
    status, res = http("POST", TOKEN_URL,
                       headers={"Authorization": basic_auth_header(secret)},
                       form={"grant_type": "authorization_code",
                             "code": result["code"],
                             "redirect_uri": REDIRECT_URI})
    if status != 200 or "access_token" not in res:
        raise SystemExit(f"トークン交換に失敗: {status} {res}")
    save_tokens(res)
    log("token_obtained")
    return res


def ensure_token(secret):
    tok = load_tokens()
    if tok and "refresh_token" in tok:
        new = refresh_tokens(tok, secret)
        if new:
            return new
    return authorize(secret)


# ---------------------------------------------------------------- API
class Api:
    def __init__(self, access_token):
        self.h = {"Authorization": f"Bearer {access_token}", "Accept": "application/json"}

    def call(self, method, path, body=None):
        status, res = http(method, BASE_URL + path, headers=self.h, body=body)
        log(f"{method} {path}", {"status": status})
        return status, res


def r3(x):
    return round(float(x) + 1e-9, 3)


# ---------------------------------------------------------------- 本体
def main():
    keep = "--keep" in sys.argv
    readonly = "--readonly" in sys.argv
    secret = get_secret()
    tok = ensure_token(secret)
    api = Api(tok["access_token"])

    # --- 読み取り確認
    st, user = api.call("GET", "/root/v1/user")
    if st != 200:
        raise SystemExit(f"ユーザー取得に失敗: {st} {user}")
    log("user_ok", {"UserKey": user.get("UserKey")})

    st, acc = api.call("GET", "/port/v1/accounts/me")
    accounts = acc.get("Data", [])
    if st != 200 or not accounts:
        raise SystemExit(f"口座取得に失敗: {st} {acc}")
    account_key = accounts[0]["AccountKey"]
    log("account_ok", {"AccountKey": account_key, "Currency": accounts[0].get("Currency")})

    st, px = api.call("GET", f"/trade/v1/infoprices?Uic={UIC_USDJPY}&AssetType=FxSpot&AccountKey={account_key}")
    quote = (px.get("Quote") or {})
    bid, ask = quote.get("Bid"), quote.get("Ask")
    if st != 200 or bid is None:
        raise SystemExit(f"価格取得に失敗: {st} {px}")
    log("price_ok", {"Bid": bid, "Ask": ask})

    if readonly:
        log("readonly_done")
        return finish()

    # --- 発注（プリチェック → 本発注、SL/TP同時）
    sl_price = r3(bid - SL_PIPS)   # 買いのSLは Bid 基準で下
    tp_price = r3(bid + TP_PIPS)
    entry = {
        "AccountKey": account_key,
        "Uic": UIC_USDJPY,
        "AssetType": "FxSpot",
        "Amount": AMOUNT,
        "BuySell": "Buy",
        "OrderType": "Market",
        "OrderDuration": {"DurationType": "DayOrder"},
        "ToOpenClose": "ToOpen",
        "ManualOrder": False,
        "Orders": [
            {"Uic": UIC_USDJPY, "AssetType": "FxSpot", "Amount": AMOUNT,
             "BuySell": "Sell", "OrderType": "StopIfTraded", "OrderPrice": sl_price,
             "OrderDuration": {"DurationType": "GoodTillCancel"}},
            {"Uic": UIC_USDJPY, "AssetType": "FxSpot", "Amount": AMOUNT,
             "BuySell": "Sell", "OrderType": "Limit", "OrderPrice": tp_price,
             "OrderDuration": {"DurationType": "GoodTillCancel"}},
        ],
    }
    st, pre = api.call("POST", "/trade/v2/orders/precheck", body=entry)
    log("precheck", pre)
    if st not in (200, 201):
        # 関連注文なしで再プリチェック（切り分け）
        entry_single = {k: v for k, v in entry.items() if k != "Orders"}
        st2, pre2 = api.call("POST", "/trade/v2/orders/precheck", body=entry_single)
        log("precheck_single", pre2)
        raise SystemExit(f"プリチェック失敗（関連注文付き {st} / 単体 {st2}）。上のログを確認")

    signal_price = ask
    st, placed = api.call("POST", "/trade/v2/orders", body=entry)
    log("order_placed", placed)
    if st not in (200, 201):
        raise SystemExit(f"発注に失敗: {st} {placed}")

    # --- 約定・ポジション確認
    position = None
    for _ in range(10):
        time.sleep(1.5)
        st, pos = api.call("GET", "/port/v1/positions/me?FieldGroups=PositionBase,PositionView")
        for p in pos.get("Data", []):
            base = p.get("PositionBase", {})
            if base.get("Uic") == UIC_USDJPY and base.get("Amount", 0) != 0:
                position = p
                break
        if position:
            break
    if not position:
        raise SystemExit("ポジションが確認できません（約定していない可能性）")
    base = position["PositionBase"]
    fill_price = base.get("OpenPrice")
    log("position_confirmed", {
        "PositionId": base.get("PositionId"),
        "Amount": base.get("Amount"),
        "OpenPrice": fill_price,
        "signal_price(Ask)": signal_price,
        "diff_pips": (round((fill_price - signal_price) * 100, 2) if fill_price else None),
    })

    st, ords = api.call("GET", "/port/v1/orders/me")
    open_orders = [o for o in ords.get("Data", []) if o.get("Uic") == UIC_USDJPY]
    log("open_orders", {"count": len(open_orders),
                          "types": [o.get("OrderType") or (o.get("OpenOrder") or {}).get("OrderType") for o in open_orders]})

    if keep:
        log("keep_position", {"PositionId": base.get("PositionId")})
        return finish()

    # --- 決済（反対売買）＋残注文キャンセル
    pid = base.get("PositionId")
    close_body = {
        "AccountKey": account_key,
        "Uic": UIC_USDJPY,
        "AssetType": "FxSpot",
        "Amount": AMOUNT,
        "BuySell": "Sell",
        "OrderType": "Market",
        "OrderDuration": {"DurationType": "DayOrder"},
        "PositionId": pid,
    }
    st, closed = api.call("POST", "/trade/v2/orders", body=close_body)
    log("close_order", {"status": st, "res": closed})

    st, ords = api.call("GET", "/port/v1/orders/me")
    for o in ords.get("Data", []):
        oid = o.get("OrderId") or (o.get("OpenOrder") or {}).get("OrderId")
        ouic = o.get("Uic") or (o.get("OpenOrder") or {}).get("Uic")
        if oid and ouic == UIC_USDJPY:
            st2, res2 = api.call("DELETE", f"/trade/v2/orders/{oid}?AccountKey={urllib.parse.quote(account_key)}")
            log("order_cancelled", {"OrderId": oid, "status": st2})

    time.sleep(2)
    st, pos = api.call("GET", "/port/v1/positions/me")
    remain = [p for p in pos.get("Data", []) if p.get("PositionBase", {}).get("Uic") == UIC_USDJPY
              and p.get("PositionBase", {}).get("Amount", 0) != 0]
    log("final_check", {"remaining_positions": len(remain)})
    if remain:
        print("警告: ポジションが残っています。ポータルで確認してください。")
    else:
        print("\n=== 試運転完了: 発注→SL/TP→決済→フラット確認まで全経路OK ===")
    return finish()


def finish():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       f"saxo_sim_test_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(LOG, f, ensure_ascii=False, indent=1)
    print(f"ログ: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
