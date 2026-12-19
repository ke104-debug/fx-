#!/usr/bin/env python3
"""Saxo 練習用 (SIM) 口座の鍵を、利用者のパソコンで取り直す (最初の1回と、鍵の鎖が切れた時だけ)。
標準の Python だけで動く。鍵はファイルに保存しない。

使い方 (パソコンのターミナルで):
  python tools/saxo_sim_auth.py
  1. SIM アプリの AppSecret を聞かれるので貼り付ける (画面には出ない)
  2. ブラウザが開くので、Saxo の練習用 (SIM) のアカウントでログインして許可する
  3. 鍵 (リフレッシュトークン) が出る。GitHub CLI (gh) が使えれば、そのまま Secret 登録と自動発注の起動まで行う
     使えなければ、出た鍵を GitHub の Settings → Secrets and variables → Actions の SAXO_SIM_REFRESH_TOKEN に登録し、
     Actions の『練習用口座の自動発注』を Run workflow で起動する (鍵は40分ほどで切れるので、その間に)
接続先は SIM だけ。本番 (LIVE) には繋がない"""
import base64
import getpass
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

APP_KEY = os.environ.get("SAXO_SIM_APP_KEY", "dc0c038df9a44afaa9705b5f81728e1d")
REDIRECT_URI = "http://localhost:12345/redirect"
AUTH_URL = "https://sim.logonvalidation.net/authorize"
TOKEN_URL = "https://sim.logonvalidation.net/token"
BASE_URL = "https://gateway.saxobank.com/sim/openapi"
REPO = "ke104-debug/fx-"
assert "/sim/" in BASE_URL


def post_token(secret, form):
    req = urllib.request.Request(TOKEN_URL, data=urllib.parse.urlencode(form).encode(), method="POST", headers={
        "Authorization": "Basic " + base64.b64encode(f"{APP_KEY}:{secret}".encode()).decode(),
        "Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"鍵の受け取りに失敗: {e.code} {e.read().decode()[:300]}")


def get_code():
    got = {}

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            got.update({k: v[0] for k, v in q.items()})
            self.send_response(200 if "code" in q else 400)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(("OK. このタブは閉じてよいです。ターミナルに戻ってください。" if "code" in q else "code がありません").encode())

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 12345), H)
    state = base64.urlsafe_b64encode(os.urandom(9)).decode()
    url = AUTH_URL + "?" + urllib.parse.urlencode({"response_type": "code", "client_id": APP_KEY, "redirect_uri": REDIRECT_URI, "state": state})
    print("\nブラウザで Saxo の練習用 (SIM) アカウントにログインして許可してください。開かない時は下の URL を開く:\n" + url + "\n")
    webbrowser.open(url)
    while "code" not in got and "error" not in got:
        srv.handle_request()
    srv.server_close()
    if got.get("state") != state or "code" not in got:
        raise SystemExit(f"許可を受け取れませんでした: {dict((k, v) for k, v in got.items() if k != 'code')}")
    return got["code"]


def check(access):
    req = urllib.request.Request(BASE_URL + "/port/v1/accounts/me", headers={"Authorization": f"Bearer {access}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        n = len(json.loads(r.read().decode()).get("Data", []))
    print(f"練習用口座の読み取り OK (口座 {n}件)")


def main():
    secret = os.environ.get("SAXO_SIM_APP_SECRET") or getpass.getpass("SIM アプリの AppSecret を貼り付けて Enter (画面には出ません): ").strip()
    tok = post_token(secret, {"grant_type": "authorization_code", "code": get_code(), "redirect_uri": REDIRECT_URI})
    check(tok["access_token"])
    rt = tok["refresh_token"]
    gh = shutil.which("gh")
    if gh and subprocess.run([gh, "auth", "status"], capture_output=True).returncode == 0:
        ans = input(f"GitHub CLI で {REPO} に Secret を登録し、自動発注を起動しますか? [y/N]: ").strip().lower()
        if ans == "y":
            subprocess.run([gh, "secret", "set", "SAXO_SIM_REFRESH_TOKEN", "-R", REPO], input=rt, text=True, check=True)
            if input("AppSecret も SAXO_SIM_APP_SECRET として登録しますか (未登録なら y)? [y/N]: ").strip().lower() == "y":
                subprocess.run([gh, "secret", "set", "SAXO_SIM_APP_SECRET", "-R", REPO], input=secret, text=True, check=True)
            subprocess.run([gh, "workflow", "run", "saxo-sim.yml", "-R", REPO], check=True)
            print("登録して起動しました。数分後に Discord の運用チャンネルか Actions の画面で確かめてください。")
            return 0
    print("\n下の1行が鍵です。GitHub の Secret SAXO_SIM_REFRESH_TOKEN に貼り付けて登録してください (40分ほどで切れます):\n")
    print(rt)
    print(f"\n登録したら https://github.com/{REPO}/actions/workflows/saxo-sim.yml で Run workflow を押してください。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
