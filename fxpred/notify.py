import json
import os
import urllib.request


def webhook_url() -> str | None:
    url = os.getenv("DISCORD_WEBHOOK_URL")
    path = os.path.expanduser("~/.config/discord-notify/webhook_url")
    if not url and os.path.exists(path):
        url = open(path).read().strip()
    return url


# システムの連絡 (相場の分析の結果ではないもの) は別の通知先へ (2026-12-03 利用者の指示: 点検やボスの督促などは別のチャンネルに)。
# 通知先は GitHub の Secrets の DISCORD_WEBHOOK_URL_OPS。未登録なら今までどおり相場のチャンネルに送る
OPS_WORDS = ("点検", "統括AI", "自動実行", "実行が失敗", "止まっています", "見張りから消えていた", "Groq", "Gemini", "無料枠",
             "データ監視", "台帳", "督促", "テスト通知", "保存に失敗", "ミスのない安定運用", "AI の研究室", "取得が止まっ", "朝の詳細")


def is_ops(title: str) -> bool:
    """題から、相場の分析の結果ではないシステムの連絡かどうか"""
    return any(w in title for w in OPS_WORDS)


def ops_url() -> str | None:
    return os.getenv("DISCORD_WEBHOOK_URL_OPS") or None


def _post(req, tries: int = 3) -> None:
    """Discord への送信。混雑 (429) ・Discord 側の失敗 (5xx)・つながらない時は少し待って最大3回 (2026-12-08 組織の問題⑨: 1回の失敗で合図が消えていた)。
    時間切れ (届いたか不明) は二重に送らないよう繰り返さない"""
    import socket
    import time as _t
    import urllib.error
    for i in range(tries):
        try:
            urllib.request.urlopen(req, timeout=15).read()
            return
        except urllib.error.HTTPError as e:
            if i + 1 >= tries or not (e.code == 429 or e.code >= 500):
                raise
            try:
                wait = float(e.headers.get("Retry-After") or 0)
            except ValueError:
                wait = 0
            print(f"[notify] Discord {e.code} → {max(wait, 2 * (i + 1)):.0f}秒後に送り直す")
            _t.sleep(min(max(wait, 2 * (i + 1)), 30))
        except urllib.error.URLError as e:
            if i + 1 >= tries or isinstance(e.reason, socket.timeout):
                raise
            print(f"[notify] Discord につながらない ({type(e.reason).__name__}) → 送り直す")
            _t.sleep(3 * (i + 1))


def send(title: str, description: str, color: int = 3447003, fields: list | None = None, ops: bool | None = None) -> None:
    if ops is None:
        ops = is_ops(title)
    url = (ops_url() if ops else None) or webhook_url()
    if not url:
        print("[notify] DISCORD_WEBHOOK_URL 未設定のため送信しません\n" + title + "\n" + description)
        return
    try:   # 通貨数・目標の金額は送る直前に入れる (口座の金額を公開のログ・記録に出さない。fxpred/sizing.py)
        from . import sizing
        description = sizing.fill(description)
    except Exception as e:
        print("(通貨数) エラー:", type(e).__name__)
    embed = {"title": title[:250], "description": description[:3900], "color": color}
    if fields:
        embed["fields"] = fields[:25]
    req = urllib.request.Request(url, data=json.dumps({"embeds": [embed]}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "fxpred"})
    try:
        _post(req)
    except Exception:
        _log("(送れず) " + title)      # 2026-12-24 見直し7: 送れなかったことも残す (12/21 の週末まとめが届いたかを後から確かめられなかった)
        raise
    _log(title)


def _log(title: str) -> None:
    try:   # 送った通知の記録 (点検部隊の問題探し: あるはずの通知が無い・同じ通知の繰り返しを探す)
        import os as _os, time as _tm
        p = _os.path.join(_os.path.dirname(__file__), "..", "journal", "notify_log.csv")
        new = not _os.path.exists(p)
        with open(p, "a") as f:
            if new:
                f.write("time_utc,title\n")
            f.write(f"{_tm.strftime('%Y-%m-%d %H:%M', _tm.gmtime())},{title[:120].replace(',', ' ').replace(chr(10), ' ')}\n")
    except Exception as e:
        print("通知の記録に失敗:", e)
