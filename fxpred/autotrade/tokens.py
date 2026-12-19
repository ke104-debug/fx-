"""認証の鍵 (リフレッシュトークン) の置き場所。
Saxo の練習用の鍵は 20分 (使う鍵) と 40分ほど (取り直す鍵) で切れ、取り直すたびに新しい鍵に変わる。
GitHub Actions の回をまたいで引き継ぐため、最新の鍵を暗号化して saxo-state ブランチ (中身は token.enc だけ) に置く。
暗号の鍵は SAXO_SIM_APP_SECRET から作る (公開リポジトリでも、Secrets を知らない人には読めない)。
最初の1回と、鎖が切れた時だけ、利用者がパソコンで取り直した鍵を Secret の SAXO_SIM_REFRESH_TOKEN に登録する"""
import base64
import hashlib
import json
import os
import subprocess
import time

BRANCH = "saxo-state"
FILE = "token.enc"


def _key(secret: str) -> bytes:
    return hashlib.sha256(("ai-fx-saxo-state-v1:" + secret).encode()).digest()


def encrypt(obj: dict, secret: str) -> str:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    nonce = os.urandom(12)
    ct = AESGCM(_key(secret)).encrypt(nonce, json.dumps(obj).encode(), b"saxo-state")
    return base64.b64encode(nonce + ct).decode()


def decrypt(blob: str, secret: str) -> dict:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    raw = base64.b64decode(blob)
    return json.loads(AESGCM(_key(secret)).decrypt(raw[:12], raw[12:], b"saxo-state"))


def fingerprint(token: str) -> str:
    """鍵そのものは出さず、同じ鍵かどうかだけ比べる印"""
    return hashlib.sha256(token.encode()).hexdigest()[:12] if token else ""


def _git(*a, inp=None, cwd=None):
    r = subprocess.run(["git", *a], input=inp, capture_output=True, text=True, cwd=cwd)
    if r.returncode:
        raise RuntimeError(f"git {a[0]}: {r.stderr.strip()[:200]}")
    return r.stdout.strip()


class BranchStore:
    """saxo-state ブランチに暗号文を1つだけ置く (毎回、親の無い1つのコミットで上書き。古い鍵の履歴を残さない)"""

    def __init__(self, secret: str, cwd: str | None = None):
        self.secret, self.cwd = secret, cwd

    def load(self) -> dict | None:
        try:
            _git("fetch", "-q", "--depth", "1", "origin", BRANCH, cwd=self.cwd)
            return decrypt(_git("show", f"FETCH_HEAD:{FILE}", cwd=self.cwd), self.secret)
        except Exception as e:
            print("saxo-state を読めない (最初の1回なら当然):", str(e)[:160])
            return None

    def save(self, state: dict) -> bool:
        try:
            blob = _git("hash-object", "-w", "--stdin", inp=encrypt(state, self.secret) + "\n", cwd=self.cwd)
            tree = _git("mktree", inp=f"100644 blob {blob}\t{FILE}\n", cwd=self.cwd)
            env_msg = f"saxo-state {time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime())} (暗号化した練習用の鍵だけ)"
            commit = subprocess.run(["git", "-c", "user.name=ai-fx-bot", "-c", "user.email=ai-fx-bot@users.noreply.github.com",
                                     "commit-tree", tree, "-m", env_msg], capture_output=True, text=True, cwd=self.cwd)
            if commit.returncode:
                raise RuntimeError(commit.stderr[:200])
            _git("push", "-q", "-f", "origin", f"{commit.stdout.strip()}:refs/heads/{BRANCH}", cwd=self.cwd)
            return True
        except Exception as e:
            print("saxo-state に保存できない:", str(e)[:200])
            return False


class MemoryStore:
    """試験用"""
    def __init__(self, state=None):
        self.state = state

    def load(self):
        return self.state

    def save(self, state):
        self.state = dict(state)
        return True
