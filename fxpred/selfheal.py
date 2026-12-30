"""自動復旧 (2026-12-30 利用者『Claudeが干渉しないとエラーが解決できないとか論外』)。それまでは見つけて知らせるだけで、直すのは毎回 Claude だった。
20分ごとに self-heal.yml が動かし、原因を考えなくても安全に戻せるものだけを直す。AI は使わない。売買の決まりは変えない。
  1. 見張りの停止: 5分監視・毎時の分析の記録が古ければ起動し直す (固まっている実行は止めてから)
  2. 仕事の失敗: やり直しても害の無い仕事だけ、1回だけやり直す (取引の登録は二重になるのでやり直さない)
  3. 記録・設定の破損: 読めない JSON を、git の履歴の中で最後に読めた版に戻す
  4. コードの故障: 新しい版が試験を2回続けて落ち、前の良い版が同じ環境で通る時だけ、前の良い版に戻す
直したこと・直せなかったことだけを Discord に送る。直せない例: 外のサービスの仕様変更、新しい種類の不具合、作戦の力が無くなること"""
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STATE = os.path.join(ROOT, "journal", "selfheal.json")
RERUN = ("AI_FX 作戦の進化", "AI_FX 短い取引の研究所 (休場中)", "AI_FX 週末の研究所", "AI_FX スキャルピングの毎週の研究")
CODE = ("fxpred", "config", "tests", "requirements.txt")
KEEP = ("config/lab_agenda.jsonl", "config/risk_state.json", "fxpred/selfheal.py")      # 利用者が書き足す・人が解除する・自分自身 は戻さない
TESTS = ("tests.test_selfheal", "tests.test_gain_watch", "tests.test_gotobi_strength", "tests.test_evolve", "tests.test_shortlab")
MODULES = ("quick", "positions", "live_tl", "gotobi_live", "mytrade", "sizing", "signal_audit", "scan", "evolve", "shortlab", "org.riskauto", "org.allocator", "org.money")
NAME = {"fx-auto.yml": "毎時の分析"}
WATCH = {"fx-quick.yml": ("5分監視", 25), "fx-auto.yml": ("記録を更新 2", 150)}


def sh(*a, cwd=ROOT, t=240):
    r = subprocess.run(a, cwd=cwd, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr).strip()


def gh(*a):
    return sh("gh", *a, "-R", os.environ.get("GITHUB_REPOSITORY", "ke104-debug/fx-"))


def load():
    try:
        return json.load(open(STATE))
    except Exception:
        return {}


# ---- 3. 記録・設定の破損
def _ok_json(txt):
    try:
        for ln in ([txt] if not txt.lstrip().startswith("//") else []):
            json.loads(ln)
        return True
    except ValueError:
        return False


def heal_json(root=ROOT, depth=60):
    """(直した, 直せなかった)"""
    done, bad = [], []
    for p in sorted(glob.glob(os.path.join(root, "journal", "*.json")) + glob.glob(os.path.join(root, "config", "*.json"))):
        if _ok_json(open(p, encoding="utf-8", errors="replace").read()):
            continue
        f = os.path.relpath(p, root)
        for c in sh("git", "log", f"-{depth}", "--format=%H", "--", f, cwd=root)[1].split():
            r = subprocess.run(["git", "show", f"{c}:{f}"], cwd=root, capture_output=True, text=True)
            if r.returncode == 0 and r.stdout.strip() and _ok_json(r.stdout):
                open(p, "w", encoding="utf-8").write(r.stdout)
                done.append(f"{f} を {c[:7]} の版に戻した")
                break
        else:
            bad.append(f"{f} が読めず、戻せる版も無い")
    return done, bad


# ---- 4. コードの故障
def code_id(root=ROOT, rev="HEAD"):
    return sh("git", "rev-parse", *[f"{rev}:{p}" for p in CODE], cwd=root)[1]


def check_code(root=ROOT) -> str:
    """'' なら良い。悪ければ最初の理由"""
    imp = "import importlib\n" + "\n".join(f"importlib.import_module('fxpred.{m}')" for m in MODULES)
    for cmd in ([sys.executable, "-m", "compileall", "-q", "fxpred"], [sys.executable, "-c", imp], [sys.executable, "-m", "fxpred.config_check"],
                *[[sys.executable, "-m", t] for t in TESTS if os.path.exists(os.path.join(root, *t.split(".")) + ".py")]):
        try:
            c, o = sh(*cmd, cwd=root)
        except subprocess.TimeoutExpired:
            c, o = 1, "時間切れ"
        if c:
            return f"{' '.join(cmd[1:3])[:60]}: {o[-240:]}"
    return ""


def heal_code(st, root=ROOT, check=check_code):
    now, head = code_id(root), sh("git", "rev-parse", "HEAD", cwd=root)[1]
    if st.get("good_code") == now:
        return [], []
    why = check(root)
    if not why:
        st.update(good_code=now, good_sha=head); st.pop("bad_code", None)
        return [], []
    if st.get("bad_code") != now:                              # 1回目は様子を見る (通信などのたまたまで戻さない)
        st["bad_code"] = now
        return [], []
    good = st.get("good_sha")
    if not good:
        return [], [f"コードの試験が落ちた。良かった版の記録が無いので戻せない: {why}"]
    with tempfile.TemporaryDirectory() as d:
        w = os.path.join(d, "g")
        sh("git", "worktree", "add", "-q", "--detach", w, good, cwd=root)
        old = check(w)
        sh("git", "worktree", "remove", "--force", w, cwd=root)
    if old:
        return [], [f"前の良い版も同じ試験で落ちる = コードではなく環境の問題。戻さない: {why}"]
    saved = {k: open(os.path.join(root, k), "rb").read() for k in KEEP if os.path.exists(os.path.join(root, k))}
    for p in CODE:
        sh("git", "rm", "-rqf", "--cached", "--ignore-unmatch", p, cwd=root)
        sh("git", "checkout", good, "--", p, cwd=root)
    for k, b in saved.items():
        open(os.path.join(root, k), "wb").write(b)
    # 新しい版で足されたファイルは消さない (読まれないので害が無く、作業が失われない)
    sh("git", "add", "-A", *[p for p in CODE if os.path.exists(os.path.join(root, p))], cwd=root)
    st.pop("bad_code", None); st["reverted"] = now
    return [f"コードを試験に通っていた {good[:7]} の版に戻した。落ちた理由: {why}"], []


# ---- 1. 見張りの停止・2. 仕事の失敗
def last_age(word) -> float:
    """その仕事が最後に記録を保存してから何分か"""
    o = sh("git", "log", "-300", "--format=%ct %s")[1]
    t = [int(x.split(" ", 1)[0]) for x in o.splitlines() if word in x]
    return (time.time() - max(t)) / 60 if t else 1e9


def heal_watch(st, is_open, age=last_age, run=gh):
    done, bad = [], []
    if not is_open:
        return done, bad
    for wf, (word, lim) in WATCH.items():
        a = age(word)
        word = NAME.get(wf, word)
        if a <= lim:
            st.setdefault("kick", {}).pop(wf, None)
            continue
        n = st.setdefault("kick", {}).get(wf, 0) + 1
        st["kick"][wf] = n
        for x in json.loads(run("run", "list", "--workflow", wf, "--status", "in_progress", "--json", "databaseId")[1] or "[]"):
            run("run", "cancel", str(x["databaseId"]))
        c, o = run("workflow", "run", wf, "--ref", "main")
        (done if c == 0 else bad).append(f"{word}が{a:.0f}分止まっていたので起動し直した ({n}回目)" if c == 0 else f"{word}を起動できない: {o[-160:]}")
        if n in (3, 12):
            bad.append(f"{word}を{n}回起動し直しても記録が増えない。人の確認が必要")
    return done, bad


def heal_runs(st, run=gh, now=None):
    done, bad = [], []
    now = now or time.time()
    o = run("run", "list", "--status", "failure", "--limit", "30", "--json", "databaseId,name,attempt,createdAt")[1]
    seen = st.setdefault("rerun", [])
    for r in json.loads(o or "[]"):
        t = time.mktime(time.strptime(r["createdAt"], "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
        if now - t > 6 * 3600 or r["databaseId"] in seen or r["name"] not in RERUN:
            continue
        seen.append(r["databaseId"])
        if r["attempt"] >= 2:
            bad.append(f"『{r['name']}』がやり直しても失敗した")
            continue
        c, e = run("run", "rerun", str(r["databaseId"]), "--failed")
        (done if c == 0 else bad).append(f"失敗した『{r['name']}』をやり直した" if c == 0 else f"『{r['name']}』をやり直せない: {e[-120:]}")
    st["rerun"] = seen[-100:]
    return done, bad


def main():
    from datetime import datetime, timezone
    st = load(); before = json.dumps(st, sort_keys=True); done, bad = [], []
    for nm, f in (("記録", heal_json), ("コード", lambda: heal_code(st)), ("見張り", lambda: heal_watch(st, _open())), ("仕事", lambda: heal_runs(st))):
        try:
            a, b = f(); done += a; bad += b
        except Exception as e:
            bad.append(f"自動復旧『{nm}』そのものの失敗: {str(e)[:160]}")
    fresh = [b for b in bad if b not in st.get("told", [])]                 # 同じ『直せない』を何度も送らない
    st["told"] = bad[-20:]
    if json.dumps(st, sort_keys=True) != before:
        json.dump(st, open(STATE, "w"), ensure_ascii=False, indent=1)
    stamp = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M}"
    if done or fresh:
        import pandas as pd
        from . import jlog, notify
        jlog.append(os.path.join(ROOT, "journal", "selfheal_log.csv"), pd.DataFrame([[stamp, "直した", x] for x in done] + [[stamp, "直せない", x] for x in fresh], columns=["time_utc", "kind", "what"]))
        notify.send("🔧 自動復旧" + ("" if not fresh else " (直せないものあり)"), "\n".join([f"✅ {x}" for x in done] + [f"❗ {x}" for x in fresh])[:1800], ops=True)
    print("直した", done, "直せない", bad)


def _open():
    from . import market
    return market.is_open() and market.since_open() * 60 > 40


if __name__ == "__main__":
    main()
