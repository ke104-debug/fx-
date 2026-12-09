"""設定ミスの扱い (2026-12-04 利用者の指示: 設定ファイルや環境変数の値が不正なら、初期値で動かさず起動時にエラーで止める)。
GitHub Actions の各仕事 (5分監視・毎時の分析・夜の検証部屋) の最初に `python -m fxpred.config_check` を動かし、
1つでも不正があればその仕事を失敗で止める (点検部隊『全部の定期の仕事』が失敗を見つけて台帳に載せる)。
値を直すまで動かない方が、間違った設定で通知を出し続けるより安全"""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _load(name, errs):
    p = os.path.join(ROOT, "config", name)
    try:
        return json.load(open(p))
    except FileNotFoundError:
        errs.append(f"config/{name} が無い")
    except Exception as e:
        errs.append(f"config/{name} を読めない (JSON の書き間違い): {e}")
    return None


def _num(v, lo, hi, integer=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and not isinstance(v, int)):
        return False
    return lo <= v <= hi


def check() -> list[str]:
    errs = []
    ai = _load("ai.json", errs)
    if ai is not None:
        try:
            for who in ("groq", "gemini"):
                c = ai["retry_429"][who]
                if not _num(c["max_retries"], 0, 5, True):
                    errs.append(f"ai.json retry_429.{who}.max_retries は 0〜5 の整数: {c['max_retries']!r}")
                if not _num(c["wait_s"], 0.5, 120):
                    errs.append(f"ai.json retry_429.{who}.wait_s は 0.5〜120 秒: {c['wait_s']!r}")
                if not _num(c["max_wait_s"], 1, 300) or (_num(c["wait_s"], 0, 1e9) and c["max_wait_s"] < c["wait_s"]):
                    errs.append(f"ai.json retry_429.{who}.max_wait_s は wait_s 以上・300秒以下: {c['max_wait_s']!r}")
            if not isinstance(ai["light_first_groq"], list) or not all(isinstance(x, str) for x in ai["light_first_groq"]):
                errs.append("ai.json light_first_groq は文字の一覧")
            co, le = ai["council"], ai["lessons"]
            if not isinstance(co["enabled"], bool) or not isinstance(le["enabled"], bool):
                errs.append("ai.json council.enabled・lessons.enabled は true か false")
            if not _num(co["lessons_n"], 1, 20, True):
                errs.append(f"ai.json council.lessons_n は 1〜20 の整数: {co['lessons_n']!r}")
            if not _num(co["event_window_min"], 1, 600, True):
                errs.append(f"ai.json council.event_window_min は 1〜600 の整数: {co['event_window_min']!r}")
            if co.get("light") != "groq" or co.get("final_check") != "gemini":
                errs.append("ai.json council.light は groq、final_check は gemini (今の作りではこの組み合わせだけ)")
            if not _num(le["max_per_run"], 1, 50, True) or not _num(le["days_back"], 1, 60, True):
                errs.append("ai.json lessons.max_per_run (1〜50)・days_back (1〜60) は整数")
        except (KeyError, TypeError) as e:
            errs.append(f"ai.json に必要な項目が無い: {e}")
    rk = _load("risk.json", errs)
    if rk is not None:
        cp = rk.get("cap_pct")
        if not isinstance(cp, dict) or "default" not in cp:
            errs.append("risk.json cap_pct に default が無い")
        else:
            for k, v in cp.items():
                if not _num(v, 0.01, 3.0):
                    errs.append(f"risk.json cap_pct.{k} は 0.01〜3 (資金の%): {v!r}")
        au = rk.get("auto", {})   # 2026-12-09 張りの自動決定 (org/riskauto.py)
        for k in ("dd_target_pct", "dd_at_caps_pct", "halve_at_pct", "stop_at_pct"):
            if k in au and not _num(au[k], 1, 90):
                errs.append(f"risk.json auto.{k} は 1〜90 (%): {au[k]!r}")
        if au and not (_num(au.get("halve_at_pct", 15), 1, 90) and _num(au.get("stop_at_pct", 25), 1, 90)
                       and float(au.get("halve_at_pct", 15)) < float(au.get("stop_at_pct", 25))):
            errs.append("risk.json auto: halve_at_pct は stop_at_pct より小さくする")
    from . import scan
    known = set(scan.LABEL)
    live = _load("live.json", errs)
    stats = _load("strategy_stats.json", errs)
    if live is not None:
        nk = live.get("notify")
        if not isinstance(nk, list) or not nk:
            errs.append("live.json notify が空か一覧でない")
        else:
            bad = [k for k in nk if k not in known]
            if bad:
                errs.append(f"live.json notify に知らない作戦: {bad}")
            if stats is not None:
                miss = [k for k in nk if k not in stats.get("stats", {})]
                if miss:
                    errs.append(f"strategy_stats.json に通知する作戦の成績が無い: {miss}")
    orgs = _load("orgs.json", errs)
    if orgs is not None:
        for o, v in orgs.get("orgs", {}).items():
            bad = [k for k in v.get("keys", []) if k not in known]
            if bad:
                errs.append(f"orgs.json {o} に知らない作戦: {bad}")
    for name in ("notify.json", "filters.json", "org_mode.json", "roles.json", "user_closed.json"):
        if os.path.exists(os.path.join(ROOT, "config", name)):
            _load(name, errs)
    # 環境変数 (設定されている時だけ値を確かめる)
    env_num = {"FX_THRESHOLD": (0.0, 1.0, False), "FX_HORIZON": (1, 240, True), "FX_COST_PIPS": (0.0, 20.0, False),
               "FX_CAPITAL": (1, 10 ** 12, True), "GEMINI_DAILY_CAP": (1, 100000, True),
               "ACCOUNT_BALANCE": (1, 10 ** 11, False), "USUAL_UNITS": (0, 10 ** 8, True)}
    for k, (lo, hi, integer) in env_num.items():
        v = os.environ.get(k)
        if v is None or (k in ("ACCOUNT_BALANCE", "USUAL_UNITS") and v == ""):     # Secret が未登録だと空になる (未登録は通知に『未登録』と出すだけ)
            continue
        try:
            x = int(v) if integer else float(v)
            if not lo <= x <= hi:
                raise ValueError
        except ValueError:
            shown = "(値は出さない)" if k in ("ACCOUNT_BALANCE", "USUAL_UNITS") else repr(v)      # 口座の金額を公開のログに出さない
            errs.append(f"環境変数 {k} の値が不正 ({lo}〜{hi}{'の整数' if integer else ''}): {shown}")
    for k in ("FX_SCAN_STATE", "FX_GEMINI_STATE", "FX_STATE_FILE", "FX_RESEARCH_QUEUE", "FX_QUICK_STATE", "FX_ORG_CACHE", "FX_LEVELS",
              "FX_JOURNAL", "FX_INSPECT_STATE", "FX_HUNT_STATE", "FX_GROQ_BUDGET", "FX_GEMINI_BUDGET", "FX_FF_CACHE", "FX_DATA_DIR",
              "GROQ_MODEL", "GEMINI_MODEL"):
        v = os.environ.get(k)
        if v is not None and not v.strip():
            errs.append(f"環境変数 {k} が空 (使わないなら設定自体を消す)")
    try:
        from .org import money
        lo, hi = money.USER_RISK
        if not (0 < lo <= hi <= 10) or not 0 < money.DAY_R <= 20:
            errs.append(f"org/money.py の USER_RISK {money.USER_RISK}・DAY_R {money.DAY_R} が不正")
    except Exception as e:
        errs.append(f"org/money.py を読めない: {e}")
    return errs


def main() -> int:
    errs = check()
    if errs:
        for e in errs:
            print(f"::error::設定ミス: {e}")
        print(f"設定ミスが {len(errs)}件。初期値では動かさず、ここで止めます。値を直してから動かしてください")
        return 1
    print("設定の確認: OK")
    for k in ("ACCOUNT_BALANCE", "USUAL_UNITS"):      # 登録されているかだけ出す (値は出さない)
        if k in os.environ:
            print(f"Secret {k}: {'登録あり' if os.environ[k].strip() else '未登録'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
