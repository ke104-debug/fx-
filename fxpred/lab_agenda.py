"""週末の研究所の課題の列 (2026-12-24 利用者『週末研究に毎週研究する課題を決めよう。固定された課題+俺が指定した課題やaiが決めた課題』『7個だとすぐ終わるんじゃね』)。
研究と記録だけ。合図・通知・売買の決まり・重み・張りは変えない。注文も出さない。

課題は config/lab_agenda.jsonl の1つだけ。1行 = 1つの課題。
- 利用者が足す: ファイルの一番下に、調べたいことを日本語で1行書くだけ (JSON でなくてよい)。または python -m fxpred.lab_agenda add "調べたいこと"
- 状態: 未着手 → 途中 → 答え済み / 記録待ち (件数がたまったら自動で答える) / 作る必要あり (今のメニューでは計算できない) / まとめた (固定の課題に入れた古いお題) / 止める
- 順番: 利用者の課題 → やり直し (結果が疑わしい古いお題) → 固定の5つ → AI の課題 → 機械が作った課題 → 偽の相場での確かめ
- 1つ終わったら次へ。途中で止まっても、試し1つごとの記録 (journal/lab_agenda_trials.csv) から続ける

数の決まり: 計算時間ではなく『試す数』に上限を置く (設定の行)。試すほど合格の線が上がり、同じ23年からまぐれを拾いやすくなるため。
見せかけを防ぐ決まり・封印した期間は fxpred/lab_tests.py。記録から答える課題は fxpred/lab_records.py。スキャルピングの研究は fxpred/scalp_weekly.py (ここは結果を読むだけ)。
使い方: python -m fxpred.lab_agenda run --minutes 40 / plan (試さずに課題だけ足す) / add "..." / section / check"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd

from . import jlog, lab_tests as lt

J = lt.J
FILE, LOG, REPORT = J("config", "lab_agenda.jsonl"), J("journal", "lab_agenda_log.csv"), J("reports", "lab_agenda.md")
FIELDS = {"K1": "スキャルピング", "K2": "合図の答え合わせ", "K3": "負けと取り逃し", "K4": "レンジ相場", "K5": "AIとニュース", "": "その他"}
OPEN = ("未着手", "途中")
RANK = {"利用者": 0, "やり直し": 1, "固定": 2, "Claude": 2, "AI": 3, "機械": 4}
KEYS = ["id", "状態", "持ち主", "分野", "問い", "答えの条件", "答え", "更新", "件数", "必要", "毎週", "計算", "疑い", "メモ"]
DEFAULT = {"id": "設定", "1週末に試す数": 400, "利用者の課題のための残し": 80, "1回に試す数": 90, "AIが1週末に足す課題": 12, "偽の相場の確かめ": 2}
SAVE = ["config/lab_agenda.jsonl", "journal/lab_agenda_trials.csv", "journal/lab_agenda_log.csv", "journal/lab_reserve.csv", "reports/lab_agenda.md",
        "journal/ai_review.csv", "journal/groq_usage.csv", "journal/groq_tokens.csv", "journal/gemini_usage.csv", "journal/gemma_usage.csv"]


def quota(cf, key, week):
    """その週末の枠。連休など特別に増やす週は、設定の行の『連休の枠』で上書きする (増やした分だけ合格の線も自動で上がる)"""
    return cf.get("連休の枠", {}).get(week, {}).get(key, cf[key])


# ------------------------------------------------------------------ 課題のファイル
def _new_id(have, head):
    n = 1
    while f"{head}{n}" in have:
        n += 1
    return f"{head}{n}"


def load() -> tuple[dict, list[dict]]:
    """(設定, 課題)。JSON でない行は、利用者が書いた課題として受け取る。同じ id が2行ある時 (同時に保存された時) は、止める > 新しい方を使う"""
    cf, by, plain = dict(DEFAULT), {}, []
    for ln in open(FILE, encoding="utf-8"):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        try:
            q = json.loads(ln)
            assert isinstance(q, dict)
        except Exception:
            plain.append(ln.lstrip("-・ 　").strip()); continue
        if q.get("id") == "設定":
            cf.update(q); continue
        if not q.get("問い"):
            continue
        i = q.get("id") or _new_id(by, "U"); q["id"] = i
        o = by.get(i)
        if o is None or q.get("状態") == "止める" or (o.get("状態") != "止める" and str(q.get("更新") or "") > str(o.get("更新") or "")):
            by[i] = q
    old = {_norm(q["問い"]) for q in by.values()} | {_norm(q.get("元の文") or "") for q in by.values()}
    for p in plain:
        if len(p) >= 4 and _norm(p) not in old:
            old.add(_norm(p)); i = _new_id(by, "U"); by[i] = {"id": i, "状態": "未着手", "持ち主": "利用者", "問い": p[:300], "元の文": p[:300]}
    for q in by.values():
        q.setdefault("状態", "未着手"); q.setdefault("持ち主", "利用者"); q.setdefault("分野", "")
        q.setdefault("答えの条件", "決めた通り数を全部試し、合格の線を越えるものがあるかが分かったら" if "試し" in (q.get("計算") or {}) or not q.get("計算") else "件数がたまり、まぐれと見分けが付いたら")
    return cf, list(by.values())


def _norm(s):
    return "".join(str(s).split()).rstrip("。?？か")


def save(cf, qs):
    order = lambda q: {**{k: q[k] for k in KEYS if q.get(k) not in (None, "")}, **{k: v for k, v in q.items() if k not in KEYS and v not in (None, "")}}
    tmp = FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("# 週末の研究所の課題の列。調べたいことは、一番下に日本語で1行書くだけで足せます (次の回が受け取って先頭に並べます)\n")
        f.write(json.dumps(cf, ensure_ascii=False) + "\n")
        for q in qs:
            f.write(json.dumps(order(q), ensure_ascii=False) + "\n")
    os.replace(tmp, FILE)


def add(text, owner="利用者", field="", tests=None):
    cf, qs = load()
    if any(_norm(q["問い"]) == _norm(text) for q in qs):
        print("同じ課題がもうある"); return
    i = _new_id({q["id"] for q in qs}, "U" if owner == "利用者" else "C")
    qs.append({"id": i, "状態": "未着手", "持ち主": owner, "分野": field, "問い": text, "更新": _stamp(), **({"計算": {"試し": tests}} if tests else {})})
    save(cf, qs); print(f"{i} を足した: {text}")


def _now():
    return pd.Timestamp.now(tz="UTC")


def _stamp(t=None):
    return f"{(t or _now()):%Y-%m-%d %H:%M}"


def _week(now=None):
    from .scalp_weekly import week_of
    return week_of(now or _now())


def _log() -> pd.DataFrame:
    return pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame(columns=["time_utc", "week", "id", "owner", "field", "question", "verdict", "answer", "tests"])


NOT_PRICE = ("ニュース", "金利", "出来高", "注文", "指標の結果", "指標の予想", "発言", "介入", "ドルインデックス", "株")      # 値段の足だけでは答えられない言葉


# ------------------------------------------------------------------ AI (Gemini → Groq の無料枠。1回の実行で多くて2回)
RULE = """使ってよい試しは文字1行: 入り方|足|時間帯|流れ|決済|場面
足: 5分 / 15分 / 1時間。時間帯: {win}。流れ: {flt}
決済: {ex}
場面: 無しか、+ でつなぐ。同じ[ ]の中からは1つだけ: {cond}
入り方: {sig}
入り方の後ろに (直前6本にMACDの0越え) のように付けると、別の合図が先に出ていた時だけになる。
例: 2σ逆張り|15分|運用|なし|損1.5・利1|レンジ+静か
値段の足だけで計算する。出来高・金利・ニュース・注文の量は使えない。"""


def _rule(ctx):
    ax = {}
    for k, v in lt.COND.items():
        ax.setdefault(v, []).append(k)
    return RULE.format(win=" / ".join(lt.WIN), flt=" / ".join(lt.FLT), ex=" / ".join(lt.wl.EXITS), cond=" ".join("[" + ", ".join(v) + "]" for v in ax.values()), sig="、".join(lt.menu(ctx)))


def _ask(prompt):
    from .org import gem, groq
    try:
        r = gem.call("次の課題", prompt, quiet=True) or groq.call("次の課題", prompt)
    except Exception as e:
        print("(AI) エラー:", type(e).__name__, str(e)[:100]); return None
    return r if isinstance(r, dict) else None


def _valid(ts, ctx, near=None):
    """使える試しだけ (書き方が正しい・疑わしい入り方でない・ほとんど同じ試しが無い)"""
    out, bad, menu = [], [], set(lt.menu(ctx))
    for t in ts if isinstance(ts, list) else []:
        try:
            s = lt.parse(t)
            if s["sig"] not in menu or (s["with"] and s["with"] not in menu):
                raise ValueError(f"入り方『{s['sig']}』は使えない")
            k, n = lt.key(s), lt.near(s)
            if k in out or (near is not None and n in near):
                raise ValueError("ほとんど同じものを試した")
            out.append(k)
        except Exception as e:
            bad.append(str(e)[:60])
    return out[:12], bad


def translate(qs, ctx) -> None:
    """言葉だけの課題を、計算できる形にする。できないものは『作る必要あり』へ"""
    todo = [q for q in qs if q["状態"] in OPEN and not q.get("計算")]
    if not todo:
        return
    todo = sorted(todo, key=lambda q: RANK.get(q["持ち主"], 5))[:4]
    r = _ask("ドル円の研究の助手。下の課題を、23年の足で確かめる試しに直す。1つの課題に6〜12個。問いに答えるのに要る比べ方 (例: その場面と逆の場面) も入れる。\n" + _rule(ctx)
             + "\nこの形で確かめられない課題は、無理に近いものへ置き換えず \"できない理由\" を書く。\n課題:\n" + "\n".join(f"{q['id']}: {q['問い']}" for q in todo)
             + '\nJSON だけ: {"課題": [{"id": "U1", "試し": ["..."], "できない理由": ""}]}')
    if not r:
        for q in todo:
            q["メモ"] = "AI の無料枠が空くのを待っている"
        print("(言葉の課題) AI が答えない。次の回にもう一度"); return
    got = {str(x.get("id")): x for x in r.get("課題", []) if isinstance(x, dict)}
    for q in todo:
        x = got.get(q["id"])
        if not x:
            continue
        ok, bad = _valid(x.get("試し"), ctx)
        no = next((w for w in NOT_PRICE if w in q["問い"]), None)
        if no:                              # AI が無理に近い形へ置き換えても、答えたことにしない
            q.update(状態="作る必要あり", メモ=str(x.get("できない理由") or f"『{no}』は値段の足だけでは調べられない")[:120], 更新=_stamp())
        elif len(ok) >= 2:
            q["計算"] = {"試し": ok}; q.pop("メモ", None)
        elif x.get("できない理由"):
            q.update(状態="作る必要あり", メモ=str(x["できない理由"])[:120], 更新=_stamp())
        else:
            q["直し"] = int(q.get("直し", 0)) + 1
            if q["直し"] >= 3:
                q.update(状態="作る必要あり", メモ="AI が計算できる形に直せなかった", 更新=_stamp())


def ai_topics(qs, ctx, near, cf, week) -> int:
    """これまでの答えを読んで次の課題を足す。封印した期間の結果と、封印前の数字が混ざった古いお題・スキャルピングの答えは渡さない"""
    mine = [q for q in qs if q["持ち主"] == "AI"]
    if sum(q["状態"] in OPEN for q in mine) >= 4 or sum(str(q.get("週")) == week for q in mine) >= cf["AIが1週末に足す課題"]:
        return 0
    done = [q for q in qs if q["状態"] == "答え済み" and q["持ち主"] in ("固定", "AI", "機械", "利用者", "やり直し", "Claude") and not q["id"].startswith(("K1", "旧"))]
    done = sorted(done, key=lambda q: str(q.get("更新")))[-16:]
    if not done:
        return 0
    r = _ask("ドル円の研究者。下は今までに答えが出た問い。続きとして確かめる価値のある問いを4つ考え、それぞれ4〜8個の試しで答えを出せる形にする。\n"
             "決まり: なぜそうなるかの理由を先に考える。数字だけを少しずつ変える試しは出さない。試しは問いにそのまま答えるものにし、比べたい2つ (例: 静かと荒い) を両方入れる。答えが『いいえ』でも役に立つ問いにする。\n" + _rule(ctx)
             + "\n分野: K3 負けと取り逃し / K4 レンジ相場 / K5 AIとニュース\n答えが出た問い:\n" + "\n".join(f"- [{q['分野']}] {q['問い']} → {str(q.get('答え'))[:110]}" for q in done)
             + '\nこの形で計算できない大事な問いは "試し" を空にして "作り方" を60字で書く。\nJSON だけ: {"課題": [{"分野": "K4", "問い": "40字以内の疑問文", "理由": "40字", "試し": ["..."], "作り方": ""}]}')
    n, have = 0, {_norm(q["問い"]) for q in qs}
    for x in (r or {}).get("課題", [])[:5]:
        if not isinstance(x, dict) or not x.get("問い") or _norm(x["問い"]) in have:
            continue
        ok, bad = _valid(x.get("試し"), ctx, near)
        q = {"id": _new_id({z["id"] for z in qs}, "A"), "持ち主": "AI", "分野": x.get("分野") if x.get("分野") in FIELDS else "", "問い": str(x["問い"])[:80],
             "理由": str(x.get("理由", ""))[:80], "週": week, "更新": _stamp(), "答えの条件": "決めた通り数を全部試し、合格の線を越えるものがあるかが分かったら"}
        no = next((w for w in NOT_PRICE if w in q["問い"]), None)
        if no:
            q.update(状態="作る必要あり", メモ=str(x.get("作り方") or f"『{no}』は値段の足だけでは調べられない")[:120])
        elif len(ok) >= 3:
            q.update(状態="未着手", 計算={"試し": ok}); near |= {lt.near(lt.parse(t)) for t in ok}
        elif x.get("作り方") and not x.get("試し") and sum(z["状態"] == "作る必要あり" and z["持ち主"] == "AI" for z in qs) < 15:
            q.update(状態="作る必要あり", メモ=str(x["作り方"])[:120])
        else:
            print("(AI の課題) 使えない:", x["問い"], bad[:2]); continue
        qs.append(q); have.add(_norm(q["問い"])); n += 1
    print(f"(AI の課題) {n}個を足した")
    return n


# ------------------------------------------------------------------ 機械が作る課題 (AI の枠が無い時も列を切らさない)
AXES = {"相場": ["上昇トレンド", "下降トレンド", "レンジ"], "荒さ": ["荒い", "静か"], "時間": ["東京", "ロンドン", "NY"], "位置": ["24時間の端から戻る", "24時間の端へ向かう", "24時間の真ん中"],
        "前日": ["前日の値幅の中", "前日の値幅の外"], "今日": ["今日まだ動いていない", "今日もう動いた"], "勢い": ["1時間の勢いに付く", "1時間の勢いに逆らう"], "暦": ["五十日", "五十日以外"]}
AXQ = {"相場": "上がる相場・下がる相場・レンジのどれなら勝てるか", "荒さ": "荒い時と静かな時のどちらで勝てるか", "時間": "東京・ロンドン・NYのどれで勝てるか", "位置": "1日の値幅のどこで出た時なら勝てるか",
       "前日": "前日の値幅の中と外のどちらで勝てるか", "今日": "その日もう動いた後か動く前か、どちらで勝てるか", "勢い": "直前1時間の勢いに付くか逆らうか、どちらで勝てるか", "暦": "五十日とそれ以外で差があるか"}


def machine_topic(qs, ctx, near, tr, week, field) -> dict | None:
    """入り方1つ × 場面の種類1つ を、まだ試していないものから選ぶ。選ぶ時に見るのは作る期間 (2015年まで) の成績だけ"""
    menu = [m for m in lt.menu(ctx) if "上昇・下降" not in m]
    good = {}
    if len(tr):
        x = tr.dropna(subset=["build"]); good = x.groupby(x.key.str.split("|").str[0]).build.max().to_dict()
    rng = np.random.default_rng(int(pd.Timestamp(week).value // 10 ** 9) + len(qs))
    cand = [(sig, tf, ax) for sig in menu for tf in ("5分", "15分", "1時間") for ax in AXES if not (field == "K4" and ax == "相場")]
    w = np.array([1.0 + 4 * max(good.get(c[0], 0), 0) * 10 for c in cand]); used = {q.get("組") for q in qs}
    for i in rng.choice(len(cand), len(cand), replace=False, p=w / w.sum()):
        sig, tf, ax = cand[i]
        name = f"{field}|{lt.group(sig)}|{tf}|{ax}"
        if name in used:
            continue
        extra = "レンジ+" if field == "K4" else ""
        ts = [f"{sig}|{tf}|運用|なし|{e}|{extra}{c}" for c in AXES[ax] for e in (("損1.5・利1", "損1・利1.5") if field == "K4" else ("損1・2Rで建値・追4", "損1.5・利1"))]
        ok, _ = _valid(ts, ctx, near)
        if len(ok) >= max(3, len(ts) - 1):
            return {"id": _new_id({z["id"] for z in qs}, "M"), "状態": "未着手", "持ち主": "機械", "分野": field, "問い": ("レンジの時、" if field == "K4" else "") + f"{tf}足の{sig}は、{AXQ[ax]}",
                    "計算": {"試し": ok}, "組": name, "週": week, "更新": _stamp(), "答えの条件": "場面ごとに2つの決済を試し、合格の線を越えるものがあるかが分かったら"}
    return None


# ------------------------------------------------------------------ 1つの課題に答える
def _best_words(d: pd.DataFrame, line) -> str:
    b = d.sort_values("t_ex", ascending=False).iloc[0]
    s = f"一番ましなのは『{lt.words(b.key)}』で、確かめる期間の平均 {b.check:+.2f}R、力の目安 {b.t_ex:.1f}、合格は {line:.1f}"
    se = b.sd / np.sqrt(b.n_check)
    hi = b.check - b.base + 1.64 * se
    return s + ("。大きな力は無いとみてよい" if hi < 0.06 else "。小さな力まで無いとは、この回数では言えない")


def answer_tests(q, d: pd.DataFrame, line) -> tuple[str, str]:
    ok = d[d.verdict.isin(["合格", "見込みあり", "不合格"])]
    if not len(ok):
        return "回数不足", f"{len(d)}通りとも取引の回数が足りず、判断できない"
    p, m = ok[ok.verdict == "合格"], ok[ok.verdict == "見込みあり"].sort_values("t_ex", ascending=False)
    if len(p):
        b = p.sort_values("t_ex", ascending=False).iloc[0]
        return "はい", f"はい。{len(ok)}通りのうち{len(p)}通りが合格の線を越えた。一番は『{lt.words(b.key)}』で、確かめる期間の平均 {b.check:+.2f}R、勝率 {b.win_check:.0%}"
    if len(m):
        b = m.iloc[0]
        return "見込みどまり", f"まだ言えない。見込みは{len(m)}通りあるが、合格の線 {line:.1f} に届かない。一番は『{lt.words(b.key)}』で、確かめる期間の平均 {b.check:+.2f}R、力の目安 {b.t_ex:.1f}" + ("。ただし入り方ではなく、場面と向きの力" if isinstance(b.get("note"), str) and b["note"].startswith("入り方ではなく") else "")
    return "いいえ", f"いいえ。{len(ok)}通り試して、基準に届いたものは無い。{_best_words(ok, line)}"


def close(q, verdict, words, tests, now, week, state="答え済み"):
    q.update(状態=state, 答え=words, 更新=_stamp(now), 判定=verdict); q.pop("メモ", None)
    jlog.append(LOG, {"time_utc": _stamp(now), "week": week, "id": q["id"], "owner": q["持ち主"], "field": q.get("分野", ""), "question": q["問い"], "verdict": verdict, "answer": words, "tests": tests})
    print(f"◆ {q['id']} [{verdict}] {q['問い']} → {words}", flush=True)


class Runner:
    def __init__(self, m1, minutes, cf, qs, now=None, ai=True, push=False):
        self.m1, self.cf, self.qs, self.ai, self.push = m1, cf, qs, ai, push
        self.now, self.t0, self.end = now or _now(), time.time(), time.time() + minutes * 60
        self.week, self.ctx, self._full, self._px, self._saved = _week(self.now), lt.Ctx(lt.open_part(m1)), None, None, time.time()
        tr = lt.trials()
        self.tr = tr[tr.time_utc.notna()] if len(tr) else tr
        self.past = sum(lt.n_past().values())
        self.seen = dict(zip(tr.sig_id, tr.key)) if len(tr) else {}
        self.near = lt.old_near() | {lt.near(lt.parse(k)) for k in [*(tr.key if len(tr) else []), *(t for q in qs for t in (q.get("計算") or {}).get("試し", []))]}      # 試したものと、列で待っているもの
        self.run_n = 0

    left = property(lambda s: s.end - time.time())

    def counted(self, d=None):
        d = self.tr if d is None else d
        return int((~d.verdict.isin(["同じ取引", "回数不足"])).sum()) if len(d) else 0

    def week_n(self):
        return self.counted(self.tr[self.tr.week == self.week]) if len(self.tr) else 0

    def line(self):
        return lt.line_for(self.past + self.counted())

    def room(self, q):
        """この課題にまだ試せる数"""
        cap = quota(self.cf, "1週末に試す数", self.week) - (0 if q["持ち主"] == "利用者" else self.cf["利用者の課題のための残し"])
        return cap - self.week_n() if q["持ち主"] == "利用者" else min(cap - self.week_n(), quota(self.cf, "1回に試す数", self.week) - self.run_n)

    def px(self):
        if self._px is None:
            from .lab_topics import price_series
            self._px = price_series(self.m1)
        return self._px

    def full(self):
        if self._full is None:
            self._full = lt.Ctx(self.m1[self.m1.index < lt.SEAL1])
        return self._full

    def checkpoint(self, force=False):
        save(self.cf, self.qs)
        if self.push and (force or time.time() - self._saved > 600):
            write_report(self.cf, self.qs, self.now)
            subprocess.run(["bash", "tools/save.sh", f"週末の研究所の課題 途中 {_stamp()}", *SAVE], cwd=J(), check=False, timeout=300)
            self._saved = time.time()

    # ---- 試し
    def do_tests(self, q) -> bool:
        """1つの課題の試しを順に。時間か数が切れたら途中で止めて True (続きは次の回)"""
        ts = [lt.key(lt.parse(t)) for t in q["計算"]["試し"]]
        have = self.tr[self.tr.qid == q["id"]] if len(self.tr) else self.tr
        todo = [t for t in ts if t not in set(have.key)] if len(have) else ts
        for t in todo:
            if self.left < 75 or self.room(q) <= 0:
                q.update(状態="途中", 更新=_stamp())
                return False
            old = self.tr[(self.tr.key == t) & self.tr.verdict.isin(["合格", "見込みあり", "不合格", "回数不足"])] if len(self.tr) else self.tr
            if len(old):                      # 別の課題で同じ試しが済んでいる: 数えずに写す
                r = {**old.iloc[-1].to_dict(), "copied": True}
            else:
                try:
                    r = lt.evaluate(self.ctx, t, self.line(), self.seen)
                except ValueError as e:
                    r = {"verdict": "回数不足", "note": str(e)[:80]}
                if r["verdict"] == "同じ取引":  # 名前だけ違う同じ取引: 前の結果を写す
                    o = self.tr[self.tr.key == r["note"]]
                    r = {**(o.iloc[-1].to_dict() if len(o) else r), "copied": True, "note": f"『{r['note']}』と同じ取引"}
                else:
                    self.seen[r.get("sig_id")] = t; self.run_n += r["verdict"] != "回数不足"
            row = {**r, "time_utc": _stamp(), "week": self.week, "qid": q["id"], "key": t}
            if r.get("copied"):
                row["result"], row["verdict"] = r["verdict"], "同じ取引"
            jlog.append(lt.TRIALS, {k: row.get(k) for k in TCOLS})
            self.tr = pd.concat([self.tr, pd.DataFrame([row])], ignore_index=True) if len(self.tr) else pd.DataFrame([row])
            self.near.add(lt.near(lt.parse(t)))
            print(f"  {q['id']} {t}: {row.get('result') or row['verdict']} 作る {row.get('build')} 確かめ {row.get('check')} t {row.get('t_ex')}", flush=True)
        d = self.tr[self.tr.qid == q["id"]].drop_duplicates("key", keep="last").copy()
        if "result" in d:
            d["verdict"] = d.result.where(d.result.notna(), d.verdict)
        ln = self.line()
        v, w = answer_tests(q, d, ln)
        for r in d[d.verdict == "合格"].itertuples():        # 封印した期間は、合格の線を越えたものだけ。結果は答えの文に書かない (AI が読むため)
            o = lt.open_reserve(self.full(), r.key, q["id"], self.now)
            print("  (封印を開けた)", o)
        close(q, v, w, len(d), self.now, self.week)
        return True

    def do_record(self, q):
        from . import lab_records as lr
        try:
            r = lr.FUNCS[q["計算"]["記録"]]({"ctx": self.ctx, "px": self.px, "now": self.now, "week": self.week})
        except Exception as e:
            import traceback; traceback.print_exc()
            r = lr.R(False, f"計算でエラー ({type(e).__name__})")
        q["見た週"], q["見た時"] = self.week, _stamp()
        if not r["done"]:
            if q["状態"] != "答え済み":
                q.update(状態="記録待ち", メモ=r["words"], 件数=r["n"], 必要=r["need"], 更新=_stamp())
            return
        if q["状態"] == "答え済み" and not q.get("毎週") and r["n"] < 2 * int(q.get("件数") or 0):
            return                              # 前に答えた時から件数が倍になっていなければ、答え直さない
        q["件数"] = r["n"]
        close(q, "記録", r["words"], 0, self.now, self.week)

    def do_fake(self, q):
        """日の順番を混ぜた偽の相場で、この週末と同じ試しをする。本物と同じくらい見込みが出るなら、その見込みはまぐれか1日の中の癖"""
        w = self.tr[(self.tr.week == self.week) & self.tr.verdict.isin(["合格", "見込みあり", "不合格"])].drop_duplicates("key")
        if len(w) < 60 or not w.verdict.isin(["合格", "見込みあり"]).any():       # 本物に見込みが無ければ、比べる意味が無い
            return False
        from .weekend_lab import fake_m1
        c = lt.Ctx(fake_m1(lt.open_part(self.m1), int(pd.Timestamp(self.week).value // 10 ** 9) % 10 ** 6 + int(q["id"][1:])))
        n = k = 0
        for t in w.key:
            if self.left < 75:
                break
            r = lt.evaluate(c, t, self.line()); n += r["verdict"] in ("合格", "見込みあり", "不合格"); k += r["verdict"] in ("合格", "見込みあり")
        real = int(w.head(n).verdict.isin(["合格", "見込みあり"]).sum())
        close(q, "確かめ", f"同じ{n}通りを試すと、見込みありは本物の相場で{real}個、日の順番を混ぜた偽の相場で{k}個。" + ("本物の見込みも、まぐれや1日の中の癖の分が大きい" if k * 2 >= real else "本物の方がはっきり多い"), 0, self.now, self.week)
        return True

    # ---- 列を進める
    def queue(self):
        """今できる課題を順に。固定の5つは、分野ごとに1つずつ順番に回す"""
        rank, out = {}, []
        for q in self.qs:                       # この週末に答えた数から数え始める (同じ分野ばかり先に進めない)
            if "試し" in (q.get("計算") or {}) and q["持ち主"] in ("固定", "Claude") and q["状態"] == "答え済み" and str(q.get("更新")) >= getattr(self, "week", _week()):
                rank[q.get("分野", "")] = rank.get(q.get("分野", ""), 0) + 1
        for q in self.qs:
            c = q.get("計算") or {}
            if q["状態"] not in OPEN or "試し" not in c or self.room(q) <= 0:
                continue
            f = q.get("分野", "") if q["持ち主"] in ("固定", "Claude") else ""
            rank[f] = rank.get(f, 0) + 1
            out.append(((q["状態"] != "途中" or q["持ち主"] != "利用者", RANK.get(q["持ち主"], 5), rank[f] if f else 0), q))
        return [q for _, q in sorted(out, key=lambda x: x[0])]

    def run(self):
        qs = self.qs
        if self.ai:
            translate(qs, self.ctx)
        for q in [q for q in qs if "記録" in (q.get("計算") or {}) and q["状態"] not in ("止める", "まとめた")]:       # 記録の課題は試す数を使わない。1週に1回ずつ見る
            again = q["状態"] in OPEN or (q["状態"] == "記録待ち" and (q.get("見た週") != self.week or not int(q.get("必要") or 0))) or (q["状態"] == "答え済み" and q.get("見た週") != self.week)
            if again and self.left > 60:
                self.do_record(q); self.checkpoint()
        asked, dry = False, 0
        while self.left > 90:
            ql = self.queue()
            if sum(q["状態"] in OPEN and "試し" in (q.get("計算") or {}) and q["持ち主"] != "機械" for q in qs) < 4 and not asked and self.ai:
                asked = True
                if ai_topics(qs, self.ctx, self.near, self.cf, self.week):
                    self.checkpoint(); continue
            if ql:
                if not self.do_tests(ql[0]) and self.left > 90 and self.room(ql[0]) > 0:
                    dry += 1
                self.checkpoint()
                if dry > 3:
                    break
                continue
            if self.room({"持ち主": "機械"}) > 5:
                k = sum(q["持ち主"] == "機械" for q in qs)
                m = machine_topic(qs, self.ctx, self.near, self.tr, self.week, ("K4", "K3", "")[k % 3])
                if m:
                    if m["分野"] == "K3":
                        m["分野"] = ""
                    qs.append(m); continue
            fk = [q for q in qs if q["持ち主"] == "偽の相場" and q.get("週") == self.week]
            if len(fk) < self.cf["偽の相場の確かめ"] and self.left > 240 and quota(self.cf, "1週末に試す数", self.week) - self.cf["利用者の課題のための残し"] - self.week_n() <= 5:
                q = {"id": _new_id({z["id"] for z in qs}, "F"), "状態": "未着手", "持ち主": "偽の相場", "分野": "", "週": self.week, "問い": f"偽の相場でも同じだけ見込みが出るか {self.week}の週末 {len(fk) + 1}回目"}
                if self.do_fake(q):
                    qs.append(q); self.checkpoint(); continue
            break
        write_report(self.cf, qs, self.now)
        self.checkpoint(force=True)
        print(f"(課題の列) {(time.time() - self.t0) / 60:.1f}分・この回に試した {self.run_n}通り・この週末 {self.week_n()}通り・全部で {self.past + self.counted()}通り・合格の線 {self.line()}", flush=True)


TCOLS = ["time_utc", "week", "qid", "key", "verdict", "result", "sig_id", "n", "n_check", "R", "build", "check", "sd", "win_build", "win_check", "t", "coin", "rnd", "base", "p_rand", "t_ex", "line", "cost2",
         "delay", "pos_years", "note"]


# ------------------------------------------------------------------ まとめ
def _next(cf, qs, n):
    r = Runner.__new__(Runner); r.qs, r.cf, r.room = qs, cf, lambda q: 1
    return Runner.queue(r)[:n]


def section(now=None) -> list[str]:
    """週末のまとめ (Discord) に載せる短い行"""
    cf, qs = load(); now = now or _now(); wk = _week(now)
    lg, tr = _log(), lt.trials(); w = lg[lg.week == wk].drop_duplicates("id", keep="last") if len(lg) else lg
    if not len(w):
        return ["🗂 課題の列: この週末はまだ答えが出ていない"]
    cnt = lambda d: int((~d.verdict.isin(["同じ取引", "回数不足"])).sum()) if len(d) else 0
    tot = sum(lt.n_past().values()) + cnt(tr)
    L = [f"🗂 課題の列: この週末に答えが出た課題 {len(w)}個・新しく試した作戦 {cnt(tr[tr.week == wk])}通り (これまで全部で {tot}通り。試すほど合格の線は上がり、今は {lt.line_for(tot)})"]
    p0 = {"利用者": 0}
    pr = w.assign(p=[p0.get(r.owner, 1 if r.verdict == "はい" else 2 if r.verdict == "見込みどまり" else 3) for r in w.itertuples()])
    pr = pr.assign(k=pr.groupby(["p", "field"], dropna=False).cumcount()).sort_values(["p", "k"], kind="stable")        # 利用者 → 合格 → 見込み → あとは分野ごとに1つずつ
    for r in pr.head(7).itertuples():
        x = str(r.answer) if r.verdict in ("はい", "見込みどまり", "記録", "確かめ") else "。".join(str(r.answer).split("。")[:2])
        L.append(f"・{FIELDS.get(r.field if isinstance(r.field, str) else '', '') or 'その他'}「{r.question}」→ {x[:150]}")
    if len(pr) > 7:
        L.append(f"ほか{len(pr) - 7}個は reports/lab_agenda.md")
    nx = _next(cf, qs, 3)
    if nx:
        L.append("次に調べる: " + " / ".join(q["問い"] for q in nx))
    dec = []
    rv = pd.read_csv(lt.RESERVE) if os.path.exists(lt.RESERVE) else pd.DataFrame()
    for r in (rv[pd.to_datetime(rv.time_utc, utc=True) >= pd.Timestamp(wk, tz="UTC")].itertuples() if len(rv) else []):
        dec.append(f"『{lt.words(r.key)}』が合格の線を越え、とっておいた2024年からの成績は「{r.verdict}」。" + ("紙の上で追うか" if r.verdict != "封印で落ちた" else "ここで終わりにする"))
    dec += [f"「{q['問い']}」は新しく作らないと調べられない ({q.get('メモ', '')})。作るか" for q in qs if q["状態"] == "作る必要あり" and q["持ち主"] == "利用者"]
    return L + (["決めてほしいこと:"] + ["・" + x for x in dec[:4]] if dec else ["決めてほしいことは無い"])


def write_report(cf, qs, now=None):
    now = now or _now(); wk = _week(now)
    lg, tr = _log(), lt.trials(); cnt = lambda d: int((~d.verdict.isin(["同じ取引", "回数不足"])).sum()) if len(d) else 0
    past = lt.n_past(); tot = sum(past.values()) + cnt(tr)
    f = lambda q: FIELDS.get(q.get("分野") or "", "その他")
    L = [f"# 週末の研究所: 課題の列 ({now + pd.Timedelta(hours=9):%Y-%m-%d %H:%M} 日本時間)", "",
         "研究と記録だけ。合図・通知・売買の決まりは変えない。過去の成績で、この先の利益を約束するものではない。",
         "課題を足すには `config/lab_agenda.jsonl` の一番下に日本語で1行書く。または Claude に言う。", "",
         f"- 試した数: この週末 {cnt(tr[tr.week == wk]) if len(tr) else 0} / 上限 {quota(cf, '1週末に試す数', wk)}。これまで全部で {tot} ({'・'.join(f'{k} {v}' for k, v in past.items())}・この列 {cnt(tr)})",
         f"- 合格の線: 力の目安 (t値) {lt.line_for(tot)}。試した全部がまぐれでも、1つでも通る確率が1割になる線。試すほど上がる",
         "- 使う期間: 作る 2004〜2015年、確かめる 2016〜2023年。2024年1月〜2026年11月19日は封印し、線を越えた作戦だけが1回ずつ開ける。ただし 12/21 までの研究ではこの期間も平均に混ざっていたので、完全な初見ではない", "",
         f"## この週末の答え ({wk}〜)", ""]
    w = lg[lg.week == wk].drop_duplicates("id", keep="last") if len(lg) else lg
    L += [f"- {r.id} {FIELDS.get(r.field if isinstance(r.field, str) else '', 'その他')}「{r.question}」→ {r.answer}" for r in w.itertuples()] or ["まだ無い"]
    L += ["", "## 次の順番", ""] + ([f"{i + 1}. {q['id']} [{q['持ち主']}・{f(q)}] {q['問い']}" + ("・途中" if q["状態"] == "途中" else "") for i, q in enumerate(_next(cf, qs, 15))] or ["試す課題は全部終わった。次の週末に AI と機械が足す"])
    for st, t in (("記録待ち", "記録がたまるのを待っている"), ("作る必要あり", "新しく作らないと調べられない")):
        x = [q for q in qs if q["状態"] == st]
        L += ["", f"## {t} ({len(x)}個)", ""] + [f"- {q['id']} [{q['持ち主']}] {q['問い']}: {q.get('メモ', '')}" for q in x]
    if os.path.exists(J("journal", "lab_ideas.csv")):
        L.append(f"- このほか、論文や AI が出した計算できない考えが journal/lab_ideas.csv に {len(pd.read_csv(J('journal', 'lab_ideas.csv')))}個")
    m = tr[tr.verdict.isin(["合格", "見込みあり"])].sort_values("t_ex", ascending=False).head(12) if len(tr) else tr
    L += ["", "## 合格・見込みあり (強い順)", ""] + ([f"- {'★' if r.verdict == '合格' else '・'} {lt.words(r.key)}: 作る {r.build:+.3f} / 確かめ {r.check:+.3f}R・勝率 {r.win_check:.0%}・年{r.n / 20:.0f}回・力の目安 {r.t_ex:.1f}・手数料2倍 {r.cost2:+.3f}・1本遅れ {r.delay:+.3f}" for r in m.itertuples()] or ["まだ無い"])
    if os.path.exists(lt.RESERVE):
        rv = pd.read_csv(lt.RESERVE)
        L += ["", "## 封印した期間を開けた記録 (次の課題を作る仕組みには渡さない)", ""] + [f"- {r.opened}つ目 {lt.words(r.key)}: {r.verdict}・{r.n}回・平均 {getattr(r, 'R', float('nan')):+.3f}R・力の目安 {getattr(r, 't_ex', float('nan'))} (要る {r.need_t})" for r in rv.itertuples()]
    L += ["", "## 古い19のお題をどうしたか", ""] + [f"- {q['id']} {q['問い']}: {q['状態']}{'・疑わしい' if q.get('疑い') else ''}。{q.get('答え') or q.get('メモ', '')}" for q in qs if q["id"].startswith("旧")]
    x = lg[lg.week != wk].drop_duplicates("id", keep="last").iloc[::-1].head(60) if len(lg) else lg
    L += ["", "## 前の週末までの答え", ""] + [f"- {r.week} {r.id}「{r.question}」→ {r.answer}" for r in x.itertuples()]
    open(REPORT, "w", encoding="utf-8").write("\n".join(L) + "\n")


def check() -> int:
    """書き方の点検 (足・合図は作らない)"""
    from . import lab_records as lr
    cf, qs = load(); bad = 0
    for q in qs:
        c = q.get("計算") or {}
        for t in c.get("試し", []):
            try:
                assert lt.key(lt.parse(t))
            except Exception as e:
                bad += 1; print("×", q["id"], t, e)
        if "記録" in c and c["記録"] not in lr.FUNCS:
            bad += 1; print("×", q["id"], c["記録"], "という計算は無い")
    print(f"課題 {len(qs)}個: " + "・".join(f"{k} {v}" for k, v in pd.Series([q['状態'] for q in qs]).value_counts().items()) + f"・書き方の間違い {bad}")
    return bad


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "plan", "add", "section", "check", "report"]); ap.add_argument("text", nargs="?")
    ap.add_argument("--minutes", type=float, default=40); ap.add_argument("--owner", default="利用者"); ap.add_argument("--field", default="")
    ap.add_argument("--no-ai", action="store_true"); ap.add_argument("--push", action="store_true", help="10分ごとに途中の記録を保存する (Actions 用)"); ap.add_argument("--notify", action="store_true")
    a = ap.parse_args()
    if a.cmd == "check":
        raise SystemExit(1 if check() else 0)
    if a.cmd == "add":
        return add(a.text, a.owner, a.field)
    if a.cmd == "section":
        return print("\n".join(section()))
    cf, qs = load()
    if a.cmd == "report":
        return write_report(cf, qs)
    from . import m1data
    m1 = m1data.load(); assert len(m1), "1分足が無い"
    r = Runner(m1, a.minutes, cf, qs, ai=not a.no_ai, push=a.push)
    if a.cmd == "plan":                 # 試さずに、言葉の課題を計算できる形に直し、AI に続きの課題を考えさせるだけ
        translate(qs, r.ctx); ai_topics(qs, r.ctx, r.near, cf, r.week); write_report(cf, qs); return save(cf, qs)
    r.run()


if __name__ == "__main__":
    main()
