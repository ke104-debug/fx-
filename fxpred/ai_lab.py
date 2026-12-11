"""AI の研究室 (2026-12-01 利用者の指示: 今のシステムに影響なく、精度を上げられるなら Groq の無料枠は何に使ってもよい)。
5分監視の通常の処理が終わった後に、別のプロセスとして動く (fx-quick.yml の中で時間を区切って呼ぶ。失敗しても今のシステムは止まらない)。
値段は、5分監視がすでに取った15分足 (state/shared/bars15.pkl) を使い、新しく取りに行かない。通知・売買には使わない (記録と採点だけ)。

- 15分ごと: 『流れの見立て』を4つのモデル (gpt-oss-120b・qwen・gpt-oss-20b・allam) に同じ材料で聞く。1時間後・4時間後・1日後の
  流れが続くか、局面 (トレンド/レンジ/荒れ)、4時間の高値・安値の見込み。どのモデル・どの時間の長さが当たるかを比べる
- 5分ごと: 『30分の見立て』(30分後に流れの向きに進んでいるか・値幅) を2つのモデルに聞く (休止中の5分監視の見立ての作り直し。記録だけ)
記録: journal/ai_lab.csv。採点: 夜の検証部屋 (score) が、決まった時間が過ぎた分を実際の値動きで答え合わせし、いつも『続く』と言った場合と比べる"""
import json
import os
import time

import numpy as np
import pandas as pd
from fxpred import jlog as _jlog   # 記録は最後に足すだけ (前の行に触らない)

ROOT = os.path.join(os.path.dirname(__file__), "..")
LOG = os.path.join(ROOT, "journal", "ai_lab.csv")
BARS = os.path.join(ROOT, "state", "shared", "bars15.pkl")
# 2026-12-03 (利用者: 研究室は続ける・むだを減らす): allam は答えの見本をそのまま写すことが多く (流れ 57回中37回)、流れの見立てから外す。
# 流れの見立ては30分ごと・大きい3つ。30分の見立ては15分ごと・枠の大きい allam だけ (大きいモデルの量は本業に残す)
# 2026-12-12 (利用者『スペックに影響がないなら、いいよ』): 大きい3つのモデルは1日の文の量 (トークン) の上限で本業が断られていた
# → 流れの見立て (大きい3つ・1日約36回) はやめ、研究室は小さいモデル (allam) の30分の見立てだけにする。記録・採点はそのまま
MODELS_15: list[str] = []   # 以前: ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
MODELS_5 = ["allam-2-7b"]
HORIZON = {"1時間": 4, "4時間": 16, "1日": 96, "30分": 2}       # 15分足の本数


def _ask(model: str, job: str, prompt: str):
    """モデルを指定して1回呼ぶ (groq.call の枠・記録の決まりに従う)"""
    from .org import groq
    old = os.environ.get("GROQ_MODEL")
    os.environ["GROQ_MODEL"] = model
    try:
        return groq.call(job, prompt)
    finally:
        if old is None:
            os.environ.pop("GROQ_MODEL", None)
        else:
            os.environ["GROQ_MODEL"] = old


def _material(d: pd.DataFrame) -> tuple[str, dict]:
    from . import flowtiming as ft
    f = ft.flow_state(d)
    c = d.Close
    good = bool(ft.good_state(d, ft.trendline_signal(d))[-1])
    news = ""
    try:
        na = pd.read_csv(os.path.join(ROOT, "journal", "headline_db.csv")).tail(8)
        news = " / ".join(f"{r.話題}(重要度{r.重要度}・影響{r.影響})" for r in na.itertuples())
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("ai_lab:48", _qe)
        pass
    txt = (f"今の値段 {c.iat[-1]:.3f} / 流れ: {ft.words(f)} / ボリンジャー・移動平均線の状態: {'良い' if good else 'それ以外'}\n"
           f"直近8時間の値段 (1時間おき): {' '.join(f'{x:.3f}' for x in c.iloc[-32::4])}\n"
           f"5日の高値 {d.High.iloc[-480:].max():.3f}・安値 {d.Low.iloc[-480:].min():.3f} / 15分足の平均の値幅 {d.atr.iat[-1] * 100:.1f}pips\n"
           f"最近の見出しの話題: {news or 'なし'}")
    return txt, f


def _append(rows):
    if not rows:
        return
    old = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame()
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    _jlog.append(LOG, pd.DataFrame(rows))


def run(deadline_s: float = 80) -> int:
    t0 = time.time()
    if not os.path.exists(BARS):
        return 0
    d = pd.read_pickle(BARS)
    if d.empty or pd.Timestamp.now(tz="UTC") - d.index[-1] > pd.Timedelta(minutes=40):
        return 0
    now = pd.Timestamp.now(tz="UTC")
    jh = (now + pd.Timedelta(hours=9)).hour
    if not (jh >= 10 or jh < 1):
        return 0
    slot5 = f"{now.floor('5min'):%Y-%m-%d %H:%M}"
    done = set()
    if os.path.exists(LOG):
        a = pd.read_csv(LOG, usecols=["slot", "kind", "model"]).tail(200)
        done = set(zip(a.slot, a.kind, a.model))
    txt, f = _material(d)
    base = {"slot": slot5, "price": round(float(d.Close.iat[-1]), 3), "flow": int(f["aligned"])}
    rows = []
    if now.minute % 30 < 5:      # 30分ごと: 流れの見立て (大きい3つのモデル)
        p = ("あなたはドル円の流れを見る係。上か下かの当てっこではなく、今の流れが続くかを見る。材料に無いことは使わない。\n" + txt +
             '\n1時間・4時間・1日 はそれぞれ『続く』『変わる』『わからない』のどれか1つの言葉、局面は『トレンド』『レンジ』『荒れ』のどれか1つ。'
             '\nJSON だけ (例: {"1時間": "続く", "4時間": "わからない", "1日": "変わる", "局面": "レンジ", "4時間の高値": 161.2, "4時間の安値": 160.8, "理由": "上値で止まっている"})。'
             '例の値は書き方の見本で、答えは材料から決める')
        for m in MODELS_15:
            if (slot5, "流れ", m) in done or time.time() - t0 > deadline_s:
                continue
            r = _ask(m, "AIの研究室", p)
            if isinstance(r, dict) and not any("|" in str(r.get(k, "")) for k in ("1時間", "4時間", "1日")):
                rows.append({**base, "kind": "流れ", "model": m, "h1": r.get("1時間", ""), "h4": r.get("4時間", ""), "d1": r.get("1日", ""),
                             "phase": r.get("局面", ""), "hi4": r.get("4時間の高値", ""), "lo4": r.get("4時間の安値", ""),
                             "reason": str(r.get("理由", ""))[:50].replace(",", " ")})
    p5 = ("あなたはドル円の短い流れを見る係。この先30分で、今の流れの向きに進んでいるか (続く) 、逆に進むか (変わる) を見立てる。材料に無いことは使わない。\n"
          + txt + '\n30分 は『続く』『変わる』『わからない』のどれか1つの言葉。JSON だけ (例: {"30分": "わからない", "30分の値幅pips": 8, "理由": "もみ合い"})。'
          '例の値は書き方の見本で、答えは材料から決める')
    for m in (MODELS_5 if now.minute % 15 < 5 else []):   # 15分ごと: 30分の見立て
        if (slot5, "30分", m) in done or time.time() - t0 > deadline_s:
            continue
        r = _ask(m, "AIの研究室", p5)
        if isinstance(r, dict) and "|" not in str(r.get("30分", "")):
            rows.append({**base, "kind": "30分", "model": m, "m30": r.get("30分", ""), "rng30": r.get("30分の値幅pips", ""),
                         "reason": str(r.get("理由", ""))[:40].replace(",", " ")})
    _append(rows)
    return len(rows)


def score() -> list[str]:
    """決まった時間が過ぎた見立てを答え合わせ。『続く』= その時間の後も3日+半日の流れが同じ向き。いつも『続く』と言った場合と比べる"""
    if not os.path.exists(LOG):
        return ["AI の研究室: まだ記録なし"]
    from . import flowtiming as ft, live_tl, explore as ex
    a = pd.read_csv(LOG)
    if os.path.exists(BARS):
        d = pd.read_pickle(BARS)
    else:
        raw = live_tl._bars15()
        if raw is None:
            return ["AI の研究室: 値段を取れず採点できない"]
        d = ex.bars(tf=None, src=raw.copy()); d = d[d.atr > 0]
    tr = pd.Series(ft.trend(d), index=d.index)
    out = []
    for kind, cols in (("流れ", [("h1", "1時間"), ("h4", "4時間"), ("d1", "1日")]), ("30分", [("m30", "30分")])):
        g = a[a.kind == kind]
        for col, name in cols:
            h = HORIZON[name]
            res = []
            for r in g.itertuples():
                t = pd.Timestamp(r.slot, tz="UTC")
                if t + pd.Timedelta(minutes=15 * h) > d.index[-1] or t < d.index[0] or getattr(r, "flow", 0) == 0:
                    continue
                kept = tr.asof(t + pd.Timedelta(minutes=15 * h)) == r.flow
                res.append((r.model, getattr(r, col), kept))
            if not res:
                continue
            s = pd.DataFrame(res, columns=["model", "view", "kept"])
            base = s.kept.mean()
            for m, x in s.groupby("model"):
                y = x[x.view.isin(["続く", "変わる"])]
                hit = ((y.view == "続く") == y.kept).mean() if len(y) else np.nan
                out.append(f"{name}の見立て {m.split('/')[-1]}: {len(y)}回 当たり {hit:.0%} (いつも『続く』なら {base:.0%})")
    return ["AI の研究室: " + (" / ".join(out) if out else f"記録 {len(a)}件 (答え合わせはまだ)")]


if __name__ == "__main__":
    try:
        print("AI の研究室:", run(), "件")
    except Exception as e:
        print("AI の研究室は今回やめる:", type(e).__name__, str(e)[:80])
