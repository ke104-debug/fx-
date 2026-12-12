"""AI の向きの予想が当てずっぽう (50%) と変わらない理由を、システムの AI (Gemini・Groq の小さいモデル) 自身に考えさせる。
2026-12-13 利用者『groqとgeminiに予想の向きが50%と外れる理由を考えさせといて』。研究だけで、通知・売買の決まり・本番の設定は変えない。
- 予想の記録 (quick_ai.csv・ai_lab.csv・debate.csv) と、記録に残った値段だけで答え合わせの数字を作る (外の値段は取りに行かない)
- 数字と外れた例を AI に渡し、理由・確かめ方・直し方を出させる → journal/ai_why.csv・reports/ai_why.md
- 手動 (.github/workflows/ai-why.yml)。Gemini 2回まで・Groq は小さいモデル1回だけ (大きいモデルの1日の文の量を使わない)"""
import argparse
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
J = lambda *p: os.path.join(ROOT, *p)
CSV, MD = J("journal", "ai_why.csv"), J("reports", "ai_why.md")
GROQ_JOB, GEM_JOB = "外れる理由の研究", "外れる理由の研究"


def _read(name):
    try:
        return pd.read_csv(J("journal", name))
    except Exception:
        return pd.DataFrame()


def prices() -> pd.Series:
    """記録に残った値段をつなげた系列 (5分監視の補佐・研究室・会議・議論)"""
    parts = []
    for name, col in (("quick_ai.csv", "time_utc"), ("ai_lab.csv", "slot"), ("org.csv", "time_utc"), ("debate.csv", "time_utc")):
        d = _read(name)
        if len(d) and col in d and "price" in d:
            parts.append(pd.Series(pd.to_numeric(d.price, errors="coerce").values, index=pd.to_datetime(d[col], utc=True, errors="coerce")))
    if not parts:
        return pd.Series(dtype=float)
    s = pd.concat(parts).dropna()
    s = s[s.index.notna()].sort_index()
    return s[~s.index.duplicated(keep="first")]


def _at(px, t, tol_min):
    if not len(px):
        return np.nan
    i = px.index.searchsorted(t)
    best, gap = np.nan, pd.Timedelta(minutes=tol_min)
    for j in (i - 1, i):
        if 0 <= j < len(px) and abs(px.index[j] - t) <= gap:
            best, gap = px.iat[j], abs(px.index[j] - t)
    return best


def _pct(x):
    return f"{x:.0%}" if np.isfinite(x) else "-"


def facts() -> tuple[list[str], list[dict]]:
    """答え合わせの数字 (日本語の行) と、外れた例"""
    px = prices()
    L, cases = [], []
    q = _read("quick_ai.csv")
    if len(q):
        q["t"] = pd.to_datetime(q.time_utc, utc=True)
        q = q.sort_values("t").drop_duplicates("t")
        q["mv30"] = [(_at(px, t + pd.Timedelta(minutes=30), 8) - p) * 100 for t, p in zip(q.t, q.price)]
        q["past30"] = [(p - _at(px, t - pd.Timedelta(minutes=30), 8)) * 100 for t, p in zip(q.t, q.price)]
        o = _read("org.csv")
        if len(o):
            o["t"] = pd.to_datetime(o.time_utc, utc=True)
            q = pd.merge_asof(q, o[["t", "overall", "verdict"]].sort_values("t"), on="t")
        L.append(f"5分監視の補佐 (30分後の向き) の記録: {q.t.min():%m/%d %H:%M}〜{q.t.max():%m/%d %H:%M} UTC ({len(q)}行)")
        k0 = q.mv30.notna() & (q.mv30 != 0)
        L.append(f"同じ期間の相場: 30分後に上がっていた割合 {_pct((q.mv30[k0] > 0).mean())}、"
                 f"期間の値段 {q.price.min():.3f}〜{q.price.max():.3f} (始め {q.price.iat[0]:.3f} → 終わり {q.price.iat[-1]:.3f})")
        m = k0 & q.past30.notna() & (q.past30 != 0)
        L.append(f"直前30分の動きが次の30分も続いた割合 (勢いの力): {_pct((np.sign(q.past30[m]) == np.sign(q.mv30[m])).mean())} ({int(m.sum())}回)")
        for col, conf, nm in (("view30", "conf", "Groq"), ("g_view30", "g_conf", "Gemini")):
            v = pd.to_numeric(q.get(col), errors="coerce")
            k = (v.abs() >= 0.3) & k0
            if k.sum() < 10:
                continue
            d, s = q[k], np.sign(v[k])
            hit = np.sign(d.mv30) == s
            L.append(f"[{nm}] 向きを言った {int(k.sum())}回 当たり {_pct(hit.mean())}。下げと言った割合 {_pct((s < 0).mean())}"
                     f" / 上げと言った時の当たり {_pct(hit[s > 0].mean())} ({int((s > 0).sum())}回)・下げと言った時 {_pct(hit[s < 0].mean())} ({int((s < 0).sum())}回)")
            mm = d.past30.notna() & (d.past30 != 0)
            fol = np.sign(d.past30) == s
            L.append(f"[{nm}] 直前30分の動きと同じ向きを言った割合 {_pct(fol[mm].mean())}。同じ向きの時の当たり {_pct(hit[mm & fol].mean())}・逆の時 {_pct(hit[mm & ~fol].mean())}")
            if "overall" in d:
                oo = np.sign(pd.to_numeric(d.overall, errors="coerce"))
                mo = oo != 0
                L.append(f"[{nm}] 会議の結論 (方向の総合点) と同じ向き {_pct((oo[mo] == s[mo]).mean())}。会議の向きそのものの当たり {_pct((oo[mo] == np.sign(d.mv30[mo])).mean())}"
                         f"。期間中の会議の結論: " + "・".join(f"{a} {b}回" for a, b in d.verdict.value_counts().items()))
            bands = []
            for lo, hi in ((0.3, 0.5), (0.5, 0.7), (0.7, 1.01)):
                b = (v[k].abs() >= lo) & (v[k].abs() < hi)
                if b.sum():
                    bands.append(f"{lo}〜{min(hi, 1)} {int(b.sum())}回 {_pct(hit[b].mean())}")
            c = pd.to_numeric(d.get(conf), errors="coerce")
            hc = (c >= 0.75)
            L.append(f"[{nm}] 強さ別の当たり: " + " / ".join(bands) + f"。確かさ0.75以上 {int(hc.sum())}回 {_pct(hit[hc].mean())}")
            big = d.mv30.abs() >= 5
            L.append(f"[{nm}] 5pips以上動いた回だけの当たり {_pct(hit[big].mean())} ({int(big.sum())}回)。平均 {float((d.mv30 * s).mean()):+.1f} pips")
            if nm == "Groq":
                # 同じ値動きの例が並ばないよう、1時間に1つだけ選ぶ (5分ごとの予想は30分先が重なる)
                pick = lambda g, n: (g[g.past30.notna()].assign(a=lambda x: x.mv30.abs(), h=lambda x: x.t.dt.floor("1h"))
                                     .sort_values("a", ascending=False).drop_duplicates("h").head(n))
                w, r = pick(d[~hit & (v[k].abs() >= 0.5)], 6), pick(d[hit & (v[k].abs() >= 0.5)], 2)
                for kind, g in (("外れ", w), ("当たり", r)):
                    for x in g.itertuples():
                        cases.append({"kind": kind, "time": f"{x.t:%m/%d %H:%M}", "price": x.price, "view": x.view30, "past30": round(x.past30, 1),
                                      "actual30": round(x.mv30, 1), "state": str(x.state), "caution": str(x.caution),
                                      "meeting": str(getattr(x, "verdict", ""))})
        L.append("注意: 予想は5分ごと・答えは30分先なので、続けて出た予想は同じ値動きで答え合わせされる (実質の独立した回は数の約1/6)")
    a = _read("ai_lab.csv")
    if len(a) and "m30" in a:
        a["t"] = pd.to_datetime(a.slot, utc=True)
        b = a[a.kind == "30分"].copy()
        b["mv"] = [(_at(px, t + pd.Timedelta(minutes=30), 10) - p) * 100 for t, p in zip(b.t, b.price)]
        b["pr"] = [(p - _at(px, t - pd.Timedelta(minutes=30), 10)) * 100 for t, p in zip(b.t, b.price)]
        k = b.mv.notna() & b.pr.notna() & (b.mv != 0) & (b.pr != 0)
        b = b[k]
        if len(b) >= 20:
            cont = np.sign(b.mv) == np.sign(b.pr)
            L.append(f"AIの研究室 (Groq の小さいモデル、30分の流れが『続く/変わる』) {len(b)}回 {b.t.min():%m/%d}〜{b.t.max():%m/%d}: "
                     f"『続く』と言った割合 {_pct((b.m30 == '続く').mean())}。実際に続いた割合 {_pct(cont.mean())}。"
                     f"『続く』の時に続いた {_pct(cont[b.m30 == '続く'].mean())}・『変わる』の時に続いた {_pct(cont[b.m30 == '変わる'].mean())}。"
                     f"お手本の文をそのまま返した回 {int(b.m30.astype(str).str.contains('|', regex=False).sum())}")
    d = _read("debate.csv")
    if len(d):
        d["t"] = pd.to_datetime(d.time_utc, utc=True)
        side = np.where(d.winner == "買い派", 1, np.where(d.winner == "売り派", -1, 0))
        mv = np.array([(_at(px, t + pd.Timedelta(hours=4), 30) - p) * 100 for t, p in zip(d.t, d.price)])
        ok = np.isfinite(mv) & (side != 0) & (mv != 0)
        if ok.sum():
            L.append(f"買い派・売り派の議論の勝ち側 (4時間後) {int(ok.sum())}回 当たり {_pct((np.sign(mv[ok]) == side[ok]).mean())}。買い派の勝ち {_pct((side[ok] > 0).mean())}")
    return L, cases


ASK = ("あなたは FX (ドル円) の自動売買システム AI_FX の中で働く AI。システムの AI (Groq と Gemini) は5分ごとに『30分後に上がるか下がるか』を答えていたが、"
       "当たりは当てずっぽう (50%) と変わらなかった。下の答え合わせの数字と例だけを根拠に、なぜ外れるのか、どう直せばよいかを考える。"
       "数字に無いことは推測と書く。AI に向きを当てさせること自体が無理なら、そう書いてよい。\n"
       "AI に渡していた材料: 今の値段・5/15/30/60分の動き・直近60分の高値安値・下値/上値・相場の状態・会議の結論 (方向の総合点)・2時間以内の指標・調査班の報告。\n\n")


def _prompt(L, cases, short=False):
    body = "答え合わせの数字:\n" + "\n".join("- " + x for x in L)
    if cases and not short:
        body += "\n\n例 (向きの強さ0.5以上。向き: +が上げ。動きは pips):\n" + "\n".join(
            f"- {c['kind']} {c['time']} 向き {c['view']:+.1f} 直前30分 {c['past30']:+.1f} → 実際30分 {c['actual30']:+.1f} 会議 {c['meeting']} 状況『{c['state']}』注意『{c['caution']}』"
            for c in cases)
    n = 3 if short else 5
    out = ('\n\nJSON だけ: {"理由": [{"理由": "40字以内", "根拠": "上の数字のどれか (40字以内)", "確かめ方": "記録でどう確かめるか (50字以内)", '
           '"直し方": "50字以内"}] (' + f"大きい順に最大{n}個" + '), "一番大きい理由": "40字以内", "向きの予想をやめるべきか": "続ける/やめる/形を変える と その理由 (60字以内)"}')
    return ASK + body + out


def _short(L, limit=2300):
    """Groq の小さいモデル (送れる長さ約2500字) 用に、数字を短く切る"""
    keep = []
    for x in L:
        if len(_prompt(keep + [x], [], True)) > limit:
            break
        keep.append(x)
    return keep


def _rows(now, who, r):
    out = []
    if not isinstance(r, dict):
        return out
    rs = r.get("理由") if isinstance(r.get("理由"), list) else []
    for i, x in enumerate(rs[:5], 1):
        if isinstance(x, dict):
            out.append({"time_utc": now, "model": who, "no": i, "reason": str(x.get("理由", ""))[:80], "evidence": str(x.get("根拠", ""))[:80],
                        "check": str(x.get("確かめ方", ""))[:100], "fix": str(x.get("直し方", ""))[:100],
                        "top": str(r.get("一番大きい理由", ""))[:80], "keep_or_stop": str(r.get("向きの予想をやめるべきか", ""))[:120]})
    return out


def main(dry=False, groq_only=False, groq_model=""):
    now = f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}"
    L, cases = facts()
    p_full, p_short = _prompt(L, cases), _prompt(_short(L), [], True)
    print(p_full, "\n\n(Groq 用の長さ)", len(p_short))
    if dry:
        return
    rows, raw = [], {}
    from .org import gem, groq
    if not groq_only:
        g = gem.call(GEM_JOB, p_full)
        raw["Gemini"] = g
        rows += _rows(now, "Gemini", g)
    if groq_model:
        # 2026-12-13: allam-2-7b は日本語のこの問いに意味のある文を返せなかった (同じ文字の繰り返し)。大きいモデルに1回だけ聞く
        q = groq.call(GROQ_JOB + " (1回)", p_full, prefer=groq_model)
        raw[f"Groq ({groq_model.split('/')[-1]})"] = q
        rows += _rows(now, f"Groq ({groq_model.split('/')[-1]})", q)
        q = "skip"
    else:
        q = groq.call(GROQ_JOB, p_short)       # 実験の仕事 → 小さいモデル (allam-2-7b) だけ
    if q == "skip":
        pass
    elif not isinstance(q, dict):
        # 2026-12-13 初回: allam-2-7b は JSON の指定で 400 を返した。小さいモデルには文章で3行だけ答えさせる
        import time as _t
        _t.sleep(65)                       # 1分あたりの上限が戻るのを待つ
        t = groq.call(GROQ_JOB, ASK + "答え合わせの数字:\n" + "\n".join("- " + x for x in _short(L, 1900))
                      + "\n\n外れる理由を大きい順に3つ、1行ずつ『理由: ○○ / 直し方: ○○』の形で日本語で書く。ほかは書かない", as_json=False)
        if isinstance(t, str) and t.strip():
            q = {"理由": [{"理由": ln.split("直し方")[0].replace("理由:", "").strip(" /:：-・0123456789.")[:80],
                           "直し方": ln.split("直し方", 1)[1].strip(" /:：")[:100] if "直し方" in ln else ""}
                          for ln in t.splitlines() if ln.strip()][:3], "一番大きい理由": "", "向きの予想をやめるべきか": "", "文章": t[:800]}
    if q != "skip":
        raw["Groq (allam-2-7b)"] = q
        rows += _rows(now, "Groq (allam-2-7b)", q)
    if rows:
        new = pd.DataFrame(rows)
        if os.path.exists(CSV):
            new = pd.concat([pd.read_csv(CSV), new], ignore_index=True)
        new.to_csv(CSV, index=False)
    if groq_only and os.path.exists(MD):     # Gemini の答えは前の回のものを残し、Groq の答えだけ書き足す
        M = [x for x in open(MD, encoding="utf-8").read().split("\n## Groq")[0].rstrip().split("\n")] + [""]
    else:
        M = [f"# AI の向きの予想が外れる理由 ({pd.Timestamp.now(tz='UTC') + pd.Timedelta(hours=9):%Y-%m-%d %H:%M} 日本時間)", "",
             "2026-12-13 利用者の依頼で、システムの AI 自身に理由を考えさせた (fxpred/ai_why.py)。研究だけで、通知・売買の決まりは変えない", "",
             "## AI に渡した答え合わせの数字 (記録に残った値段で答え合わせ)", ""] + ["- " + x for x in L] + [""]
        if cases:
            M += ["## AI に渡した例 (Groq・向きの強さ0.5以上)", ""] + [
                f"- {c['kind']} {c['time']} UTC 向き {c['view']:+.1f} 直前30分 {c['past30']:+.1f} → 実際 {c['actual30']:+.1f} pips 会議 {c['meeting']}『{c['state']}』" for c in cases] + [""]
    for who, r in raw.items():
        M += [f"## {who} の答え", ""]
        if not isinstance(r, dict):
            M += ["(答えを得られなかった: 無料枠の管理で見送り、または失敗)", ""]
            continue
        for x in (r.get("理由") or [])[:5]:
            if isinstance(x, dict):
                M.append(f"- **{x.get('理由', '')}** 根拠: {x.get('根拠', '')} / 確かめ方: {x.get('確かめ方', '')} / 直し方: {x.get('直し方', '')}")
        M += ["", f"一番大きい理由: {r.get('一番大きい理由', '')}", f"向きの予想は: {r.get('向きの予想をやめるべきか', '')}", ""]
        if r.get("文章"):
            M += ["答えの文章 (そのまま):", "", "```", r["文章"], "```", ""]
    os.makedirs(os.path.dirname(MD), exist_ok=True)
    open(MD, "w", encoding="utf-8").write("\n".join(M) + "\n")
    print("\n".join(M))
    print(json.dumps({k: (v if isinstance(v, (dict, str)) else None) for k, v in raw.items()}, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="AI に聞かずに、渡す文だけ表示する")
    ap.add_argument("--groq-only", action="store_true", help="Groq だけに聞き直す (Gemini の答えは前の回のものを残す)")
    ap.add_argument("--groq-model", default="", help="Groq の小さいモデルではなく、このモデルに1回だけ聞く")
    a = ap.parse_args()
    main(a.dry, a.groq_only, a.groq_model)
