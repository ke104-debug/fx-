"""案と紙の作戦の打ち切り (2027-01-01 利用者の承認『精度向上に繋がるなら良い』)。毎朝 evolve.yml の中で動く。AI は使わない。
- AI が出した提案・未実装の考え: 30日たっても試されなければ『期限切れ』にする (行は消さない)。利用者の案は閉じず、数だけ知らせる
- 紙の作戦 (fxpred/eurpaper.py・shortlab の手がかり): 下の線に当たったら記録をやめる。線は成績を見る前に固定
    50回以上で平均 -0.1R 以下 / 下落が23年のくじ引きの悪い5%を超える / 200回で平均 +0.03R 未満 / 1年で20回に届かない
やめた記録 journal/cutoff.json。戻すにはその行を消す"""
import json
import os

import pandas as pd

J = lambda f: os.path.join(os.path.dirname(__file__), "..", "journal", f)
STATE, PROPOSALS, IDEAS, EUR, SHORT = (J(f) for f in ("cutoff.json", "proposals.csv", "lab_ideas.csv", "eur_paper.csv", "shortlab_paper.csv"))
DAYS, START = 30, "2027-01-01"
DD = {"EJ1": 19., "EJ2": 50., "UJ1": 30., "M9U": 16., "M9E": 16., "M9J": 19., "MF": 37., "MN": 8., "CKU": 20., "CKJ": 26., "CKE": 17., "CM": 16., "CS": 10.}            # reports/eur_study.md・forms_study.md・combos_study.md の『年の中の最大下落 悪い5%』


def ended() -> dict:
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def judge(r, dd_limit, weeks) -> str:
    """やめる理由。続けるなら空"""
    n = len(r)
    if n >= 50 and r.mean() <= -.1:
        return f"{n}回で平均 {r.mean():+.2f}R"
    c = r.cumsum(); dd = float((c.cummax().clip(lower=0) - c).max()) if n else 0.
    if dd_limit and dd > dd_limit:
        return f"下落 {dd:.0f}R が線 {dd_limit:.0f}R を超えた"
    if n >= 200 and r.mean() < .03:
        return f"{n}回で平均 {r.mean():+.2f}R"
    return f"1年で {n}回しか取引が無い" if weeks >= 52 and n < 20 else ""


def expire(path, when, mine, now) -> tuple[int, int]:
    """(閉じた数, 残した利用者の案)"""
    if not os.path.exists(path):
        return 0, 0
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    live = d.status.isin(["提案", "未実装"]); old = live & (pd.to_datetime(d[when], errors="coerce") < now.tz_localize(None) - pd.Timedelta(days=DAYS))
    user = old & d.by.str.contains("利用者") if mine else old & False
    k = old & ~user
    if k.any():
        d.loc[k, "status"] = "期限切れ"; d.to_csv(path, index=False)
    return int(k.sum()), int(user.sum())


def main(now=None) -> list[str]:
    now = pd.Timestamp(now or pd.Timestamp.now(tz="UTC")); st, out = ended(), []
    a, u = expire(PROPOSALS, "date", True, now); b, _ = expire(IDEAS, "time_utc", False, now)
    if a + b:
        out.append(f"{DAYS}日試されなかった案を閉じた: 提案 {a}件・未実装の考え {b}件")
    if u and "利用者の案" not in st:
        out.append(f"あなたの案で {DAYS}日たったものが {u}件ある。閉じずに残している (journal/proposals.csv)"); st["利用者の案"] = f"{now:%Y-%m-%d} に知らせた"
    weeks = (now - pd.Timestamp(START, tz="UTC")).days / 7
    e = pd.read_csv(EUR) if os.path.exists(EUR) else pd.DataFrame(columns=["id", "name", "R"])
    for i, lim in DD.items():
        g = e[e.id == i]; why = "" if i in st else judge(g.R.reset_index(drop=True), lim, weeks)
        if why:
            st[i] = f"{now:%Y-%m-%d} {why}"; out.append(f"紙の作戦をやめた {i}: {why}")
    s = pd.read_csv(SHORT) if os.path.exists(SHORT) else pd.DataFrame(columns=["id", "pips"])
    for i, g in s.groupby("id"):                      # pips の記録なので、平均 0 以下だけを見る
        if i not in st and ((len(g) >= 50 and g.pips.mean() <= 0) or (weeks >= 52 and g.pips.mean() <= 0)):
            st[i] = f"{now:%Y-%m-%d} {len(g)}回で平均 {g.pips.mean():+.1f}pips"; out.append(f"紙の作戦をやめた {i}: {st[i]}")
    if out:
        json.dump(st, open(STATE, "w"), ensure_ascii=False, indent=1)
    print("打ち切り:", " / ".join(out) or "なし")
    return out


if __name__ == "__main__":
    L = main()
    if L:
        from . import notify
        notify.send("🔬 研究の成果: 打ち切り", "\n".join("・" + x for x in L), 10181046)
