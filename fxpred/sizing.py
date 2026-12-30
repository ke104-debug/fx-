"""チャンス通知の通貨数 (2026-12-04 利用者の指示: 『総資産の把握が必要。チャンス通知の時に通貨数の指定も』)。
口座の金額・普段の通貨数は公開のリポジトリにもログにも出さない:
- 値は GitHub の Secret (ACCOUNT_BALANCE = 口座の金額 (円)、USUAL_UNITS = 普段の通貨数) から読む
- 通知の本文には目印 [[SIZE ...]] / [[GOAL_YEN]] だけを入れ、Discord に送る直前 (notify.send) に数字へ置き換える。
  実行ログ (公開) に出る本文は目印のまま。記録 (journal) にも金額・通貨数は書かない
通貨数 = 口座 × 1回の損の割合 ÷ 損切りまでの幅 (円/通貨)。1,000通貨単位で切り捨て。証拠金 (25倍) で持てる量も超えない"""
import os
import re

LEV = 25.0
STEP = 1000
_SIZE = re.compile(r"\[\[SIZE ([^\]]*)\]\]")


def marker(price: float, stop: float, key: str, pct: float | None, cap: float) -> str:
    return f"[[SIZE price={price:.3f} stop={stop:.3f} key={key} pct={'' if pct is None else f'{pct:.3f}'} cap={cap:g}]]"


ROOT = os.path.join(os.path.dirname(__file__), "..")
BASE = os.path.join(ROOT, "journal", "balance_base.json")      # 中身は『登録した金額の目印 (読めない符号)』と『登録に気づいた時刻』だけ。金額は書かない
_EST = {}


def _registered() -> float | None:
    try:
        v = float(os.environ.get("ACCOUNT_BALANCE", "").replace(",", ""))
        return v if v > 0 else None
    except ValueError:
        return None


def _since(bal0: float) -> str:
    """Secret の金額が変わった (利用者が更新した) 時刻。金額そのものは残さず、Webhook の URL (別の Secret) を鍵にした符号で見分ける"""
    import hashlib, hmac, json, time
    key = os.environ.get("DISCORD_WEBHOOK_URL") or os.environ.get("DISCORD_WEBHOOK_URL_OPS")
    if not key:          # 鍵 (別の Secret) が無いと、符号から金額を当てられてしまうので何も書かない
        raise RuntimeError("鍵なし")
    key = key.encode()
    tag = hmac.new(key, f"{bal0:.0f}".encode(), hashlib.sha256).hexdigest()[:16]
    try:
        b = json.load(open(BASE))
    except Exception:
        b = {}
    if b.get("tag") != tag:
        b = {"note": "口座の金額の見積もりの起点 (2026-12-06 利用者の選択『2』)。tag は金額を読めない符号 (金額は Secret だけ)",
             "tag": tag, "since": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
        os.makedirs(os.path.dirname(BASE), exist_ok=True)
        json.dump(b, open(BASE, "w"), ensure_ascii=False, indent=1)
    return b["since"]


def estimate() -> dict | None:
    """口座の金額の見積もり = 登録した金額 + 登録の後に『自分の取引を登録』で記録した取引の損益。
    数量は記録していない (公開のため) ので、普段の通貨数 (USUAL_UNITS) で持ったとみなす。無ければ、その時の通貨数の指定どおり
    (資金の USER_RISK[0]% を損切りの幅で割った数) で持ったとみなす。登録していない取引は入らない"""
    bal0 = _registered()
    if bal0 is None:
        return None
    if "v" in _EST and _EST.get("bal0") == bal0:
        return _EST["v"]
    out = {"bal": bal0, "bal0": bal0, "n": 0, "pnl": 0.0, "since": None, "path": []}      # path = (決済の時刻, その後の見積もり)。メモリーの中だけ
    try:
        import pandas as pd
        from .org import money
        since = _since(bal0)
        out["since"] = since
        c = pd.read_csv(os.path.join(ROOT, "journal", "closed.csv"))
        u = c[c.id.astype(str).str.startswith("U-") & (c.closed.astype(str) >= since)].sort_values("closed")
        try:
            usual = int(float(os.environ.get("USUAL_UNITS", "0") or 0))
        except ValueError:
            usual = 0
        bal = bal0
        for r in u.itertuples():
            pips = float(r.pips)
            if usual > 0:
                units = usual
            else:
                rp = float(r.risk_pips) if pd.notna(r.risk_pips) and float(r.risk_pips) > 0 else None
                if rp is None:
                    continue
                units = int(bal * money.USER_RISK[0] / 100 / (rp / 100) // STEP * STEP)
            bal += pips / 100 * units
            out["n"] += 1
            out["path"].append((str(r.closed), bal))
        out["pnl"] = bal - bal0
        out["bal"] = max(bal, 1.0)
        out["ok"] = True
    except Exception as e:
        print("(口座の見積もり) エラー:", type(e).__name__)
    _EST.update({"v": out, "bal0": bal0})
    return out


def account_drawdown(since: str | None = None) -> dict | None:
    """口座の見積もりの、最高からの下落 (%)。since (UTC) より後の決済だけで数える。見積もれない時は None。
    返すのは % だけで、金額は返さない・書かない (2026-12-24 見直し1: 全停止の安全装置が、利用者の実際の量を見ていなかった)"""
    e = estimate()
    if not e or not e.get("ok"):
        return None
    since = str(since or "")[:16].replace("T", " ")
    before = [b for t, b in e["path"] if since and t < since]
    eq = before[-1] if before else e["bal0"]
    peak, dds = eq, [0.0]
    for t, b in e["path"]:
        if since and t < since:
            continue
        peak = max(peak, b)
        dds.append(max(0.0, 1 - max(b, 0.0) / peak) * 100)
    return {"ok": True, "dd_pct": round(dds[-1], 2), "max_dd_pct": round(max(dds), 2), "n": len(dds) - 1}


def _balance() -> float | None:
    e = estimate()
    return e["bal"] if e else None


def _bal_note() -> str:
    e = estimate()
    if not e or not e["n"]:
        return f"口座 {e['bal']:,.0f}円で計算" if e else ""
    return (f"口座 約{e['bal']:,.0f}円で計算 = 登録 {e['bal0']:,.0f}円 + 登録後のあなたの取引 {e['n']}回 {e['pnl']:+,.0f}円 (見積もり。"
            "ずれてきたら Secret を更新)")


def _units(bal, price, risk_yen, pct):
    u = bal * pct / 100 / risk_yen
    mx = bal * LEV / price
    return int(min(u, mx) // STEP * STEP), u > mx


def render_size(args: str) -> str:
    """リスク管理部の通貨数の指定 (2026-12-06 利用者『リスク管理部に、口座の管理とかけるロット数の指定させたい』)。
    口座の見積もり・今日の損失の残り (日 -DAY_R R まで) を見て数を決める。残りが1R未満の時は、損切りになっても -DAY_R R を超えないよう
    数を減らす (減らすだけ。増やすことはしない。CLAUDE.md『量を広げない』)"""
    kv = dict(x.split("=", 1) for x in args.split() if "=" in x)
    price, stop, cap = float(kv["price"]), float(kv["stop"]), float(kv["cap"])
    pct = float(kv["pct"]) if kv.get("pct") else None
    bal = _balance()
    head = "💴【リスク管理部】"
    if bal is None:
        return head + "通貨数: 口座の金額が未登録 (GitHub の Secret『ACCOUNT_BALANCE』に登録すると、ここに通貨数が出ます)"
    risk = abs(price - stop)
    if risk <= 0:
        return head + "通貨数: 損切りの幅が0のため計算できず"
    from .org import money, riskauto
    lv = riskauto.level()
    auto = riskauto.pct(key=kv.get("key"), cap_value=cap, lv=lv)    # 2026-12-09 利用者『張りはシステムに任せる』
    # 2026-12-10 (Gemini との議論): AI の会議の推奨で張りを下げていたが、AI が呼べた時 (約2割) と呼べない時で別の決まりになり、
    # 検証していない AI が張りを変えていた。→ 張りはシステムの自動の値だけ。AI の推奨は参考として書き、council.csv で成績を記録し続ける
    main = auto
    d = money.today_R()
    op = money.open_risk_R()                                      # 見張り中の取引が損切りになった時の損 (R)。2026-12-08 組織の問題④
    rem = None if d is None else money.DAY_R + min(d, 0.0) - op  # 今日 -DAY_R R までの残り (R)。見張り中の損も引く
    from .org import allocator
    want = max(auto / allocator.UNIT_PCT, 1e-9)                   # この1回の損 (R)。滑りの余裕 SLIP_R を残して -DAY_R R に収める (2026-12-30)
    k = 1.0 if rem is None else min(1.0, max(rem - allocator.SLIP_R, 0.0) / want)
    u, over = _units(bal, price, risk, main * k)
    cut = (f"・直近24時間の残りが {rem:.1f}R (見張り中の損 {op:.1f}R を引いた) なので {k:.0%} に減らした" if op > 0 else f"・直近24時間の残りが {rem:.1f}R なので {k:.0%} に減らした") if k < 1 else ""
    L = [f"{head}**通貨数の指定: {u:,}通貨**（1回の損 = 資金の {main * k:.2f}%・損切りで約 {u * risk:,.0f}円{cut}）"]
    if lv["level"] == "stopped":
        L[0] = f"{head}**通貨数の指定: 0通貨 (全停止中)**（{riskauto.stop_message(lv)}）"
    elif k <= 0:
        L[0] = (f"{head}**通貨数の指定: 0通貨 (見送り)**（直近24時間の結果と見張り中の取引の損切りを合わせると、止める線 -{money.DAY_R:.0f}R に届くため。"
                "入るなら見張り中の取引の損切りを建値へ上げるか、決済してから）")
    elif u < STEP:
        L[0] = (f"{head}**通貨数の指定: 1,000通貨未満**（資金の {main * k:.2f}% だと {bal * main * k / 100 / risk:,.0f}通貨。"
                f"最小の1,000通貨でも損切りで約 {STEP * risk:,.0f}円 = 資金の {STEP * risk / bal * 100:.2f}%{cut}）")
    if pct is not None and abs(pct - auto) > 1e-9:
        L.append(f"　参考: AI の会議の推奨は資金の {pct:.2f}% (検証前なので張りには使わない)")
    L.append(f"　{_bal_note()}")
    if d is not None:
        L.append(f"　直近24時間の合図の結果 {d:+.1f}R" + (f"・見張り中の取引が損切りなら さらに -{op:.1f}R" if op > 0 else "") + f"・止める線 (-{money.DAY_R:.0f}R) まで残り {rem:.1f}R")
    L.append("　" + riskauto.describe(lv))
    try:
        usual = int(float(os.environ.get("USUAL_UNITS", "0") or 0))
    except ValueError:
        usual = 0
    if usual > 0:
        L.append(f"　普段の {usual:,}通貨だと損切りで約 {usual * risk:,.0f}円 = 資金の {usual * risk / bal * 100:.2f}%")
    return "\n".join(L)


def goal_yen() -> str:
    bal = _balance()
    if bal is None:
        return "　💴【リスク管理部】口座の金額が未登録 (Secret『ACCOUNT_BALANCE』)"
    return f"　💴【リスク管理部】1日の目標 (資金の1%): 約 {bal * 0.01:,.0f}円・{_bal_note()}"


def fill(text: str) -> str:
    """Discord に送る直前に目印を数字へ置き換える"""
    if "[[" not in text:
        return text
    try:
        text = _SIZE.sub(lambda m: render_size(m.group(1)), text)
        return text.replace("[[GOAL_YEN]]", goal_yen())
    except Exception as e:
        print("(通貨数) 計算のエラー:", type(e).__name__)
        return _SIZE.sub("💴 通貨数: 計算できず", text).replace("[[GOAL_YEN]]", "")
