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


def _balance() -> float | None:
    try:
        v = float(os.environ.get("ACCOUNT_BALANCE", "").replace(",", ""))
        return v if v > 0 else None
    except ValueError:
        return None


def _units(bal, price, risk_yen, pct):
    u = bal * pct / 100 / risk_yen
    mx = bal * LEV / price
    return int(min(u, mx) // STEP * STEP), u > mx


def render_size(args: str) -> str:
    kv = dict(x.split("=", 1) for x in args.split() if "=" in x)
    price, stop, cap = float(kv["price"]), float(kv["stop"]), float(kv["cap"])
    pct = float(kv["pct"]) if kv.get("pct") else None
    bal = _balance()
    if bal is None:
        return "💴 通貨数: 口座の金額が未登録 (GitHub の Secret『ACCOUNT_BALANCE』に登録すると、ここに通貨数が出ます)"
    risk = abs(price - stop)
    if risk <= 0:
        return "💴 通貨数: 損切りの幅が0のため計算できず"
    from .org import money
    lo, hi = money.USER_RISK
    main = pct if pct is not None else cap
    u, over = _units(bal, price, risk, main)
    L = [f"💴 **通貨数の指定: {u:,}通貨**（1回の損 = 資金の {main:.2f}%・損切りで約 {u * risk:,.0f}円。口座 {bal:,.0f}円で計算）"]
    if u < STEP:
        L[0] = f"💴 **通貨数の指定: 1,000通貨未満**（資金の {main:.2f}% だと {bal * main / 100 / risk:,.0f}通貨。最小の1,000通貨でも損切りで約 {STEP * risk:,.0f}円 = 資金の {STEP * risk / bal * 100:.2f}%）"
    ul, ovl = _units(bal, price, risk, lo)
    L.append(f"　あなたの設定 ({lo:g}%) なら {ul:,}通貨 (損切りで約 {ul * risk:,.0f}円)" + ("・証拠金 (25倍) の上限で切った" if ovl else "")
             + f"／上限 {cap:g}% は資金管理の検証の値")
    try:
        usual = int(float(os.environ.get("USUAL_UNITS", "0")))
    except ValueError:
        usual = 0
    if usual > 0:
        L.append(f"　普段の {usual:,}通貨だと損切りで約 {usual * risk:,.0f}円 = 資金の {usual * risk / bal * 100:.2f}%")
    return "\n".join(L)


def goal_yen() -> str:
    bal = _balance()
    if bal is None:
        return "　1日の目標 (資金の1%): 口座の金額が未登録 (Secret『ACCOUNT_BALANCE』)"
    return f"　1日の目標 (資金の1%): 約 {bal * 0.01:,.0f}円 (口座 {bal:,.0f}円で計算)"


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
