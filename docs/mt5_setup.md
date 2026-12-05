# MT5 をつなぐ手順 (2026-12-05)

目的: 短い足 (組織E など) の精度を上げるため、Yahoo より正確な 1分足・5分足と実際のスプレッドを MT5 から取る。
**注文は出さない** (読み取りだけ)。口座の番号・パスワード・残高はどこにも書かない。

## あなたのパソコン (Windows) ですること
1. MT5 を起動し、デモ口座 (または口座) にログインしたままにする。気配値表示にドル円を出す
2. Python (3.10 以上) と Git を入れる (入っていなければ)
3. PowerShell でリポジトリを取ってくる (まだなら)
   ```
   git clone https://github.com/ke104-debug/fx-.git
   cd fx-
   pip install MetaTrader5 pandas
   ```
4. つながるかの確認 (業者名・デモか本番か・ドル円の名前・スプレッド・取れた足の本数が出る)
   ```
   python tools/mt5_bridge.py --check
   ```
5. 出た内容を Claude に伝える (口座番号・残高は伝えない)

## その後 (確認が取れてから)
- `python tools/mt5_bridge.py --loop 300 --push` で、5分ごとに data-mt5 ブランチへ送り続ける (GitHub に push できる設定が必要)
- 5分監視 (GitHub Actions) が data-mt5 の足を使うように切り替える。古い時 (パソコンが止まっている時) は今までどおり Yahoo を使う
- 実際のスプレッドで、組織E などの検証の手数料を計算し直す
