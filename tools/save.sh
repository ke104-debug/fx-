#!/bin/bash
# 記録をリポジトリに保存する (GitHub Actions の中で使う)。使い方: bash tools/save.sh "メッセージ" ファイルやフォルダ...
# 2026-11-27 の点検で発覚: 以前はぶつかった時に git reset --hard で、その回の記録 (見張り中の取引を含む) を捨てていた。
# → 最新を取り込んでやり直す。自動で合わせられない時は、こちらの記録を残して合わせる。記録は捨てない
msg="$1"; shift
for f in "$@"; do [ -e "$f" ] && git add "$f"; done
git diff --cached --quiet && exit 0
git commit -qm "$msg"
# 2026-12-29: GitHub との通信 (fetch・push) は1回30秒で打ち切る。全体も150秒を過ぎたらやり直さない (手元のコミットは残り、次の保存で一緒に送る)
b=$(git rev-parse --abbrev-ref HEAD); t="${GIT_NET_TIMEOUT:-30}"; SECONDS=0
push() { timeout -k 5 "$t" git push -q origin "HEAD:$b"; }
for i in 1 2 3 4 5; do
  if timeout -k 5 "$t" git fetch -q origin "$b"; then
    if git rebase -q --autostash "origin/$b"; then
      push && exit 0
    else
      git rebase --abort 2>/dev/null
      git merge -q --autostash -X ours --no-edit "origin/$b" && push && exit 0
    fi
  fi
  [ $SECONDS -gt 150 ] && break
  sleep $((i * 5))
done
echo "::warning::保存に失敗 ($i 回試した)"
echo "保存に失敗 ($i 回試した)"
exit 0
