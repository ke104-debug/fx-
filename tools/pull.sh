#!/bin/bash
# 最新の記録を取り込む (GitHub Actions の中で使う)。取り込めたら 0、だめなら 1 (手元の記録はそのまま残る)。
# 2026-12-29: git pull に時間制限が無く、GitHub との通信が39分固まって5分監視が止まった (12/28 23:31〜0:11 日本時間)。
# → 通信 (fetch) だけを30秒で打ち切り、1回やり直す。取り込み (rebase) は手元の処理なので途中で切らない (切ると記録が中途半端になる)
b=$(git rev-parse --abbrev-ref HEAD); t="${GIT_NET_TIMEOUT:-30}"
for i in 1 2; do
  if timeout -k 5 "$t" git fetch -q origin "$b"; then
    git rebase -q --autostash "origin/$b" && exit 0
    git rebase --abort 2>/dev/null
    exit 1
  fi
  echo "最新の記録の取り込みに失敗 ($i 回目・制限 ${t}秒)"
done
exit 1
