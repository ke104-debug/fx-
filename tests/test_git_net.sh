#!/bin/bash
# tools/pull.sh・tools/save.sh の試験 (手元の仮のリポジトリだけを使う)。bash tests/test_git_net.sh
set -u
T=$(cd "$(dirname "$0")/../tools" && pwd); W=$(mktemp -d); trap 'rm -rf "$W"' EXIT; cd "$W" || exit 1
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t
unset GIT_NET_TIMEOUT
ok() { echo "OK $1"; }; ng() { echo "NG $1"; exit 1; }
git init -q --bare -b main o.git; git clone -q o.git a 2>/dev/null
(cd a && git checkout -q -b main 2>/dev/null; echo 1 > j; echo x > k; git add .; git commit -qm 0; git push -q origin HEAD:main)
git clone -q --depth 1 "file://$W/o.git" b
(cd a && echo 2 >> j && bash "$T/save.sh" m j) && [ "$(git -C o.git show main:j | tail -1)" = 2 ] && ok 保存 || ng 保存
(cd b && echo y >> k && bash "$T/pull.sh") && grep -q 2 b/j && grep -q y b/k && ok "取り込み・書きかけも残る" || ng 取り込み
(cd a && echo A >> j && bash "$T/save.sh" m j); (cd b && echo B >> j && bash "$T/save.sh" m j)
git -C o.git show main:j | grep -q B && [ -z "$(git -C b ls-files -u)" ] && [ ! -d b/.git/rebase-merge ] && ok "ぶつかっても保存" || ng ぶつかり
# 固まる通信: 接続を受けて何も返さない相手
python3 -c "
import socket,time
s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen(50); print(s.getsockname()[1],flush=True); time.sleep(120)" > port & P=$!
sleep 1; url="http://127.0.0.1:$(cat port)/x.git"; good=$(git -C b remote get-url origin)
git -C b remote set-url origin "$url"; export GIT_NET_TIMEOUT=2 no_proxy=127.0.0.1
SECONDS=0; (cd b && bash "$T/pull.sh" >/dev/null); r=$?; [ $r = 1 ] && [ $SECONDS -ge 3 ] && [ $SECONDS -lt 12 ] && ok "固まっても打ち切る (${SECONDS}秒)" || ng "打ち切り r=$r ${SECONDS}秒"
git -C b add k; git -C b commit -qm k; git -C b remote set-url origin "$good"; unset GIT_NET_TIMEOUT
(cd b && echo C >> j && bash "$T/save.sh" m j) && git -C o.git show main:j | grep -q C && git -C o.git show main:k | grep -q y && ok "送れなかった分も次の保存で届く" || ng 復帰
kill $P
