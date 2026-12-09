// AI_FX の時計役 (Cloudflare Workers の定期実行)。
// GitHub の定期実行は混雑で大きく間引かれるため、Cloudflare から GitHub の実行ボタン (workflow_dispatch) を押す。
// 押すだけで、分析そのものは GitHub Actions で動く。
//   5分ごと : 5分監視 (fx-quick.yml)          … 為替市場が開いている時間だけ
//   30分ごと: 毎時の分析・朝の予想 (fx-auto.yml) … 同上。土曜 10:15〜19 (日本時間) は週次の見直しのため1回押す
//   15分ごと: 週末の速報の見張り・Discord でのボスAIとの会話 (news-watch.yml) … 市場が閉まっている間だけ
// 必要な秘密の値 (Cloudflare の Worker の設定 → 変数とシークレット): GH_TOKEN (GitHub のアクセストークン)

const REPO = "ke104-debug/fx-";

function marketOpen(d) {
  // 為替市場: 日曜 21:00 UTC 〜 金曜 22:00 UTC (夏冬で1時間ずれるが、広めに取る)
  const wd = d.getUTCDay(), h = d.getUTCHours();
  if (wd === 6) return false;
  if (wd === 0 && h < 20) return false;
  if (wd === 5 && h >= 22) return false;
  return true;
}

async function dispatch(env, workflow) {
  const r = await fetch(`https://api.github.com/repos/${REPO}/actions/workflows/${workflow}/dispatches`, {
    method: "POST",
    headers: {
      "Authorization": `Bearer ${env.GH_TOKEN}`,
      "Accept": "application/vnd.github+json",
      "User-Agent": "ai-fx-clock",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ ref: "main" }),
  });
  return `${workflow}: ${r.status}`;
}

async function tick(env, when) {
  const d = new Date(when), m = d.getUTCMinutes(), out = [];
  const weekly = d.getUTCDay() === 6 && d.getUTCHours() === 1 && m >= 15 && m < 20;   // 土曜 10:15 日本時間
  if (marketOpen(d)) {
    out.push(await dispatch(env, "fx-quick.yml"));
    if ((m >= 15 && m < 20) || (m >= 45 && m < 50)) out.push(await dispatch(env, "fx-auto.yml"));
  } else {
    if (weekly) out.push(await dispatch(env, "fx-auto.yml"));
    if (m % 15 >= 7 && m % 15 < 12) out.push(await dispatch(env, "news-watch.yml"));   // 土日もニュースを見張り、Discord の会話に答える (15分ごと)
  }
  return out;
}

// 外の見張り (2026-12-09): GitHub 側の記録が止まっていないかを、システムの外 (ここ) から確かめる。
// 5分監視は5分ごとに記録をコミットするので、市場が開いている間に最新のコミットが20分より古ければ、Discord の運用チャンネルへ直接知らせる。
// 知らせるのは30分に1回まで。Secret OPS_WEBHOOK (Discord の Webhook URL) が未設定なら何もしない。時計役の仕事 (tick) には影響させない
async function watch(env, when) {
  if (!env.OPS_WEBHOOK) return "見張り: OPS_WEBHOOK 未設定";
  const d = new Date(when);
  if (!marketOpen(d)) return "見張り: 市場が閉まっている";
  if (d.getUTCDay() === 0 && d.getUTCHours() < 21) return "見張り: 週明け直後は見ない";
  if (d.getUTCMinutes() % 30 >= 5) return "見張り: 確認は30分に1回";
  const r = await fetch(`https://api.github.com/repos/${REPO}/commits?per_page=1`, {
    headers: { "Authorization": `Bearer ${env.GH_TOKEN}`, "Accept": "application/vnd.github+json", "User-Agent": "ai-fx-clock" },
  });
  if (!r.ok) return `見張り: GitHub に聞けない ${r.status}`;
  const c = (await r.json())[0];
  const last = new Date(c.commit.committer.date);
  const age = (d - last) / 60000;
  if (age <= 20) return `見張り: OK (最新の記録 ${age.toFixed(0)}分前)`;
  await fetch(env.OPS_WEBHOOK, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ content: `🚨 外の見張り: AI_FX の記録が ${age.toFixed(0)}分止まっています (最新 ${last.toISOString()})。5分監視が動いていない可能性があります。GitHub Actions を確認してください` }),
  });
  return `見張り: 停止を通知 (${age.toFixed(0)}分)`;
}

export default {
  async scheduled(event, env, ctx) {
    ctx.waitUntil(tick(env, event.scheduledTime).then((r) => console.log(r.join(" / ") || "市場が閉まっているため何もしない")));
    ctx.waitUntil(watch(env, event.scheduledTime).then((m) => console.log(m)).catch((e) => console.log("見張りのエラー:", String(e))));
  },
  // ブラウザで開くと状態を確認できる (秘密の値は表示しない)
  async fetch(request, env) {
    const now = new Date();
    return new Response(JSON.stringify({
      name: "AI_FX の時計役", time_utc: now.toISOString(), market_open: marketOpen(now),
      token_set: Boolean(env.GH_TOKEN), ops_webhook_set: Boolean(env.OPS_WEBHOOK), repo: REPO,
    }, null, 2), { headers: { "content-type": "application/json; charset=utf-8" } });
  },
};
