// stockbot-cron: 平日の朝に GitHub Actions の日報（stockbot-scheduler）を起動する Cloudflare Worker。
//
// GitHub の定期実行は何時間も遅れたり来なかったりするため、時刻どおりに動く Cloudflare の
// Cron Trigger から起動する。設定（Cloudflare のダッシュボード）:
//   - Secret  GH_TOKEN … GitHub の fine-grained token（stockbotTOM だけ、Actions: Read and write）
//   - Cron Trigger     … 27 23 * * *（UTC。日本時間の毎日 8:27。土日はこのコードで止める）
// 祝日・年末年始は GitHub 側（stockbot/clock.py）で止める。
//
// トークンの期限（GitHub が応答のヘッダーで返す）を日報に渡し、期限が近づいたら日報に一行出す。

const REPO = "kgikgken/stockbotTOM";
const WORKFLOW = "main.yml";

export default {
  async scheduled(event, env, ctx) {
    ctx.waitUntil(run(env));
  },
  async fetch(request, env) {
    return new Response("stockbot-cron: ok\n");
  },
};

function jstNow() {
  return new Date(Date.now() + 9 * 3600 * 1000);
}

function headers(env) {
  return {
    Authorization: `Bearer ${env.GH_TOKEN}`,
    Accept: "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "stockbot-cron",
  };
}

async function tokenExpiry(env) {
  try {
    const r = await fetch("https://api.github.com/rate_limit", { headers: headers(env) });
    return r.headers.get("github-authentication-token-expiration") || "";
  } catch (e) {
    return "";
  }
}

async function dispatch(env, inputs) {
  const url = `https://api.github.com/repos/${REPO}/actions/workflows/${WORKFLOW}/dispatches`;
  const body = { ref: "main" };
  if (inputs) body.inputs = inputs;
  const r = await fetch(url, { method: "POST", headers: headers(env), body: JSON.stringify(body) });
  return { status: r.status, text: r.status === 204 ? "" : await r.text() };
}

async function run(env) {
  const dow = jstNow().getUTCDay();
  if (dow === 0 || dow === 6) return; // 土日は動かさない
  const expires = await tokenExpiry(env);
  for (let attempt = 0; attempt < 3; attempt++) {
    let res = await dispatch(env, { source: "worker", token_expires: expires });
    if (res.status === 422) {
      // ワークフローがまだ inputs に対応していない（古い版）ときは、inputs なしで起動する
      res = await dispatch(env, null);
    }
    if (res.status === 204) {
      console.log(`dispatched (token expires: ${expires || "unknown"})`);
      return;
    }
    console.log(`dispatch failed: ${res.status} ${res.text}`);
    await new Promise((resolve) => setTimeout(resolve, 20000));
  }
}
