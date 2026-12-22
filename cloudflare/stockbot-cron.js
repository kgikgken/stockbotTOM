// stockbot-cron: 平日の朝 8:27 に GitHub Actions の日報（stockbot-scheduler）を起動する Cloudflare Worker。
//
// GitHub の定期実行は何時間も遅れたり来なかったりするため、時刻どおりに動く Cloudflare の
// Cron Trigger から起動する。Cloudflare の設定:
//   - Secret  GH_TOKEN … GitHub の fine-grained token（stockbotTOM だけ、Actions: Read and write）
//   - Cron Trigger     … 27 23 * * *（UTC。日本時間の毎日 8:27。土日はこのコードで止める）
// 祝日・年末年始は GitHub 側（stockbot/clock.py）で止める。
//
// 23:27 UTC 以外の Cron Trigger で動いたときは「確かめ」: 本番と同じ流れを LINE に送らずに通す（dry_run）。
// トークンを入れ替えたときに、数分後の Cron Trigger を一時的に足して使う（使い方は CLAUDE.md）。
//
// トークンの期限（GitHub が応答のヘッダーで返す）を日報に渡し、期限が近づいたら日報に一行出す。

const REPO = "kgikgken/stockbotTOM";
const WORKFLOW = "main.yml";
const MAIN_HOUR = 23; // UTC
const MAIN_MINUTE = 27;
const ATTEMPTS = 3;
const RETRY_MS = 20000;

export default {
  async scheduled(event, env, ctx) {
    ctx.waitUntil(run(env, new Date(event.scheduledTime)));
  },
  async fetch() {
    return new Response("stockbot-cron: ok");
  },
};

function headers(env) {
  return {
    Authorization: "Bearer " + env.GH_TOKEN,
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
  const url = "https://api.github.com/repos/" + REPO + "/actions/workflows/" + WORKFLOW + "/dispatches";
  try {
    const r = await fetch(url, {
      method: "POST",
      headers: headers(env),
      body: JSON.stringify({ ref: "main", inputs }),
    });
    // 起動できたら 204（応答に中身がある版では 200）
    return { ok: r.ok, status: r.status, text: r.ok ? "" : (await r.text()).slice(0, 300) };
  } catch (e) {
    return { ok: false, status: 0, text: String(e).slice(0, 300) };
  }
}

async function run(env, at) {
  const main = at.getUTCHours() === MAIN_HOUR && at.getUTCMinutes() === MAIN_MINUTE;
  const label = main ? "本番" : "確かめ（LINE には送らない）";
  const dow = new Date(at.getTime() + 9 * 3600 * 1000).getUTCDay(); // 日本時間の曜日
  if (main && (dow === 0 || dow === 6)) {
    console.log("土日なので起動しない");
    return;
  }
  if (!env.GH_TOKEN) {
    console.error("GH_TOKEN が未設定なので起動できない");
    return;
  }
  const expires = await tokenExpiry(env);
  const inputs = { source: "worker", token_expires: expires };
  if (!main) inputs.dry_run = "true";
  for (let i = 1; i <= ATTEMPTS; i++) {
    const res = await dispatch(env, inputs);
    if (res.ok) {
      console.log(label + ": 起動した（" + res.status + "、トークンの期限 " + (expires || "不明") + "）");
      return;
    }
    console.error(label + ": 起動に失敗 " + i + "/" + ATTEMPTS + " 回目: " + res.status + " " + res.text);
    if (i < ATTEMPTS) await new Promise((resolve) => setTimeout(resolve, RETRY_MS));
  }
}
