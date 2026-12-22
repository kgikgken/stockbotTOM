// Worker のテスト（ネットにはつながない）: node --test cloudflare/stockbot-cron.test.mjs
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const copy = join(mkdtempSync(join(tmpdir(), "worker-")), "worker.mjs");
writeFileSync(copy, readFileSync(join(here, "stockbot-cron.js"), "utf8"));
const worker = (await import(pathToFileURL(copy))).default;

async function fire(iso, env, statuses = [204]) {
  const calls = [];
  const logs = [];
  const saved = { fetch: globalThis.fetch, setTimeout: globalThis.setTimeout, log: console.log, error: console.error };
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url, method: init.method || "GET", auth: init.headers.Authorization, body: init.body && JSON.parse(init.body) });
    if (url.endsWith("/rate_limit")) {
      return new Response("{}", { headers: { "github-authentication-token-expiration": "2027-12-20 15:00:00 UTC" } });
    }
    const s = statuses.length > 1 ? statuses.shift() : statuses[0];
    return new Response(s === 204 ? null : "{\"message\":\"x\"}", { status: s });
  };
  globalThis.setTimeout = (fn) => saved.setTimeout(fn, 0);
  console.log = (m) => logs.push(m);
  console.error = (m) => logs.push(m);
  try {
    let p;
    await worker.scheduled({ scheduledTime: Date.parse(iso), cron: "x" }, env, { waitUntil: (x) => (p = x) });
    await p;
  } finally {
    Object.assign(globalThis, { fetch: saved.fetch, setTimeout: saved.setTimeout });
    console.log = saved.log;
    console.error = saved.error;
  }
  return { posts: calls.filter((c) => c.method === "POST"), calls, logs };
}

const env = { GH_TOKEN: "test-token" };

test("平日 8:27（日本時間）は本番として1回だけ起動する", async () => {
  const { posts, logs } = await fire("2026-12-22T23:27:00Z", env); // 12/23（水）8:27
  assert.equal(posts.length, 1);
  assert.equal(posts[0].url, "https://api.github.com/repos/kgikgken/stockbotTOM/actions/workflows/main.yml/dispatches");
  assert.equal(posts[0].auth, "Bearer test-token");
  assert.deepEqual(posts[0].body, { ref: "main", inputs: { source: "worker", token_expires: "2027-12-20 15:00:00 UTC" } });
  assert.match(logs[0], /^本番: 起動した（204/);
});

test("土日（日本時間）は起動しない。月曜の朝は起動する", async () => {
  assert.equal((await fire("2026-12-25T23:27:00Z", env)).calls.length, 0); // 12/26（土）
  assert.equal((await fire("2026-12-26T23:27:00Z", env)).calls.length, 0); // 12/27（日）
  assert.equal((await fire("2026-12-27T23:27:00Z", env)).posts.length, 1); // 12/28（月）
});

test("ほかの時刻は確かめ: 曜日に関係なく dry_run で起動する", async () => {
  const { posts, logs } = await fire("2026-12-26T04:15:00Z", env);
  assert.equal(posts.length, 1);
  assert.equal(posts[0].body.inputs.dry_run, "true");
  assert.match(logs[0], /^確かめ（LINE には送らない）: 起動した/);
});

test("トークンが無ければ何も呼ばずにログに残す", async () => {
  const { calls, logs } = await fire("2026-12-22T23:27:00Z", {});
  assert.equal(calls.length, 0);
  assert.match(logs[0], /GH_TOKEN が未設定/);
});

test("失敗したら3回まで試し、ログにトークンを出さない", async () => {
  const bad = await fire("2026-12-22T23:27:00Z", env, [401]);
  assert.equal(bad.posts.length, 3);
  assert.equal(bad.logs.length, 3);
  assert.match(bad.logs[2], /起動に失敗 3\/3 回目: 401/);
  assert.ok(!bad.logs.join("").includes("test-token"));
  const again = await fire("2026-12-22T23:27:00Z", env, [502, 204]);
  assert.equal(again.posts.length, 2);
  assert.match(again.logs[1], /起動した/);
});
