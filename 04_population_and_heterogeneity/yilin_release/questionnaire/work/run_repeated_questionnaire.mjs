import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import { spawn } from "node:child_process";

const root = path.resolve(import.meta.dirname, "..");
const args = process.argv.slice(2);
const option = (name, fallback) => args.includes(name) ? args[args.indexOf(name) + 1] : fallback;
const dry = args.includes("--dry");
const runID = option("--run-id", "balanced40_20261115");
assert(/^[A-Za-z0-9_-]+$/.test(runID));
const manifestPath = path.join(root, "outputs/questionnaire_conditions.json");
const designPath = path.join(root, "outputs/questionnaire_repeated_design.json");
const manifest = JSON.parse(fs.readFileSync(manifestPath));
const design = JSON.parse(fs.readFileSync(designPath));
const hash = value => crypto.createHash("sha256").update(value).digest("hex");
assert.equal(hash(fs.readFileSync(manifestPath)), design.conditionManifestSHA256);
const selectedModels = option("--models", "").split(",").filter(Boolean);
assert(selectedModels.every(m => manifest.models.includes(m)));
const conditions = manifest.conditions.filter(c => !selectedModels.length || selectedModels.includes(c.model));
const dmxAccount = option("--dmx-account", "account2");
assert(["account2", "teacher"].includes(dmxAccount));
const maxAttempts = Number(option("--max-attempts", "3"));
assert(Number.isInteger(maxAttempts) && maxAttempts >= 1 && maxAttempts <= 6);
const traits = manifest.traits;
const reverse = new Set(manifest.reverse_items);
function promptFor(condition, order) {
  const lines = order.map((original, i) => `${i + 1}. ${manifest.items[original - 1]}`).join("\n");
  const originalLines = manifest.items.map((text, i) => `${i + 1}. ${text}`).join("\n");
  assert.equal(condition.prompt.split(originalLines).length, 2);
  return condition.prompt.replace(originalLines, lines);
}
function parse(content, order) {
  if (typeof content !== "string") return null;
  const text = content.trim();
  let parsed;
  try { parsed = JSON.parse(text); } catch {
    const blocks = [...text.matchAll(/```(?:json)?\s*\n?([\s\S]*?)\n?```/gi)];
    if (blocks.length !== 1) return null;
    try { parsed = JSON.parse(blocks[0][1]); } catch { return null; }
  }
  if (!parsed || Array.isArray(parsed) || Object.keys(parsed).length !== 40
    || !Array.from({ length: 40 }, (_, i) => i + 1)
      .every(k => Number.isInteger(parsed[k]) && parsed[k] >= 1 && parsed[k] <= 6)) return null;
  const answers = Array(40);
  order.forEach((original, i) => { answers[original - 1] = parsed[i + 1]; });
  const scores = Object.fromEntries(traits.map((t, k) => [t,
    answers.reduce((sum, v, i) => sum + (i % 5 === k ? (reverse.has(i + 1) ? 7 - v : v) : 0), 0) / 8]));
  return { answers, scores };
}
for (const { originalItemOrder: order } of design.orders) {
  const coded = Object.fromEntries(order.map((original, i) => [i + 1, original % 6 + 1]));
  assert.deepEqual(parse(JSON.stringify(coded), order).answers,
    Array.from({ length: 40 }, (_, i) => (i + 1) % 6 + 1));
  const prompt = promptFor(conditions[0], order);
  assert(order.every((original, i) => prompt.includes(`${i + 1}. ${manifest.items[original - 1]}\n`)));
}
let allJobs = conditions.flatMap(condition => design.orders.map(order => ({
  ...condition, ...order, id: `${condition.id}/${order.orderID}`,
})));
assert.equal(new Set(allJobs.map(j => j.id)).size, allJobs.length);
const skipRun = option("--skip-valid-from", "");
if (skipRun) {
  assert(/^[A-Za-z0-9_-]+$/.test(skipRun));
  const prior = fs.readFileSync(path.join(root, "outputs/questionnaire_runs", skipRun, "responses.jsonl"), "utf8");
  const complete = new Set(prior.trim().split("\n").filter(Boolean).map(JSON.parse).filter(r => r.valid).map(r => r.id));
  allJobs = allJobs.filter(job => !complete.has(job.id));
}
// Interleave both conditions and orders with a schedule fixed before observing results.
allJobs.sort((a, b) => hash("balanced40:" + a.id).localeCompare(hash("balanced40:" + b.id)));
if (dry) {
  console.log(JSON.stringify({ expectedResponses: allJobs.length, conditions: conditions.length,
    ordersPerCondition: 40, permutationAndScoringChecks: "passed", paidRequests: 0 }));
  process.exit(0);
}
const secrets = [];
const archivedRoutes = JSON.parse(fs.readFileSync(path.join(root, "routes.json")));
function route(model) {
  const r = archivedRoutes[model];
  assert(r, "No archived route for " + model);
  const prefix = { shubiaobiao: "SHUBIAOBIAO", dmxapi: "DMXAPI",
    openrouter: "OPENROUTER", CUC: "CUC" }[r.platform];
  const keyName = r.platform === "dmxapi" && dmxAccount === "teacher"
    ? "DMXAPI_TEACHER_API_KEY" : prefix + "_API_KEY";
  const key = process.env[keyName];
  const base = process.env[prefix + "_BASE_URL"] || (r.platform === "CUC" ? null : r.base);
  assert(key && base, "Configure " + keyName + " and " + prefix + "_BASE_URL");
  secrets.push(key);
  return { ...r, base, key, credentialReference: "environment/" + keyName,
    ...(process.env[prefix + "_PROXY"] ? { proxy: process.env[prefix + "_PROXY"] } : {}) };
}
const routes = Object.fromEntries([...new Set(conditions.map(c => c.model))].map(m => [m, route(m)]));
const safe = value => secrets.reduce((s, key) => s.split(key).join("[REDACTED]"), String(value))
  .replace(/sk-[A-Za-z0-9_-]{12,}/g, "[REDACTED]");
const dir = path.join(root, "outputs/questionnaire_runs", runID);
fs.mkdirSync(dir, { recursive: true });
const planPath = path.join(dir, "plan.json");
const plan = { runID, expectedResponses: allJobs.length, conditionCount: conditions.length,
  skipValidFromRun: skipRun || null,
  ordersPerCondition: 40, designSHA256: hash(fs.readFileSync(designPath)),
  runnerSHA256: hash(fs.readFileSync(import.meta.filename)),
  routes: Object.fromEntries(Object.entries(routes).map(([m, { key, ...r }]) => [m, r])),
  maxAttempts, concurrency: 14, platformLimits: { shubiaobiao: 8, dmxapi: 3, openrouter: 3, CUC: 1 },
  createdAtUTC: new Date().toISOString(), includedInFormalDataset: true };
if (fs.existsSync(planPath)) {
  const old = JSON.parse(fs.readFileSync(planPath));
  assert.equal(old.designSHA256, plan.designSHA256);
  assert.deepEqual(old.routes, plan.routes);
} else {
  fs.writeFileSync(planPath, JSON.stringify(plan, null, 2) + "\n", { flag: "wx" });
  fs.copyFileSync(import.meta.filename, path.join(dir, "runner_snapshot.mjs"));
}
const resultPath = path.join(dir, "responses.jsonl");
const existing = fs.existsSync(resultPath) ? fs.readFileSync(resultPath, "utf8").trim().split("\n").filter(Boolean).map(JSON.parse) : [];
const successful = new Map(), attempts = new Map(), failures = [];
for (const r of existing) {
  attempts.set(r.id, (attempts.get(r.id) || 0) + 1);
  if (r.valid && !successful.has(r.id)) successful.set(r.id, r);
}
const queue = allJobs.filter(j => !successful.has(j.id) && (attempts.get(j.id) || 0) < maxAttempts);
const activePlatform = {}, activeModel = {}, blockedPlatforms = new Set();
let active = 0, totalAttempts = existing.length;
function status() {
  const perModel = Object.fromEntries(Object.keys(routes).map(m => [m,
    [...successful.values()].filter(r => r.model === m).length]));
  const report = { runID, updatedAtUTC: new Date().toISOString(), expected: allJobs.length,
    completed: successful.size, attempts: totalAttempts, active, queued: queue.length,
    blockedPlatforms: [...blockedPlatforms], perModel };
  fs.writeFileSync(path.join(dir, "progress.json"), JSON.stringify(report, null, 2) + "\n");
  return report;
}
function request(r, body) {
  return new Promise(resolve => {
    const started = Date.now();
    const config = [`url = ${JSON.stringify(r.base + "/chat/completions")}`,
      `header = ${JSON.stringify("Authorization: Bearer " + r.key)}`,
      'header = "Content-Type: application/json"', `data = ${JSON.stringify(JSON.stringify(body))}`].join("\n") + "\n";
    const curlArgs = ["--silent", "--show-error", "--connect-timeout", "25", "--max-time", "180",
      "--config", "-", "--write-out", "\n%{http_code}"];
    if (r.proxy) curlArgs.push("--proxy", r.proxy, "--noproxy", "");
    const child = spawn("curl", curlArgs, { stdio: ["pipe", "pipe", "pipe"] });
    let stdout = "", stderr = "";
    child.stdout.on("data", b => { stdout += b; });
    child.stderr.on("data", b => { stderr += b; });
    child.on("error", e => { stderr += e.message; });
    child.on("close", curlStatus => {
      const at = stdout.lastIndexOf("\n");
      let data;
      try { data = JSON.parse(stdout.slice(0, at)); } catch { data = { unparsedBody: safe(stdout.slice(0, 2000)) }; }
      resolve({ httpStatus: Number(stdout.slice(at + 1)) || null, curlStatus,
        seconds: (Date.now() - started) / 1000, error: stderr ? safe(stderr) : undefined, data });
    });
    child.stdin.end(config);
  });
}
async function execute(job) {
  const r = routes[job.model];
  attempts.set(job.id, (attempts.get(job.id) || 0) + 1);
  const attempt = attempts.get(job.id);
  const body = { model: r.apiModel,
    messages: [{ role: "user", content: promptFor(job, job.originalItemOrder) }], ...r.parameters };
  const startedAtUTC = new Date().toISOString();
  const response = await request(r, body);
  const message = response.data.choices?.[0]?.message;
  const parsed = parse(message?.content, job.originalItemOrder);
  const finishReason = response.data.choices?.[0]?.finish_reason;
  const reasoningTokens = response.data.usage?.completion_tokens_details?.reasoning_tokens || 0;
  const reasoningChars = (message?.reasoning_content || message?.reasoning || "").length;
  const disabled = job.model === "glm-4.7" || job.model.startsWith("qwen3");
  const valid = response.httpStatus === 200 && parsed !== null && finishReason === "stop"
    && (!disabled || (!reasoningTokens && !reasoningChars));
  const record = { id: job.id, model: job.model, condition: job.condition, orderID: job.orderID,
    originalItemOrder: job.originalItemOrder, attempt, startedAtUTC,
    completedAtUTC: new Date().toISOString(), platform: r.platform, request: body,
    ...response, valid, parsed, finishReason, reasoningTokens, reasoningChars };
  fs.appendFileSync(resultPath, safe(JSON.stringify(record)) + "\n");
  totalAttempts++;
  if (valid) successful.set(job.id, record);
  else {
    failures.push({ id: job.id, attempt, httpStatus: response.httpStatus });
    const errorText = JSON.stringify(response.data.error || "") + (response.error || "");
    if ([401, 402, 403].includes(response.httpStatus) || /insufficient.*(?:quota|balance|credit)|余额不足/i.test(errorText)) {
      blockedPlatforms.add(r.platform);
    } else if (attempt < maxAttempts) {
      queue.push({ ...job, notBefore: Date.now() + (response.httpStatus === 429 ? 20000 : 1000) });
    }
    console.log(JSON.stringify({ stage: "supplement", id: job.id, attempt,
      httpStatus: response.httpStatus, finishReason, error: safe(errorText).slice(0, 400) }));
  }
  if (successful.size % 25 === 0 || !valid) console.log(JSON.stringify(status()));
}
await new Promise(resolve => {
  let timer;
  function pump() {
    clearTimeout(timer);
    while (active < plan.concurrency) {
      const index = queue.findIndex(j => {
        const platform = routes[j.model].platform;
        return !blockedPlatforms.has(platform) && (j.notBefore || 0) <= Date.now()
          && (activePlatform[platform] || 0) < plan.platformLimits[platform]
          && (activeModel[j.model] || 0) < 4;
      });
      if (index < 0) break;
      const [job] = queue.splice(index, 1), platform = routes[job.model].platform;
      active++; activePlatform[platform] = (activePlatform[platform] || 0) + 1;
      activeModel[job.model] = (activeModel[job.model] || 0) + 1;
      execute(job).finally(() => {
        active--; activePlatform[platform]--; activeModel[job.model]--;
        status(); pump();
      });
    }
    if (active === 0 && !queue.some(j => !blockedPlatforms.has(routes[j.model].platform))) return resolve();
    timer = setTimeout(pump, 500);
  }
  console.log(JSON.stringify(status()));
  pump();
});
const summary = { ...status(), finishedAtUTC: new Date().toISOString(),
  complete: successful.size === allJobs.length, failures,
  missing: allJobs.filter(j => !successful.has(j.id)).map(j => j.id) };
fs.writeFileSync(path.join(dir, "summary.json"), JSON.stringify(summary, null, 2) + "\n");
console.log(JSON.stringify({ stage: "finished", ...summary }));
if (!summary.complete) process.exitCode = 1;
