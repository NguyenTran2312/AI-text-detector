import test from "node:test";
import assert from "node:assert/strict";
import { ApiError, characterCount, decisionCopy, fetchJson, getReady, predictText, validatePrediction, validateReady, validateText } from "../web/assets/client.mjs";
import { presentResult } from "../web/assets/presentation.mjs";

const ready = { status: "ready", busy: false, artifact_id: "a".repeat(64), model_hash: "b".repeat(64), threshold: .8, threshold_mode: "threshold", max_len: 256, max_text_chars: 20_000 };
const prediction = { score: .8, prediction: 1, label: "machine", request_id: "request-id", threshold: .8, threshold_mode: "threshold", input_tokens: 600, processed_tokens: 256, truncated: true, artifact_id: ready.artifact_id, model_hash: ready.model_hash, warnings: ["research_demo"] };
const response = (value, status = 200) => ({ ok: status >= 200 && status < 300, status, json: async () => value });

test("friendly presentation describes a signal, not a verdict about the author", () => {
  const result = presentResult({ ...prediction, truncated: false });
  assert.equal(result.headline, "AI");
  assert.match(result.detail, /báo nhầm/);
  assert.equal(result.scope, "Toàn bộ đầu vào");
});
test("high-looking scores below the frozen cutoff still display Human", () => {
  for (const score of [.8213648200035095, .96952169]) {
    const value = { ...prediction, score, threshold: .969521701335907, prediction: 0, label: "human" };
    const result = presentResult(value);
    assert.equal(result.headline, "Human");
    assert.match(result.detail, /không chứng minh/);
    assert.equal(Object.hasOwn(result, "score"), false);
  }
});
test("reject-all does not claim that high-score text was written by a human", () => {
  const result = presentResult({ ...prediction, score: .999, prediction: 0, label: "human", threshold_mode: "reject_all", threshold: null });
  assert.equal(result.headline, "Human");
  assert.match(result.detail, /mọi đầu vào/);
  assert.match(result.detail, /không xác nhận/);
});
test("truncation is presented as partial coverage with real token counts", () => {
  const result = presentResult(prediction);
  assert.equal(result.scope, "Chỉ phần đầu");
  assert.equal(result.processed, "256 tokens");
  assert.match(result.truncation, /256 \/ 600/);
  assert.match(result.truncation, /chưa được phân tích/);
});
test("primary presentation exposes labels without a score, gauge or technical identifiers", () => {
  assert.equal(presentResult({ ...prediction, score: 0, prediction: 0 }).headline, "Human");
  assert.equal(presentResult({ ...prediction, score: 1 }).headline, "AI");
  const shown=presentResult(prediction);
  for (const key of ("score arc mix model_hash artifact_id request_id".split(" "))) assert.equal(Object.hasOwn(shown,key),false);
});

test("counts Unicode code points like Python and preserves submitted text", () => {
  assert.equal(characterCount("a😀é"), 3);
  const original = " \nAn English passage.  ";
  assert.equal(validateText(original), original);
  assert.equal(validateText("😀".repeat(20_000)).length, 40_000);
  for (const bad of [null, 3, "", "\n \t", "a".repeat(20_001)]) assert.throws(() => validateText(bad), { code: "invalid_input" });
});
test("predict posts only original text to same origin with no persistence/retry", async () => {
  const calls = [];
  const result = await predictText(" \nPRIVATE ", ready, { fetchImpl: async (...args) => { calls.push(args); return response(prediction); } });
  assert.equal(result.score, .8);
  assert.equal(calls.length, 1);
  const [path, options] = calls[0];
  assert.equal(path, "/v1/predict");
  assert.deepEqual(JSON.parse(options.body), { text: " \nPRIVATE " });
  assert.equal(options.mode, "same-origin");
  assert.equal(options.credentials, "omit");
  assert.equal(options.cache, "no-store");
});
test("rejects invalid input before any API call", async () => {
  let calls = 0;
  await assert.rejects(predictText(" ", ready, { fetchImpl: () => { calls++; } }), { code: "invalid_input" });
  assert.equal(calls, 0);
});
test("checks readiness rule, identities and actual input limits", async () => {
  assert.equal((await getReady({ fetchImpl: async () => response(ready) })).max_len, 256);
  for (const changed of [{ busy: "yes" }, { max_len: 0 }, { threshold: null }, { artifact_id: "wrong" }, { max_text_chars: 30_000 }]) assert.throws(() => validateReady({ ...ready, ...changed }), { code: "invalid_response" });
});
test("applies inclusive cutoff and explicit reject-all meaning", () => {
  assert.equal(validatePrediction(prediction, ready).prediction, 1);
  const rule = { ...ready, threshold: null, threshold_mode: "reject_all" };
  const result = { ...prediction, threshold: null, threshold_mode: "reject_all", prediction: 0, label: "human" };
  assert.equal(validatePrediction(result, rule).prediction, 0);
  assert.match(decisionCopy(result), /mọi score/);
  assert.match(decisionCopy({ ...prediction, prediction: 0 }), /không chứng minh/);
});
test("rejects drift in threshold/model/artifact instead of presenting a result", () => {
  for (const changed of [{ threshold: .9 }, { artifact_id: "c".repeat(64) }, { model_hash: "d".repeat(64) }]) assert.throws(() => validatePrediction({ ...prediction, ...changed }, ready), { code: "package_changed" });
});
test("rejects invalid scores, labels and misleading truncation metadata", () => {
  for (const changed of [{ score: NaN }, { score: Infinity }, { score: -1 }, { score: "0.8" }, { score: 1.1 }, { label: "human" }, { prediction: 0, label: "human" }, { processed_tokens: 600 }, { truncated: false }, { input_tokens: 0 }, { warnings: null }]) assert.throws(() => validatePrediction({ ...prediction, ...changed }, ready), { code: "invalid_response" });
});
test("handles busy and body-limit errors without echoing provider detail", async () => {
  let calls = 0;
  await assert.rejects(fetchJson("/v1/predict", {}, { fetchImpl: async () => { calls++; return response({ error: { code: "inference_busy", detail: "PRIVATE" } }, 503); } }), (error) => error.code === "inference_busy" && !error.message.includes("PRIVATE"));
  assert.equal(calls, 1);
  await assert.rejects(fetchJson("/v1/predict", {}, { fetchImpl: async () => response({}, 413) }), { code: "too_large" });
  await assert.rejects(fetchJson("/v1/predict", {}, { fetchImpl: async () => response({}, 403) }), { code: "origin" });
});
test("handles non-JSON server overload and malformed success", async () => {
  for (const [status, code] of [[503, "service"], [200, "invalid_response"]]) await assert.rejects(fetchJson("/readyz", {}, { fetchImpl: async () => ({ ok: status === 200, status, json: async () => { throw new Error("PRIVATE"); } }) }), { code });
});
test("network errors and request timeouts are bounded and never auto-retried", async () => {
  await assert.rejects(fetchJson("/readyz", {}, { fetchImpl: async () => { throw new Error("PRIVATE"); } }), { code: "network" });
  let calls = 0;
  await assert.rejects(fetchJson("/v1/predict", {}, { timeoutMs: 10, fetchImpl: async (_, { signal }) => {
    calls++;
    return new Promise((resolve, reject) => signal.addEventListener("abort", () => reject(new Error("abort")), { once: true }));
  } }), (error) => error instanceof ApiError && error.code === "timeout" && error.message.includes("GPU"));
  assert.equal(calls, 1);
});
