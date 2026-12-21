"use strict";

const assert = require("node:assert/strict");
const { test } = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const read = ext => fs.readFileSync(path.join(__dirname, "../../web/exact-contact-review." + ext), "utf8");
const script = read("js"), html = read("html");
const q = "vision/runs/demo/review.json", output = "vision/runs/demo/review-answers.json";
const items = [
  { id: "a", video: "first.mp4", source: 0, action: "serve", fps: 49.99731825302973,
    window_start_s: 9, approx_time_s: 10, window_end_s: 11 },
  { id: "b", video: "second.mp4", source: 1, action: "defense", fps: 25,
    window_start_s: 18, approx_time_s: 20, window_end_s: 22 }
];
const results = answers => ({ kind: "volleytag.exact-contact-results", schema_version: 1, queue: q, answers });
const first = { item_id: "a", decision: "contact", exact_contact_time_s: 9.75, offset_from_approx_s: -.25 };
const ok = { ok: true, json: async () => ({ ok: true, path: output }) };

// Exercise the real controls and API requests against in-memory browser and HTTP stubs.
async function review({ search = "?queue=" + q, rows = items, stored = null, post, failRead } = {}) {
  const elements = {}, reads = [], writes = [];
  for (const [, id] of html.matchAll(/\bid="([^"]+)"/g)) {
    elements["#" + id] = {
      textContent: id, style: {}, classList: { toggle() {} }, setAttribute(key, value) { this[key] = value; },
      click(detail = 0) { if (!this.disabled) return this.onclick({ detail }); }
    };
  }
  const $ = selector => elements[selector], video = $("#video");
  Object.assign(video, {
    paused: true, duration: 100, currentTime: 0, readyState: 0, seeking: false,
    load() { this.readyState = 4; this.onloadedmetadata(); },
    pause() { this.paused = true; this.onpause(); },
    async play() { this.paused = false; this.onplay(); }
  });
  const controls = [...html.matchAll(/<button id="([^"]+)"/g)].map(([, id]) => $("#" + id));
  const document = {
    querySelector: $, querySelectorAll: () => [...controls, $("#timeline")],
    addEventListener(type, cb) { this[type] = cb; }
  };
  const ctx = vm.createContext({
    location: { search, origin: "http://localhost" }, URL, URLSearchParams, document, window: { addEventListener() {} },
    fetch: async (target, options) => {
      if (options.method === "POST") {
        assert.equal(target, "/api/save-dataset-audit");
        const { auditPath, ...data } = JSON.parse(options.body);
        writes.push({ auditPath, ...data });
        const response = post ? await post(writes.length) : { ok: true, json: async () => ({ ok: true, path: auditPath }) };
        if (response.ok) stored = data;
        return response;
      }
      reads.push(target);
      if (reads.length === 1) return { ok: true, json: () => ({ kind: "volleytag.exact-contact-queue", items: rows }) };
      if (failRead) return failRead();
      return stored ? { ok: true, json: () => structuredClone(stored) } : { ok: false, status: 404 };
    }
  });
  await vm.runInContext(script, ctx);
  const key = (code, flags = {}) => document.keydown({ code, key: "с", preventDefault() {}, ...flags });
  return { $, video, reads, writes, key, changeFile(data) { stored = data; } };
}

test("per-item frame rate, Russian keyboard, bounded playback, confirmed progression and completion", async () => {
  const { $, video, key, writes } = await review();
  assert.equal($("#complete").hidden, true);
  assert.match(read("css"), /\[hidden\]\s*\{\s*display:\s*none\s*!important/);
  assert.equal($("#action").textContent, "Подача");
  assert.match($("#meta").textContent, /Метка в журнале .*50 кадр\/с/);
  assert.equal(video.playbackRate, .5);
  $("#normal").click();
  key("ArrowRight");
  assert.equal(video.currentTime, 9 + 1 / items[0].fps);
  key("KeyC", { repeat: true }); key("KeyC", { ctrlKey: true });
  assert.equal(writes.length, 0);
  video.currentTime = 9.75;
  key("KeyC");
  await new Promise(setImmediate);
  assert.equal(writes[0].auditPath, output);
  const { answered_at, ...record } = writes[0].answers.a;
  assert.ok(!!answered_at);
  assert.deepEqual(record, first);
  assert.equal($("#action").textContent, "Защита");
  assert.equal(video.playbackRate, 1);
  assert.equal(video.paused, false);
  key("ArrowRight");
  assert.equal(video.currentTime, 18.04);
  video.currentTime = 22.05; video.ontimeupdate();
  assert.equal(video.currentTime, 22);
  assert.equal(video.paused, true);
  await $("#offscreen").click();
  assert.equal(writes[1].answers.b.exact_contact_time_s, null);
  assert.equal($("#complete").hidden, false);
  key("KeyC");
  assert.equal(writes.length, 2);
  key("Backspace");
  assert.equal($("#action").textContent, "Защита");
  key("Backspace");
  assert.equal(video.currentTime, 9.75);
  $("#resume").click();
  assert.equal($("#complete").hidden, false);
});

test("old queues retain the 30 fps default, explicit result paths and both legacy paths", async () => {
  const legacy = await review({ search: "", rows: [{ ...items[0], fps: undefined }] });
  legacy.key("ArrowRight");
  assert.equal(legacy.video.currentTime, 9 + 1 / 30);
  assert.equal(legacy.reads[0], "/vision/runs/touch-temporal-v1/exact-contact-queue.json");
  assert.equal(legacy.reads[1], "/vision/runs/touch-temporal-v1/exact-contact-results.json");
  const explicit = await review({ search: "?queue=" + q + "&result=private/test.json" });
  await explicit.$("#none").click();
  assert.equal(explicit.writes[0].auditPath, "private/test.json");
});

test("manual cues change only the preview, not replay, logged time or confirmed answers", async () => {
  const item = { ...items[0], window_start_s: 3, input_source: "manual", review_cue_s: 8 };
  const t = await review({ rows: [item, items[1]] });
  assert.equal(t.video.currentTime, 6.5);
  assert.equal(t.$("#cue").hidden, false);
  t.key("KeyR");
  assert.equal(t.video.currentTime, 3);
  assert.equal(t.video.paused, false);
  t.$("#cue").click();
  assert.equal(t.video.currentTime, 8);
  assert.equal(t.video.paused, true);
  assert.equal(t.writes.length, 0);
  t.$("#replay").click();
  assert.equal(t.video.currentTime, 3);
  t.video.currentTime = 8.375;
  await t.$("#contact").click();
  assert.equal(t.writes[0].answers.a.exact_contact_time_s, 8.375);
  assert.equal(t.writes[0].answers.a.offset_from_approx_s, -1.625);
  assert.equal(t.$("#cue").hidden, true);
  assert.equal(t.video.currentTime, 18);
  t.key("Backspace");
  assert.equal(t.video.currentTime, 8.375);
  const nearStart = await review({ rows: [{ ...item, review_cue_s: 3.2 }] });
  assert.equal(nearStart.video.currentTime, 3);
  assert.equal(nearStart.$("#cue").hidden, false);
});

test("visual checks are separate from approximate journal marks", async () => {
  const t = await review({ rows: [{ ...items[0], input_source: "visual_check" }, items[1]] });
  assert.match(t.$("#meta").textContent, /№51 · Проверка по видео/);
  assert.doesNotMatch(t.$("#meta").textContent, /журнал/);
  await t.$("#uncertain").click();
  assert.match(t.$("#meta").textContent, /Метка в журнале/);
});

test("untimed contact and uncertain presence count as two completed answers on reload", async () => {
  const t = await review();
  t.key("KeyT");
  await new Promise(setImmediate);
  assert.equal(t.$("#action").textContent, "Защита");
  await t.$("#uncertain").click();
  const saved = t.writes[1];
  assert.equal(saved.answers.a.decision, "contact_no_frame");
  assert.equal(saved.answers.b.decision, "uncertain");
  for (const row of Object.values(saved.answers)) {
    assert.equal(row.exact_contact_time_s, null);
    assert.equal(row.offset_from_approx_s, null);
  }
  const loaded = await review({ stored: saved });
  assert.equal(loaded.$("#progress").textContent, "Проверено 2 из 2");
  loaded.key("Backspace");
  loaded.key("Backspace");
  assert.equal(loaded.video.currentTime, 9);
  assert.equal(loaded.writes.length, 0);
});

test("short loop is bounded, frame stepping exits it and zoom resets between clips", async () => {
  const { $, video, key, writes } = await review();
  $("#normal").click();
  video.currentTime = 9.1;
  video.getBoundingClientRect = () => ({ left: 10, top: 20, width: 400, height: 200 });
  video.onclick({ clientX: 310, clientY: 70 });
  assert.equal(video.style.transformOrigin, "75% 25%");
  key("KeyL");
  assert.equal(video.currentTime, 9);
  assert.equal(video.playbackRate, .25);
  assert.equal(video.paused, false);
  video.currentTime = 9.52;
  video.ontimeupdate();
  assert.equal(video.currentTime, 9);
  key("ArrowRight");
  assert.equal(video.paused, true);
  assert.equal(video.playbackRate, 1);
  assert.equal($("#loop")["aria-pressed"], "false");
  assert.equal($("#zoom")["aria-pressed"], "true");
  video.currentTime = 10.9;
  key("KeyL");
  video.currentTime = 11;
  video.ontimeupdate();
  assert.equal(video.currentTime, 10.5);
  key("KeyL");
  assert.equal(video.paused, true);
  assert.equal(writes.length, 0);
  key("KeyL");
  await $("#untimed").click();
  assert.equal(video.playbackRate, 1);
  assert.equal($("#loop")["aria-pressed"], "false");
  assert.equal($("#zoom")["aria-pressed"], "false");
  assert.equal(video.currentTime, 18);
  assert.equal(writes.length, 1);
});

test("legacy, voice, malformed and out-of-window cues leave the full clip untouched", async () => {
  for (const [input_source, review_cue_s] of [
    [undefined, undefined], [undefined, 10.9], ["voice", 10.9], ["other", 10.9],
    ...[undefined, null, "10.9", NaN, Infinity, 8, 9, 11, 12].map(value => ["manual", value])
  ]) {
    const t = await review({ rows: [{ ...items[0], input_source, review_cue_s }] });
    assert.equal(t.$("#cue").hidden, true);
    t.$("#cue").click();
    assert.equal(t.video.currentTime, 9);
    assert.equal(t.writes.length, 0);
  }
});

test("resume, correct an earlier answer, resume again, reload a completed queue", async () => {
  const t = await review({ stored: results({ a: first }) });
  assert.equal(t.video.currentTime, 18);
  t.key("Backspace");
  assert.equal(t.video.currentTime, 9.75);
  t.video.currentTime = 9.8;
  await t.$("#contact").click();
  assert.equal(t.writes[0].answers.a.exact_contact_time_s, 9.8);
  assert.equal(t.video.currentTime, 18);
  await t.$("#uncertain").click();
  const reload = await review({ stored: t.writes[1] });
  assert.equal(reload.$("#complete").hidden, false);
  assert.equal(reload.writes.length, 0);
});

test("read failures, duplicate IDs and foreign files block writes", async () => {
  for (const setup of [
    { failRead: () => ({ ok: false, status: 500 }) },
    { failRead: () => ({ ok: true, json() { throw new Error("broken"); } }) },
    { rows: [items[0], items[0]] },
    { stored: { ...results({}), queue: "elsewhere.json" } },
    { stored: results({ b: first }) },
    { search: "?queue=" + q + "&result=" + q }
  ]) {
    const t = await review(setup);
    t.key("KeyN");
    assert.match(t.$("#saved").textContent, /Не удалось/);
    assert.equal(t.writes.length, 0);
  }
  const conflict = await review();
  conflict.changeFile(results({ a: first }));
  await conflict.$("#none").click();
  assert.equal(conflict.writes.length, 0);
  assert.match(conflict.$("#saved").textContent, /изменились/);
});

test("one request at a time, no navigation on failure, retry the same answer", async () => {
  let release;
  const waiting = new Promise(resolve => { release = resolve; });
  const t = await review({ post: n => n === 1 ? waiting : ok });
  t.video.seeking = true;
  await t.$("#none").click();
  assert.equal(t.writes.length, 0);
  t.video.seeking = false;
  const save = t.$("#none").click();
  t.key("KeyC"); t.key("Backspace");
  await new Promise(setImmediate);
  assert.equal(t.writes.length, 1);
  release({ ok: false, status: 500 });
  await save;
  assert.equal(t.video.currentTime, 9);
  assert.match(t.$("#progress").textContent, /Проверено 0 из 2/);
  assert.equal(t.$("#retry").hidden, false);
  await t.$("#retry").click();
  assert.deepEqual(t.writes[1], t.writes[0]);
  assert.equal(t.video.currentTime, 18);
  await t.$("#none").click(2);
  assert.equal(t.writes.length, 2);
});

test("ambiguous response requires confirmation and retries never duplicate a persisted answer", async () => {
  const t = await review({ post: () => ({ ok: true, json: () => ({ ok: false }) }) });
  await t.$("#contact").click();
  assert.equal(t.video.currentTime, 9);
  assert.match(t.$("#saved").textContent, /не подтверждена/);
  await t.$("#retry").click();
  assert.equal(t.writes.length, 1);
  assert.equal(t.video.currentTime, 18);
});
