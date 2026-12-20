"use strict";

const assert = require("node:assert/strict");
const { test } = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const script = fs.readFileSync(path.join(__dirname, "../../web/rally-interval-timeline-review.js"), "utf8");
const row = (id, start_s, end_s) => ({ id, start_s, end_s, start_confidence: "exact", end_confidence: "exact" });
const rows = [row("rally-001", 5, 10), row("rally-002", 50, 60)];
const split = { split: "calibration", frozen_tests_used: false };

// Drive the real timeline handlers. Queue, saved snapshots, and video are all in memory.
async function timeline({ result = {}, post = () => ({ ok: true }), confirm = () => true } = {}) {
  const queue = { ...split, video: "v.mp4", start_s: 0, end_s: 120 };
  const elements = {}, writes = [];
  const node = selector => elements[selector] ||= {
    classList: { toggle() {} }, pause() {}, addEventListener(type, cb) { this[type] = cb; }
  };
  const context = vm.createContext({
    window: node("window"), document: { ...node("document"), querySelector: node, querySelectorAll: () => [] },
    location: { search: "?queue=q&result=r", origin: "http://localhost" }, URL, URLSearchParams, structuredClone, confirm,
    fetch: async (target, options) => {
      if (options) {
        assert.equal(target, "/api/save-dataset-audit");
        writes.push(JSON.parse(options.body));
        return post();
      }
      if (target.startsWith("/q?")) return { ok: true, json: () => queue };
      return { ok: true, json: () => structuredClone({ ...split, queue: "q", rallies: rows, ...result }) };
    }
  });
  const run = text => vm.runInContext(text, context);
  await run(script);
  node("#video").loadedmetadata?.();
  const click = (id, time) => {
    if (time !== undefined) node("#video").currentTime = time;
    node("#" + id).onclick();
  };
  const action = (action, index, side) => context.handleRallyAction({ dataset: { action, index, side } });
  return { action, click, writes, node, saved: async () => { await run("saveQueue"); return writes.at(-1); } };
}

test("undo restores the exact reviewed row, its previous decision and both boundaries", async () => {
  const t = await timeline();
  t.click("undo");
  assert.equal(await t.saved(), undefined);
  t.action("correct", 0);
  const before = await t.saved();
  assert.equal(before.audit_answers["rally-001"].decision, "correct");
  t.action("edit", 0, "end"); t.click("endInferred", 12);
  assert.equal((await t.saved()).rallies[0].end_confidence, "inferred");
  t.click("undo");
  assert.deepEqual((await t.saved()).rallies, rows);
  assert.deepEqual((await t.saved()).audit_answers, before.audit_answers);
  t.click("undo");
  assert.deepEqual((await t.saved()).audit_answers, {});
  assert.deepEqual((await t.saved()).rallies, rows);
  t.click("start", 6); t.click("end", 11);
  assert.equal((await t.saved()).rallies[0].id, "rally-001");
  assert.equal((await t.saved()).audit_answers["rally-001"].decision, "adjusted");
  t.click("undo");
  assert.deepEqual((await t.saved()).rallies, rows);
});

test("insert between rallies, refuse overlaps and retain unique IDs after a rejection", async () => {
  const t = await timeline();
  t.click("start", 20); t.click("end", 52);
  assert.equal((await t.saved()).pending_start.time_s, 20);
  assert.deepEqual((await t.saved()).rallies, rows);
  t.click("end", 35);
  assert.deepEqual((await t.saved()).rallies, [rows[0], row("rally-003", 20, 35), rows[1]]);
  t.action("edit", 1, "start"); t.click("start", 9);
  assert.equal((await t.saved()).rallies[1].start_s, 20);
  t.click("undo");
  t.action("delete", 1);
  t.click("start", 46); t.click("end", 49);
  const inserted = await t.saved();
  assert.deepEqual(inserted.rallies, [rows[0], row("rally-004", 46, 49), rows[1]]);
  assert.equal(inserted.audit_answers["rally-003"].decision, "not_rally");
  assert.equal(inserted.audit_answers["rally-004"].decision, "added");
  assert.equal(new Set(inserted.audit_item_ids).size, 4);
  t.click("undo"); t.click("undo");
  assert.deepEqual((await t.saved()).rallies, [rows[0], row("rally-003", 20, 35), rows[1]]);
  t.click("undo");
  assert.deepEqual((await t.saved()).audit_item_ids, rows.map(r => r.id));
});

test("a pending replacement survives reload and cannot silently erase its neighbour", async () => {
  const t = await timeline({ result: { pending_start: { time_s: 47, confidence: "exact", replace_index: 1 } }, confirm: () => false });
  t.click("end", 53);
  assert.equal(await t.saved(), undefined);
  t.click("undo");
  assert.equal((await t.saved()).pending_start, null);
  assert.deepEqual((await t.saved()).rallies, rows);
});

test("in-flight snapshots are ordered, even after an error", async () => {
  let release;
  const first = new Promise(resolve => { release = resolve; });
  let sent = 0;
  const t = await timeline({ post: () => ++sent === 1 ? first : { ok: true } });
  t.click("start", 20); t.click("end", 35);
  await new Promise(setImmediate);
  assert.equal(t.writes.length, 1);
  assert.equal(t.writes[0].pending_start.time_s, 20);
  release({ ok: false, text: async () => "write failed" });
  const last = await t.saved();
  assert.equal(t.writes.length, 2);
  assert.equal(last.pending_start, null);
  assert.equal(last.rallies.length, 3);
  assert.equal(last.split, split.split);
  assert.equal(last.frozen_tests_used, false);
  assert.match(t.node("#saved").textContent, /сохранено/);
});

test("an unrelated result file cannot become a blank writable audit", async () => {
  const t = await timeline({ result: { queue: "other" } });
  assert.match(t.node("#saved").textContent, /Не удалось/);
  t.click("start", 20);
  assert.equal(await t.saved(), undefined);
});
