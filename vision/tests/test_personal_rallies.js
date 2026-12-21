"use strict";

const assert = require("node:assert/strict");
const { test } = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const read = ext => fs.readFileSync(path.join(__dirname, "../../web/personal-rallies." + ext), "utf8");
const html = read("html"), script = read("js");
const q = "vision/runs/demo/group.json", output = "vision/runs/demo/group-answers.json";
const search = "?queue=" + q;
const item = (id, t, selected) => ({ id, video: "vision/runs/demo/source.mp4",
  window_start_s: t, window_end_s: t + 6, selected });
const items = [item("c", 30, true), item("a", 10, true), item("b", 20, false)];
const snapshot = answers => ({ kind: "volleytag.personal-rallies-results", schema_version: 1, queue: q, answers });
const ack = { ok: true, json: async () => ({ ok: true, path: output }) };
const flush = () => new Promise(setImmediate);

function element() {
  return {
    children: [], dataset: {}, classList: { toggle() {} },
    setAttribute(k, v) { this[k] = v; }, removeAttribute(k) { delete this[k]; },
    append(...nodes) { this.children.push(...nodes); }, replaceChildren(...nodes) { this.children = nodes; },
    scrollIntoView() {}, click(detail = 0) { if (!this.disabled) return this.onclick({ detail }); }
  };
}

// Files and video remain in memory. A successful response represents a server-side write.
async function player({ query = search, data = {}, stored, post } = {}) {
  const elements = {}, reads = [], writes = [];
  for (const [, id] of html.matchAll(/\bid="([^"]+)"/g)) elements["#" + id] = element();
  const $ = name => elements[name], video = $("#video"), list = $("#list");
  Object.assign(video, {
    paused: true, readyState: 0, duration: 60, seeking: false,
    load() { this.readyState = 4; this.onloadedmetadata(); },
    pause() { this.paused = true; this.onpause(); },
    async play() { this.paused = false; this.onplay(); }
  });
  const controls = [...html.matchAll(/<button id="([^"]+)"/g)].map(([, id]) => $("#" + id));
  const document = { querySelector: $, createElement: element,
    querySelectorAll: () => [...controls, $("#timeline"), ...list.children],
    addEventListener(type, cb) { this[type] = cb; } };
  const queue = { schema_version: 1, kind: "volleytag.personal-rallies", player: 51,
    mode: "experiment", frozen_tests_used: false, items, ...data };
  const fetch = async (target, options) => {
    if (options.method === "POST") {
      assert.equal(target, "/api/save-dataset-audit");
      const { auditPath, ...body } = JSON.parse(options.body);
      writes.push({ auditPath, ...body });
      const response = post ? await post(writes.length) : ack;
      if (response.ok) stored = body;
      return response;
    }
    reads.push(target);
    if (target === "/" + q) return { ok: true, json: () => structuredClone(queue) };
    assert.equal(target, "/" + output);
    return stored ? { ok: true, json: () => structuredClone(stored) } : { ok: false, status: 404 };
  };
  await vm.runInNewContext(script, {
    document, navigator: { locks: { request: async (name, fn) => fn() } },
    window: { addEventListener() {} }, URLSearchParams, URL, fetch,
    location: { search: query, origin: "http://localhost" }
  });
  const key = (code, flags = {}) => document.keydown({ code, preventDefault() {}, ...flags });
  return { $, video, key, list, writes, reads, queue, setFile(data) { stored = data; }, saved() { return stored; } };
}

test("filters preserve chronology and bound playback without writing", async () => {
  const { $, video, list, key, writes } = await player();
  $("#selected").click();
  assert.equal(list.children.length, 2);
  assert.equal(video.currentTime, 10);
  key("ArrowRight");
  assert.equal(video.currentTime, 30);
  assert.equal(video.paused, false);
  video.currentTime = 36.3;
  video.ontimeupdate();
  assert.equal(video.currentTime, 36);
  assert.equal(video.paused, true);
  key("KeyR");
  assert.equal(video.currentTime, 30);
  $("#slow").click();
  assert.equal(video.playbackRate, .5);
  key("Space");
  assert.equal(video.paused, true);
  $("#all").click();
  assert.equal(list.children.length, 3);
  list.children[1].click();
  assert.equal(video.currentTime, 20);
  assert.equal($("#confirmed").disabled, true);
  assert.equal(writes.length, 0);
});

test("reel plays the current list from its start, pauses and stops without answers", async () => {
  const { $, video, key, writes } = await player();
  $("#selected").click();
  key("ArrowRight");
  $("#reel").click();
  assert.equal(video.currentTime, 10);
  assert.equal(video.paused, false);
  key("Space");
  assert.equal(video.paused, true);
  assert.equal($("#reel")["aria-pressed"], "true");
  key("Space");
  video.currentTime = 16.1;
  video.ontimeupdate();
  assert.equal(video.currentTime, 30);
  assert.equal(video.paused, false);
  video.currentTime = 36.1;
  video.ontimeupdate();
  assert.equal(video.paused, true);
  assert.equal(video.currentTime, 36);
  assert.equal($("#reel")["aria-pressed"], "false");
  $("#reel").click();
  $("#reel").click();
  assert.equal(video.paused, true);
  assert.equal($("#reel")["aria-pressed"], "false");
  assert.equal(writes.length, 0);
});

test("changing filter, submitting an answer or playback failure exits the reel", async () => {
  const { $, video, writes } = await player();
  $("#reel").click();
  $("#all").click();
  assert.equal($("#reel")["aria-pressed"], "false");
  $("#reel").click();
  video.currentTime = 16;
  video.ontimeupdate();
  assert.equal(video.currentTime, 20);
  await $("#unsure").click();
  assert.equal($("#reel")["aria-pressed"], "false");
  assert.equal(writes.length, 1);
  $("#reel").click();
  video.onerror();
  assert.equal($("#reel")["aria-pressed"], "false");
  assert.equal(writes.length, 1);
});

test("answers persist, resume, and re-filter after corrections", async () => {
  const t = await player();
  t.$("#selected").click();
  t.key("KeyT", { repeat: true });
  assert.equal(t.writes.length, 0);
  t.key("KeyT");
  t.key("KeyU");
  await flush();
  assert.equal(t.writes.length, 1);
  assert.equal(t.writes[0].auditPath, output);
  assert.equal(t.saved().answers.a.decision, "player51_touch");
  assert.equal(t.video.currentTime, 30);
  const p = await player({ stored: t.saved() });
  assert.equal(p.video.currentTime, 20);
  p.$("#selected").click();
  assert.equal(p.video.currentTime, 30);
  await p.$("#unsure").click();
  assert.equal(p.saved().answers.c.decision, "uncertain");
  assert.match(p.$("#progress").textContent, /2 из 3/);
  p.$("#all").click();
  assert.equal(p.video.currentTime, 20);
  await p.$("#bad").click();
  assert.equal(p.saved().answers.b.decision, "bad_window");
  assert.equal(p.$("#progress").textContent, "Проверено 3 из 3");
  p.$("#confirmed").click();
  assert.equal(p.list.children.length, 1);
  assert.equal(p.video.currentTime, 10);
  await p.$("#no").click();
  assert.equal(p.saved().answers.a.decision, "no_player51_touch");
  assert.equal(p.list.children.length, 3);
  assert.equal(p.$("#confirmed").disabled, true);
  const done = await player({ stored: p.saved() });
  assert.equal(done.$("#progress").textContent, "Проверено 3 из 3");
  assert.equal(done.writes.length, 0);
});

test("blind and audit queues do not expose ranking; experiment opens all with a warning", async () => {
  for (const config of [{ query: search + "&blind=1", data: { mode: "experiment" } },
                        { data: { mode: "audit", items: items.map(r => ({ ...r, selected: false })) } }]) {
    const { $, list } = await player(config);
    assert.equal($("#selected").hidden, true);
    assert.equal($("#reel").hidden, true);
    assert.equal($("#reel").disabled, true);
    assert.equal($("#numSelected").textContent, "");
    assert.equal($("#warning").hidden, true);
    assert.equal(list.children.length, 3);
  }
  const t = await player({ data: { mode: "experiment" } });
  assert.equal(t.list.children.length, 3);
  assert.equal(t.$("#warning").hidden, false);
  t.$("#selected").click();
  assert.equal(t.list.children.length, 2);
});

test("direct links open the requested list without bypassing a blind review", async () => {
  const data = { selection_source: "visual_review",
    items: items.map(r => ({ ...r, visual_estimate: r.selected ? "yes" : "uncertain" })) };
  for (const [view, count] of [["selected", 2], ["uncertain", 1], ["confirmed", 3],
                               ["selected&blind=1", 3], ["unknown", 3]]) {
    const { list, writes } = await player({ data, query: search + "&view=" + view });
    assert.equal(list.children.length, count);
    assert.equal(writes.length, 0);
  }
});

test("visual estimates filter independently of confirmed touches and the user's own doubts", async () => {
  for (const include of [false, true]) {
    const data = { selection_source: "visual_review", include_uncertain: include, items: [
      { ...item("b", 20, include), visual_estimate: "uncertain" },
      { ...item("a", 10, true), visual_estimate: "yes" },
      { ...item("c", 30, false), visual_estimate: "no" }
    ] };
    const { $, video, list, writes } = await player({ data });
    assert.equal(list.children.length, 3);
    assert.match($("#warning").textContent, /ИИ/);
    assert.equal($("#warning").textContent.includes("Спорные"), include);
    assert.equal($("#uncertain").hidden, false);
    assert.equal($("#numUncertain").textContent, 1);
    assert.equal($("#confirmed").disabled, true);
    $("#selected").click();
    assert.match($("#mode").textContent, /ИИ/);
    assert.equal(list.children.length, include ? 2 : 1);
    assert.equal(writes.length, 0);
    await $("#unsure").click();
    $("#uncertain").click();
    assert.equal(list.children.length, 1);
    assert.equal(video.currentTime, 20);
    assert.equal($("#unsure")["aria-pressed"], "false");
    await $("#yes").click();
    assert.equal($("#numUncertain").textContent, 1);
    $("#confirmed").click();
    assert.equal(list.children.length, 1);
    assert.equal(video.currentTime, 20);
    assert.equal($("#mode").textContent, "Подтверждено тобой");
    assert.equal(writes.length, 2);
  }
});

test("no visual filter or estimate count in blind, audit, ordinary or unambiguous queues", async () => {
  const rows = items.map(r => ({ ...r, visual_estimate: r.selected ? "yes" : "uncertain" }));
  const visual = { selection_source: "visual_review", items: rows };
  for (const config of [{ query: search + "&blind=1", data: visual }, { data: { ...visual, mode: "audit" } },
                        { data: { items: rows } }, { data: { ...visual, items: rows.filter(r => r.selected) } }]) {
    const { $, list } = await player(config);
    assert.equal($("#uncertain").hidden, true);
    assert.equal($("#uncertain").disabled, true);
    assert.equal($("#numUncertain").textContent, "");
    $("#uncertain").click();
    assert.equal(list.children.length, config.data.items.length);
    if (config.query || config.data.mode === "audit") {
      assert.equal($("#warning").hidden, true);
      assert.equal($("#selected").hidden, true);
      assert.equal($("#numSelected").textContent, "");
      assert.equal($("#mode").textContent, "Проверка без подсказок");
    }
  }
});

test("blind reels require a complete review and play only confirmed touches across videos", async () => {
  const answer = (id, decision) => ({ item_id: id, decision, answered_at: new Date().toISOString() });
  const hits = { a: answer("a", "player51_touch"), c: answer("c", "player51_touch") };
  const complete = snapshot({ ...hits, b: answer("b", "uncertain") });
  for (const mode of ["audit", "experiment"]) {
    const config = {
      query: mode === "audit" ? search : search + "&blind=1",
      data: { mode, items: [item("a", 30, false), item("b", 40, mode === "experiment"),
        { ...item("c", 2, false), video: "vision/runs/demo/second.mp4" }] }
    };
    const partial = await player({ ...config, stored: snapshot(hits) });
    partial.$("#confirmed").click();
    assert.equal(partial.$("#reel").hidden, true);
    assert.equal(partial.$("#reel").disabled, true);

    const { $, video, list, writes } = await player({ ...config, stored: complete });
    assert.equal($("#reel").hidden, true);
    $("#confirmed").click();
    assert.equal(list.children.length, 2);
    assert.equal($("#selected").hidden, true);
    assert.equal($("#numSelected").textContent, "");
    assert.equal($("#warning").hidden, true);
    assert.equal($("#reel").hidden, false);
    $("#reel").click();
    assert.equal(video.currentTime, 30);
    assert.equal(video.paused, false);
    video.load = function () { this.readyState = 0; };
    video.currentTime = 36;
    video.ontimeupdate();
    assert.match(video.src, /second\.mp4$/);
    assert.equal($("#reel").disabled, true);
    video.ontimeupdate(); // The previous video's final event arrives while the new one loads.
    video.readyState = 4;
    video.onloadedmetadata();
    assert.equal(video.currentTime, 2);
    assert.equal(video.paused, false);
    video.currentTime = 8;
    video.ontimeupdate();
    assert.equal(video.paused, true);
    assert.equal($("#reel")["aria-pressed"], "false");
    $("#all").click();
    assert.equal($("#reel").hidden, true);
    assert.equal($("#selected").hidden, true);
    assert.equal(writes.length, 0);
  }
});

test("stale files and mismatched queues fail closed", async () => {
  for (const query of ["", "?queue=https://invalid/test.json", "?queue=vision/runs/../x.json", search + "&result=other"]) {
    const p = await player({ query });
    assert.equal(p.reads.length, 0);
    assert.equal(p.$("#yes").disabled, true);
  }
  for (const config of [{ stored: { ...snapshot({}), queue: "other" } },
    { stored: snapshot({ wrong: {} }) }, { data: { frozen_tests_used: true } },
    { data: { items: [items[0], items[0]] } }, { data: { player: 18 } }, { data: { mode: "unknown" } },
    { data: { items: [{ ...items[0], video: "../x" }] } }]) {
    const p = await player(config);
    assert.equal(p.$("#yes").disabled, true);
  }
  const p = await player(), second = await player();
  await second.$("#bad").click();
  p.setFile(second.saved());
  await p.$("#yes").click();
  assert.match(p.$("#status").textContent, /изменился/);
  assert.equal(p.writes.length, 0);
  const t = await player();
  t.queue.items = [items[1]];
  await t.$("#yes").click();
  assert.equal(t.writes.length, 0);
});

test("retry recovers a failed request or lost acknowledgement without double submission", async () => {
  for (const ok of [true, false]) {
    const p = await player({ post: n => n === 1 ? { ok, status: 500, json: async () => ({ ok: false }) } : ack });
    await p.$("#yes").click();
    assert.equal(p.$("#retry").disabled, false);
    assert.equal(p.$("#next").disabled, true);
    assert.equal(p.video.currentTime, 10);
    await p.$("#retry").click();
    assert.equal(p.writes.length, ok ? 1 : 2);
    assert.equal(p.video.currentTime, 20);
    assert.equal(p.$("#progress").textContent, "Проверено 1 из 3");
  }
});
