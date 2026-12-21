"use strict";

const assert = require("node:assert/strict");
const { test } = require("node:test");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const vm = require("node:vm");
const { webcrypto } = require("node:crypto");

const read = file => readFileSync(join(__dirname, "../../web", file), "utf8");
const scouting = read("scouting.js");
const app = read("app.js");
const html = read("index.html");
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(match => match[1]);
const row = { id: "old-1", action: "attack", result: "kill", set: 1, player: 51, timestamp: 14.5 };

test("the sheet bridge preserves new roles and keeps the existing match column order", () => {
  const rows = {};
  const ss = {getSheetByName: name => ({
    getLastRow: () => 1,
    getRange: () => ({setValues: values => { rows[name] = values; }})
  })};
  const code = readFileSync(join(__dirname, "../../google-apps-script/Code.gs"), "utf8");
  const sandbox = vm.createContext({SpreadsheetApp: {getActiveSpreadsheet: () => ss}});
  vm.runInContext(code, sandbox);
  const events = [row, {...row, action: "free_return", result: "in_play"},
    {...row, action: "set", result: "positive"}, {...row, action: "defense", result: "positive"},
    {...row, action: "cover", result: "in_play"}];
  sandbox.upsertMatch_({id: "test"}, events);
  const [match] = rows["Матчи"];
  assert.equal(match.length, 26);
  assert.deepEqual([match[6], match[7], match[8], match[22], match[24]], [1, 1, 1, 1, 1]);
  assert.deepEqual(Array.from(rows["События"], r => r[6]), events.map(e => e.action));
});

// Run the actual event handlers without browser storage, a microphone, or network access.
function session(match, storage = new Map(), overrides = {}) {
  const node = id => ({
    id, value: "", currentTime: 0, classList: { add() {}, remove() {}, toggle() {} },
    children: [], append(...nodes) { this.children.push(...nodes); },
    replaceChildren(...nodes) { this.children = nodes; },
    contains(el) { return this.children.includes(el); },
    setAttribute(k,v) { this[k] = v; },
    addEventListener(type, handler) { this[type] = handler; }
  });
  const els = Object.fromEntries(ids.map(id => [id, node(id)]));
  const buttons = [...html.matchAll(/data-action="(\w+)" data-result="(\w+)"/g)]
    .map(([, action, result]) => ({...node(action), dataset: {action, result}}));
  const tabs = [...html.matchAll(/data-tag-tab="(\w+)"/g)]
    .map(([, tagTab]) => ({...node(tagTab), dataset: {tagTab}}));
  els.playerNumber.value = "51";
  els.setNumber.value = "1";
  els.voiceOffset.value = "2";
  const document = {
    ...node("document"), activeElement: { tagName: "BODY" }, createElement: node,
    querySelector: s => els[s.slice(1)] || node(s),
    querySelectorAll: s => s === "[id]" ? Object.values(els) : s === "[data-action]" ? buttons : s === "[data-tag-tab]" ? tabs : []
  };
  const localStorage = {
    getItem: key => storage.get(key) ?? null,
    setItem: (key, value) => storage.set(key, value),
    removeItem: key => storage.delete(key)
  };
  const context = vm.createContext({
    window: node("window"), document, localStorage, location: { search: "?match=" + encodeURIComponent(match) },
    URLSearchParams, Blob, crypto: webcrypto, setTimeout() {}, clearTimeout() {}, ...overrides
  });
  const run = script => vm.runInContext(script, context);
  run(scouting);
  run(app);
  const load = data => els.importJson.change({ target: { files: [{ text: async () => JSON.stringify(data) }] } });
  return { context, document, els, run, load, storage, buttons, tabs };
}

test("the guide explains a tab or a focused grade without logging a contact", () => {
  const s = session("guide");
  const hint = () => s.els.tagGuide.children.find(el => el.className === "scout-hint")
    .children.map(el => el.textContent).join(" ");
  assert.match(hint(), /приём/i);
  s.tabs.find(tab => tab.dataset.tagTab === "attack").click();
  assert.match(hint(), /атак/i);
  s.buttons.find(b => b.dataset.result === "blocked").focus();
  assert.match(hint(), /блок/i);
  s.buttons.find(b => b.dataset.action === "attack" && b.dataset.result === "positive").mouseenter();
  assert.match(hint(), /контратак/i);
  assert.equal(s.run("events.length"), 0);
});

test("the manual panel can record every supported grade, reload and export unchanged", async () => {
  const s = session("full");
  assert.match(html, /src="scouting.js"[\s\S]*src="app.js"/);
  const labels = require("../../web/scouting.js").results;
  const tabs = [...html.matchAll(/data-tag-tab="(\w+)"/g)].map(m => m[1]);
  assert.deepEqual(tabs.sort(), Object.keys(labels).sort());
  const expected = Object.entries(labels).flatMap(([action, results]) =>
    Object.keys(results).map(result => action + "/" + result));
  const actual = s.buttons.map(({dataset}) => dataset.action + "/" + dataset.result);
  assert.deepEqual(actual.slice().sort(), expected.sort());
  for (const button of s.buttons) button.click();
  const reopened = session("full", s.storage);
  reopened.run("download = (_, content) => { globalThis.backup = JSON.parse(content); }");
  reopened.els.exportJson.click();
  const fresh = session("new");
  await fresh.load(reopened.context.backup);
  assert.deepEqual(JSON.parse(fresh.run("JSON.stringify(events.map(e => e.action + '/' + e.result))")), actual);
});

test("separates second touches and returns from attacks, digs and serve reception", () => {
  const s = session("roles");
  const mark = (action, result) => s.buttons.find(b =>
    b.dataset.action === action && b.dataset.result === result).click();
  mark("free_return", "in_play");
  mark("free_return", "error");
  mark("set", "positive");
  mark("save", "in_play");
  mark("cover", "perfect");
  mark("freeball", "perfect");
  assert.equal(s.els.attackRate.textContent, "—");
  assert.equal(s.els.defenseRate.textContent, "—");
  assert.equal(s.els.positiveReception.textContent, "—");
  assert.equal(s.els.totalPoints.textContent, 0);
  assert.equal(s.els.setRateDetail.textContent, "1 из 1");
  assert.equal(s.els.free_returnCount.textContent, 2);
  mark("attack", "kill");
  mark("attack", "blocked");
  mark("attack", "covered");
  assert.equal(s.els.attackRateDetail.textContent, "1 из 3");
  assert.equal(s.els.attackEfficiency.textContent, "0%");
  assert.equal(s.els.totalPoints.textContent, 1);
  for (const result of ["perfect", "positive", "limited", "negative", "overpass", "error"]) mark("reception", result);
  assert.equal(s.els.positiveReceptionDetail.textContent, "2 из 6");
  assert.equal(s.els.receptionOptionsDetail.textContent, "3 из 6");
  for (const result of ["perfect", "positive", "in_play", "overpass", "error"]) mark("defense", result);
  assert.equal(s.els.defenseRateDetail.textContent, "3 из 5");
  assert.equal(s.els.perfectDefenseDetail.textContent, "1 из 5");
});

test("legacy keys remain readable, new sessions isolate events and metadata", () => {
  const storage = new Map([
    ["volleytag-51-events-v2", JSON.stringify([row])],
    ["volleytag-51-events-v2:-", JSON.stringify([row])],
    ["volleytag-current-match-id-v1:old-1", "linked"]
  ]);
  assert.equal(session("", storage).run("events.length"), 1);
  assert.equal(session("old-1", storage).run("currentMatchId()"), "linked");
  const a = session("первый-матч", storage);
  assert.match(a.els.sheetsHint.textContent, /\?match=-/);
  a.els.opponent.value = "Team A";
  a.els.sheetsEndpoint.value = "stub";
  a.els.opponent.change();
  a.run("addEvent('serve','ace')");
  const b = session("второй-матч", storage);
  assert.equal(b.els.opponent.value, "");
  assert.equal(b.els.sheetsEndpoint.value, "stub");
  assert.equal(b.run("events.length"), 0);
  assert.equal(session("первый-матч", storage).els.opponent.value, "Team A");
  assert.equal(session("-", storage).run("events[0].action"), "attack");
});

test("invalid or cancelled import preserves stored and visible events and Sheets identity", async () => {
  const a = session("a", new Map(), { confirm: () => false });
  a.run("addEvent('serve','ace'); currentMatchId()");
  const before = new Map(a.storage);
  for (const events of [[], [row, row], [null], ...[
    { action: "typo" }, { result: "label" }, { result: "ace" }, { timestamp: -1 }, { set: 0 }, { note: {} }
  ].map(patch => [{ ...row, ...patch }])]) {
    await a.load({ events });
    assert.match(a.els.toast.textContent, /ошибки/);
  }
  await a.load({ events: [row] });
  a.context.confirm = () => true;
  a.context.localStorage.setItem = () => { throw new Error("quota"); };
  await a.load({ events: [row] });
  assert.deepEqual(a.storage, before);
  assert.equal(a.run("events[0].action"), "serve");
  assert.equal(session("a", a.storage).run("events[0].action"), "serve");
});

test("v1 export round-trip retains the local ID, old or unrelated backups detach", async () => {
  const a = session("a", new Map(), { confirm: () => true });
  const id = a.run("addEvent('serve','ace'); currentMatchId()");
  a.run("download = (_, content) => { globalThis.backup = JSON.parse(content); }");
  a.els.exportJson.click();
  assert.equal(a.context.backup.matchId, id);
  await a.load(a.context.backup);
  assert.equal(a.run("currentMatchId()"), id);
  await a.load({ version: 1, player: 51, events: [row] });
  assert.equal(a.run("events[0].id"), row.id);
  assert.equal(a.run("localStorage.getItem(MATCH_ID_KEY)"), null);
  await a.load({ events: [row], matchId: "foreign" });
  assert.equal(a.run("localStorage.getItem(MATCH_ID_KEY)"), null);
});

test("text undo leaves annotations intact, keyboard undo still works outside inputs", () => {
  const a = session("a");
  a.run("addEvent('serve','ace')");
  const undo = { code: "KeyZ", key: "я", metaKey: true, preventDefault() {} };
  a.document.activeElement.tagName = "INPUT";
  a.document.keydown(undo);
  assert.equal(a.run("events.length"), 1);
  a.document.activeElement.tagName = "BODY";
  a.document.keydown(undo);
  assert.equal(a.run("events.length"), 0);
});

test("an opaque response cannot confirm Google Sheets delivery", async () => {
  const a = session("a", new Map(), { fetch: async () => ({ type: "opaque", ok: false }) });
  a.els.opponent.value = "Team A";
  a.els.sheetsEndpoint.value = a.els.sheetsToken.value = "stub";
  await a.run("addEvent('serve','ace'); sendToSheets()");
  assert.match(a.els.toast.textContent, /не подтверждена/);
});

test("delayed voice results use recording context and never cross a clear operation", async () => {
  const responses = [];
  class MediaRecorder {
    static isTypeSupported() { return true; }
    start() { this.ondataavailable({ data: new Blob([new Uint8Array(600)]) }); }
  }
  const a = session("voice", new Map(), {
    MediaRecorder, navigator: { mediaDevices: { getUserMedia: async () => ({}) } },
    fetch: () => new Promise(resolve => responses.push(resolve)), confirm: () => true
  });
  a.context.window.MediaRecorder = MediaRecorder;
  for (const t of [30, 50]) {
    a.els.video.currentTime = t;
    await a.run("voiceHoldStarted = true; startVoiceRecording()");
    a.run("mediaRecorder.onstop()");
    a.els.setNumber.value = "2";
  }
  const response = { ok: true, json: async () => ({ ok: true, event: row }) };
  responses[0](response);
  await new Promise(setImmediate);
  assert.equal(a.run("events[0].timestamp"), 28);
  assert.equal(a.run("events[0].set"), 1);
  a.els.clearAll.click();
  responses[1](response);
  await new Promise(setImmediate);
  assert.equal(a.run("events.length"), 0);
});

test("explicit session displaces an old local preload before opening hints", () => {
  const a = session("another");
  a.els.opponent.value = "Old team";
  a.els.video.src = "/old.mp4";
  a.els.video.removeAttribute = key => { delete a.els.video[key]; };
  a.els.video.load = () => {};
  a.context.window.DOMContentLoaded();
  assert.equal(a.els.video.src, undefined);
  assert.equal(a.els.opponent.value, "");
});

test("voice key release follows focus and window blur cancels without sending", () => {
  const a = session("voice");
  let stops = 0, releases = 0;
  a.context.rec = {state: "recording", stop() { stops++; }, onstop() { assert.fail(); }};
  a.context.mic = {getTracks: () => [{stop() { releases++; }}]};
  a.document.activeElement.tagName = "INPUT";
  a.run("mediaRecorder = rec; voiceHoldStarted = true;");
  a.document.keyup({code: "Space", preventDefault() {}});
  assert.equal(stops, 1);
  a.run("microphoneStream = mic; voiceHoldStarted = true; video.muted = true; videoMuteChangedForVoice = true");
  a.context.window.blur();
  assert.equal(a.context.rec.onstop, null);
  assert.equal(stops, 2);
  assert.equal(releases, 1);
  assert.equal(a.els.video.muted, false);
  assert.equal(a.run("voiceHoldStarted"), false);
});
