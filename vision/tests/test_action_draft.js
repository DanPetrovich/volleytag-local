"use strict";

const assert = require("node:assert/strict");
const { test } = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const html = fs.readFileSync(path.join(__dirname, "../../web/action-draft.html"), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function element() {
  return {
    children: [], classList: { toggle() {}, add() {}, remove() {} },
    setAttribute(k, v) { this[k] = v; },
    querySelector() { return null; },
    add(option) { this.children.push(option); }, append(...nodes) { this.children.push(...nodes); },
    prepend(...nodes) { this.children.unshift(...nodes); },
    replaceChildren(...nodes) { this.children = nodes; }
  };
}

function openReport(storage = new Map(), configure = () => {}) {
  const elements = {video: element(), nav: element()};
  for (const [, id] of html.matchAll(/\bid="([^"]+)"/g)) elements["#" + id] = element();
  const $ = name => elements[name], video = $("video");
  const event = {time_s: 4, action: "attack", result: "kill", status: "check", note: "test"};
  const items = [
    {id: "a", index: 1, start_s: 0, end_s: 6, selected: true, review: true, events: [event]},
    {id: "b", index: 2, start_s: 10, end_s: 16, selected: true, review: false,
      events: [{...event, time_s: 11, status: "likely"}]},
    {id: "c", index: 3, start_s: 20, end_s: 26, selected: false, review: false, events: []}
  ];
  configure(items);
  $("#draft").textContent = JSON.stringify({set: 1, video: "../video.mp4", items});
  Object.assign(video, {
    pause() { this.paused = true; }, play() { this.paused = false; return Promise.resolve(); }
  });
  const sandbox = vm.createContext({
    document: {querySelector: $, createElement: element},
    Option: function Option(text, value) { this.text = text; this.value = value; }, location: {pathname: "/example/index.html"},
    localStorage: {getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value)}
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../../web/scouting.js"), "utf8"), sandbox);
  vm.runInContext(script, sandbox);
  return { $, video, storage, decisions: () => JSON.parse(vm.runInContext("JSON.stringify(decisionRows())", sandbox)) };
}

test("the guide follows each contact, a saved correction and its undo", () => {
  const { $, decisions } = openReport(new Map(), items => {
    items[0].events.push({...items[0].events[0], time_s: 5, action: "defense", result: "positive"});
  });
  const hint = () => $("#actionGuide").children.find(el => el.className === "scout-hint")
    .children.map(el => el.textContent).join(" ");
  assert.match(hint(), /атак/i);
  const input = $("#list").children[0].children.at(-1);
  input.onfocus();
  assert.match(hint(), /защит/i);
  assert.deepEqual(decisions(), []);
  input.value = "reception/limited";
  input.onchange();
  assert.match(hint(), /приём/i);
  input.value = "";
  input.onchange();
  assert.match(hint(), /защит/i);
  assert.deepEqual(decisions(), []);
});

test("filters and playback stay separate from the user's grades", () => {
  const { $, video, decisions } = openReport();
  assert.equal($("#graded").textContent, 1);
  assert.equal($("#review").textContent, 1);
  assert.equal($("#list").children.length, 1);
  $("#list").children[0].children.find(el => el.className === "event").onclick();
  assert.equal(video.currentTime, 2.5);
  video.currentTime = 6.1;
  video.ontimeupdate();
  assert.equal(video.currentTime, 6);
  assert.ok(video.paused);
  $("nav").children.find(el => el.textContent === "Вне подборки").onclick();
  assert.equal(video.currentTime, 20);
  assert.deepEqual(decisions(), []);
  assert.equal($("#export").disabled, true);
});

test("the draft renders an emergency return and exports a new role without changing the prediction", () => {
  const { $, decisions } = openReport(new Map(), items => {
    Object.assign(items[0].events[0], {action:"free_return",result:"in_play",status:"likely"});
  });
  const input = $("#list").children[0].children.at(-1);
  assert.ok(input.children.some(el => el.value === "set/negative"));
  input.value = "set/negative";
  input.onchange();
  assert.deepEqual(decisions(), [[1, 51, 1, 4, "set", "negative", "manual_review"]]);
  assert.ok($("#summary").children.some(line => line.children[0].textContent === "Перекидка"));
  assert.ok($("#metrics").children.some(line => line.textContent.includes("1/1 (100%)")));
});

test("only explicit human decisions are exportable and they can be undone", () => {
  const screen = openReport();
  const input = screen.$("#list").children[0].children.at(-1);
  input.value = "attack/in_play";
  input.onchange();
  assert.deepEqual(screen.decisions(), [[1, 51, 1, 4, "attack", "in_play", "manual_review"]]);
  assert.equal(screen.$("#export").disabled, false);
  assert.equal(screen.$("#graded").textContent, 1);
  const reopened = openReport(screen.storage);
  assert.deepEqual(reopened.decisions(), screen.decisions());
  input.value = "skip";
  input.onchange();
  assert.equal(screen.decisions()[0][4], "skip");
  input.value = "";
  input.onchange();
  assert.deepEqual(openReport(screen.storage).decisions(), []);
  assert.ok([...screen.storage.keys()].every(k => k.startsWith("volleytag-draft:")));
});

test("an empty card allows one explicit no-touch decision or one timestamped action", () => {
  const missing = items => Object.assign(items[2], {selected: true, review: true});
  const { $, video, storage, decisions } = openReport(new Map(), missing);
  const card = $("#list").children[1], input = card.children.at(-1), hint = card.children.at(-2);
  assert.ok(input.children.some(option => option.value === "no_touch" && option.text === "Нет касания"));
  input.value = "no_touch";
  input.onchange();
  assert.deepEqual(decisions(), [[1, 51, 3, "", "no_touch", "", "manual_review"]]);
  assert.deepEqual(openReport(storage, missing).decisions(), decisions());
  video.currentTime = 21; // Right timestamp, but the wrong card is open.
  input.value = "serve/ace";
  input.onchange();
  assert.equal(input.value, "no_touch");
  assert.match(hint.textContent, /не сохранено.*№3/);
  card.children[0].onclick();
  video.pause();
  assert.equal(video.currentTime, 20);
  input.value = "serve/ace";
  input.onchange();
  assert.deepEqual(decisions(), [[1, 51, 3, 20, "serve", "ace", "manual_review"]]);
  video.currentTime = 22.5;
  input.value = "attack/kill";
  input.onchange();
  assert.deepEqual(decisions(), [[1, 51, 3, 22.5, "attack", "kill", "manual_review"]]);
  assert.match(hint.textContent, /0:22,5/);
  for (const t of [19.9, 26, NaN]) {
    video.currentTime = t;
    input.value = "serve/error";
    input.onchange();
    assert.equal(input.value, "attack/kill");
    assert.match(hint.textContent, /не сохранено.*№3/);
  }
  assert.equal($("#graded").textContent, 1);
  assert.deepEqual(openReport(storage, missing).decisions(), [[1, 51, 3, 22.5, "attack", "kill", "manual_review"]]);
  input.value = "";
  input.onchange();
  assert.deepEqual(openReport(storage, missing).decisions(), []);
  assert.equal($("#export").disabled, true);
});

test("a player decision cannot hide the review offset or enable an empty override", () => {
  const { $ } = openReport(new Map(), items => {
    items[0].player_decision = {count_as_touch: false};
    items[0].review_offset_s = 0;
    items[2].player_decision = {count_as_touch: true, successful_save: false};
  });
  const notes = $("#list").children[0].children.filter(el => el.className === "check");
  assert.equal(notes.length, 2);
  assert.match(notes[0].textContent, /Игрок исключил касание/);
  assert.match(notes[1].textContent, /Нужна проверка.*0:00,0/);
  $("nav").children.find(el => el.textContent === "Вне подборки").onclick();
  assert.ok(!$("#list").children[0].children.some(el => el.onchange));
});
