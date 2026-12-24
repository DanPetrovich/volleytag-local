"use strict";

const assert = require("node:assert/strict");
const {test} = require("node:test");
const {merge, filters, readAnswers, revised, local} = require("../../web/replay-data.js");
const scouting = require("../../web/scouting.js");
const {playbackTimeline, playbackPosition, playbackClock, playbackGaps} = require("../../web/match-playback.js");

test("gap links include partial openings and stay outside labeled rallies", () => {
  const rows = [
    {id: "r1", start: 17, end: 25, gap: true},
    {id: "r2", start: 32, end: 40, gap: false},
    {id: "r3a", start: 48, end: 56, gap: true},
    {id: "r4", start: 230, end: 246, gap: true},
    {id: "r5", start: 246, end: 252, gap: true}
  ];
  assert.deepEqual([...playbackGaps(rows)], [
    ["gap-r1", {id: "r1", start: 0, end: 17}],
    ["gap-r3a", {id: "r3a", start: 40, end: 48}],
    ["gap-r4", {id: "r4", start: 140, end: 230}]
  ]);
});

test("continuous playback keeps adjacent actions separate and the reserve opt-in", () => {
  const rows = [{id: "r2a", set: 2, events: [{t: 7}, {t: 7.25, reserve: true}, {t: 9}]}];
  assert.deepEqual(playbackTimeline(rows, false).map(e => e.t), [7, 9]);
  const events = playbackTimeline(rows, true);
  for (const e of events) {
    assert.deepEqual(events.filter(x => x.start <= e.t && e.t < x.end), [e]);
    assert.equal(e.id, "r2a");
  }
  assert.equal(playbackClock(3961.25), "1:06:01");
  assert.equal(playbackClock(5.5), "00:05");
});

test("the player marker interpolates short movements but vanishes across losses or jumps", () => {
  const samples = [[1, .1, .1, .2], [1.25, .2, .1, .2], [1.5, .8, .1, .2], [3, .8, .1, .2]];
  assert.ok(Math.abs(playbackPosition(samples, 1.125)[0] - .15) < .001);
  for (const t of [0, 1.375, 2, 4]) assert.equal(playbackPosition(samples, t), null);
  assert.equal(playbackPosition([], 5), null);
});

test("the guide explains every available action and grade without inventing unknown ones", () => {
  let count = 0;
  for (const [action, results] of Object.entries(scouting.results)) {
    assert.ok(scouting.explain(action), action);
    for (const [result, label] of Object.entries(results)) {
      const meaning = scouting.explain(action, result);
      assert.ok(meaning && meaning !== label, action + "/" + result);
      count++;
    }
  }
  assert.equal(count, 43);
  assert.match(scouting.explain("defense", "positive"), /свои смогли дать пас под удар/);
  assert.match(scouting.explain("attack", "positive"), /Соперник.*не смог.*атаку/);
  assert.match(scouting.explain("attack", "blocked"), /сразу взял очко.*подстраховали/);
  assert.match(scouting.explain("reception", "limited"), /из-за линии трёх метров.*два направления/);
  assert.equal(scouting.explain("other"), "");
  assert.equal(scouting.explain("attack", "ace"), "");
  assert.equal(scouting.explain("constructor", "name"), "");
});

const queue = "vision/runs/demo/replay.json";
const saved = answers => ({kind: "volleytag.rally-replay-results", schema_version: 1, queue, answers});

function fixture() {
  const attack = {action: "attack", result: "in_play", status: "likely", note: "В игре"};
  const draft = {kind: "volleytag.action-draft", schema_version: 1, player: 51, set: 1,
    confirmed: false, video: "vision/runs/demo/game.mp4", items: [
      {id: "a", index: 1, start_s: 0, end_s: 10, selected: true, review: false, events: [
        {...attack, time_s: 1.25}, {...attack, time_s: 4}, {...attack, time_s: 8, result: "kill"}
      ]},
      {id: "b", index: 2, start_s: 12, end_s: 18, selected: true, review: true, events: [
        {...attack, time_s: 13}, {action: "other", result: null, status: "check", time_s: 14},
        {action: "block", result: "point", status: "check", time_s: 15}
      ]},
      {id: "c", index: 3, start_s: 20, end_s: 25, selected: false, review: false, events: []}
    ]};
  const mark = t => ({event_s: t, t, x: 0, y: 719, visible: true});
  const proof = {kind: "volleytag.rally-replay", schema_version: 1, draft: "vision/runs/demo/draft.json",
    fps: 50, width: 1280, height: 720, items: [
      {id: "a", index: 1, before: [0, 0], after: [0, 1], scorer: "player", note: "Атака",
        marks: [{...mark(1.25), t: 1.24}, mark(4), mark(8)]},
      {id: "b", index: 2, before: [0, 1], after: [1, 1], scorer: "opponent", note: "Аут",
        marks: [mark(13), {...mark(14), visible: false, x: null, y: null}, mark(15)]},
      {id: "c", index: 3, before: [2, 1], after: [2, 2], scorer: "error", note: "Подача в сетку",
        gap: "Пропуск в записи", marks: []}
    ]};
  return {draft, proof};
}

function rejects(change, message) {
  const {proof, draft} = fixture();
  change(proof, draft);
  assert.throws(() => merge(proof, draft), message);
}

test("the Python draft and replay use the same action and result codes", () => {
  const python = require("node:child_process").execFileSync("python3",
    ["-c", "import action_draft, json; print(json.dumps(action_draft.RESULTS))"],
    {cwd: require("node:path").resolve(__dirname, ".."), encoding: "utf8"});
  const codes = Object.fromEntries(Object.entries(scouting.results).map(([k,v]) => [k,Object.keys(v)]));
  assert.deepEqual(JSON.parse(python), {...codes, other: []});
});

test("free returns and coverage are distinct contacts outside the attack denominator", () => {
  const {proof, draft} = fixture();
  const [a,b,c] = draft.items[0].events;
  Object.assign(a,{action:"free_return"});
  Object.assign(b,{result:"covered"});
  const rows = merge(proof, draft);
  assert.equal(filters(rows).free_return.length, 1);
  const answers = readAnswers(saved({"b@13":"cover/in_play","b@14":"set/positive"}),queue,rows);
  const result = revised(rows,answers);
  const stats = scouting.stats(result.events);
  assert.deepEqual(result.conflicts, []);
  assert.deepEqual([stats.points,stats.attack.total,stats.attack.covered,stats.attack.losses], [1,2,1,0]);
  assert.deepEqual([stats.free_return.total,stats.cover.total,stats.set.attackable,stats.defense.total], [1,1,1,0]);
  assert.equal(c.result,"kill");
});

test("an opponent error awards no player point and an earlier return remains", () => {
  const {proof,draft} = fixture(), rows = merge(proof,draft);
  const answers = {"a@1.25":"free_return/in_play","a@4":"skip","a@point":"error"};
  const unresolved = revised(rows, answers);
  assert.deepEqual(unresolved.conflicts,[1]);
  assert.equal(scouting.stats(unresolved.events).points,0);
  const result = revised(rows,{...answers,"a@8":"skip"});
  assert.deepEqual(result.conflicts,[]);
  assert.equal(scouting.stats(result.events).free_return.total,1);
  assert.equal(scouting.stats(result.events).points,0);
  assert.equal(rows[0].point.scorer,"player");
  assert.equal(rows[0].events[2].result,"kill");
});

test("serve reception, playable choices and free balls have different denominators", () => {
  const receptions = Object.keys(scouting.results.reception).map(result => ({action:"reception",result}));
  const stats = scouting.stats([...receptions, {action:"freeball",result:"perfect"},
    {action:"reception",result:"positive",status:"check"}, {action:"save",result:"in_play"}]);
  const r = stats.reception;
  assert.deepEqual([r.total,r.perfect,r.positive,r.options,stats.freeball.total,stats.defense.total], [6,1,2,3,1,0]);
  assert.throws(() => scouting.stats([{action:"free_return",result:"kill"}]));
});

test("local accepts relative run paths without traversal or URL syntax", () => {
  assert.ok(local("vision/runs/Тест 1/игра.mp4"));
  for (const path of [null, 1, "https://example.test/a", "/" + queue, "vision/runs-old/foo",
    "vision/runs/", "vision/runs/./a", "vision/runs/a/../b", "vision/runs//b",
    "vision/runs/%2e%2e/b", queue + "?a", queue + "#a", queue + "\\a", queue + "\n"]) {
    assert.equal(local(path), false);
  }
});

test("merge retains original event times and hidden marks without modifying source items", () => {
  const {proof, draft} = fixture();
  const rows = merge(proof, draft);
  assert.deepEqual({proof, draft}, fixture());
  assert.deepEqual(rows[0].point, proof.items[0]);
  assert.equal(rows[0].events[0].time_s, 1.25);
  assert.equal(rows[0].events[0].mark.t, 1.24);
  assert.equal(rows[1].events[1].mark.x, null);
  assert.deepEqual(rows[2].events, []);
});

test("merge rejects stale joins, invalid video metadata and overlapping windows", () => {
  rejects(p => { p.schema_version = 2; }, /формат/);
  rejects(p => { p.draft = "draft.json"; }, /путь/);
  rejects(p => { p.fps = Infinity; }, /видео/);
  rejects(p => { p.width = 0; }, /видео/);
  rejects((p, d) => { d.set = 3; }, /контрольной/);
  rejects((p, d) => { d.video = "../game.mp4"; }, /локальный/);
  rejects(p => p.items.pop(), /запись/);
  rejects(p => p.items.reverse(), /порядок/);
  rejects(p => { p.items[0].id = "stale"; }, /ID/);
  rejects((p, d) => { p.items[1].id = d.items[1].id = "a"; }, /ID/);
  rejects((p, d) => { d.items[1].start_s = 9; }, /границы/);
});

test("each score awards one point to the named side and only explained gaps can advance it", () => {
  rejects(p => { p.items[0].after = [0, 2]; }, /победителю/);
  rejects(p => { p.items[0].scorer = "opponent"; }, /победителю/);
  rejects(p => { p.items[1].scorer = "team"; }, /победителю/);
  rejects(p => { p.items[1].after = [1.5, 1]; }, /счёт/);
  rejects(p => { delete p.items[2].gap; }, /объяснение/);
  rejects(p => { p.items[2].gap = " "; }, /объяснение/);
  rejects(p => { p.items[2].before = [2, 0]; p.items[2].after = [2, 1]; }, /уменьшился/);
  const {proof, draft} = fixture();
  proof.items[1].scorer = "unknown";
  assert.equal(merge(proof, draft)[1].point.scorer, "unknown");
});

test("marks must match each original event in order, within the window and frame", () => {
  rejects(p => p.items[0].marks.pop(), /Число/);
  rejects(p => p.items[0].marks.reverse(), /порядок/);
  rejects(p => { p.items[0].marks[0].event_s = 1.24; }, /время/);
  rejects(p => { p.items[0].marks[1].t = 1; }, /порядок/);
  rejects(p => { p.items[0].marks[2].t = 10; }, /время/);
  rejects((p, d) => { d.items[0].events[0].result = "ace"; }, /оценку/);
  for (const patch of [{x: 1280}, {x: 1.1}, {y: -1}, {y: 720}, {x: null}, {visible: false}, {visible: 1}]) {
    rejects(p => Object.assign(p.items[0].marks[0], patch), /координаты/);
  }
});

test("filter counts refer to rallies, even with repeated grades, and exclude disputed actions", () => {
  const {proof, draft} = fixture();
  const rows = merge(proof, draft), [a, b, c] = rows, groups = filters(rows);
  assert.deepEqual(groups.all, rows);
  assert.deepEqual(groups.selected, [a, b]);
  assert.deepEqual(groups.others, [c]);
  assert.deepEqual(groups.points, [a]);
  assert.deepEqual(groups.review, [b]);
  assert.deepEqual(groups.attack, [a, b]);
  assert.deepEqual(groups["attack/in_play"], [a, b]);
  assert.deepEqual(groups["attack/kill"], [a]);
  for (const key of ["serve", "defense", "reception", "block", "block/point"]) assert.deepEqual(groups[key], []);
});

test("answers use the source event time and may correct both the action and grade", () => {
  const {proof, draft} = fixture(), rows = merge(proof, draft);
  const answers = {"a@1.25": "serve/out_of_system", "a@4": "ok", "a@8": "attack/kill",
    "b@13": "skip", "b@14": "wrong_player", "b@15": "unsure", "c@empty": "missed", "c@point": "team"};
  assert.deepEqual(readAnswers(null, queue, rows), {});
  assert.deepEqual(readAnswers(saved(answers), queue, rows), answers);
});

test("refuse unrelated answer files, invalid grades and decisions for the wrong kind of key", () => {
  const {proof, draft} = fixture(), rows = merge(proof, draft);
  for (const payload of [saved([]), saved(null), {...saved({}), queue: queue + "x"},
    {...saved({}), schema_version: 2}, {...saved({}), kind: "other"}]) {
    assert.throws(() => readAnswers(payload, queue, rows), /Файл/);
  }
  for (const answers of [{"a@1.24": "ok"}, {"a@4": "attack/ace"}, {"a@4": "serve/error/"},
    {"b@empty": "ok"}, {"c@20": "ok"}, {"c@point": "skip"}, {"c@empty": "attack/kill"},
    {"a@point": "unknown"}, {"a@8": ["ok"]}, {"missing@point": "ok"}, {constructor: "ok"}]) {
    assert.throws(() => readAnswers(saved(answers), queue, rows), /ответ/);
  }
});
