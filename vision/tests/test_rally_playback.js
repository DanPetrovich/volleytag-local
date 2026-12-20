"use strict";

const assert = require("node:assert/strict");
const { test } = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const script = fs.readFileSync(path.join(__dirname, "../../web/rally-assist.js"), "utf8");

async function setup({ src = "", windows, search = "?match=new&assist=/vision/runs/demo.json" } = {}) {
  const elements = {};
  const node = () => ({
    style: {}, children: [], append(item) { this.children.push(item); },
    addEventListener(name, fn) { this[name] = fn; },
    setAttribute(name, val) { this[name] = val; },
    removeAttribute(name) { delete this[name]; }
  });
  const querySelector = key => elements[key] ||= node();
  const panel = querySelector("#assist");
  panel.hidden = true;
  panel.querySelector = querySelector;
  const video = Object.assign(querySelector("#video"), {
    currentTime: 0, duration: 200, readyState: 1, playbackRate: 1.25, src
  });
  const data = {
    video: "vision/runs/my match.mp4", kind: "volleytag.rally-assist.v1",
    start_s: 20, end_s: 100,
    windows: windows ?? [{start_s: 30, end_s: 45}, {start_s: 60, end_s: 65}]
  };
  await vm.runInNewContext(script, {
    document: {querySelector, createElement: node}, URL, URLSearchParams,
    location: {search, href: "http://localhost/web/index.html", origin: "http://localhost"},
    fetch: async () => ({ok: true, json: async () => data})
  });
  return { video, panel, elements };
}

test("suggestions require opt-in and only change speed inside their clip", async () => {
  const {video, panel, elements} = await setup();
  assert.equal(panel.hidden, false);
  assert.equal(video.currentTime, 20);
  assert.equal(video.playbackRate, 1.25);
  elements["#assistSpeed"].onclick();
  assert.equal(video.playbackRate, 2.5);
  for (const [time, rate] of [[30, 1], [45, 2.5], [62, 1], [100, 1.25], [0, 1.25]]) {
    video.currentTime = time;
    video.timeupdate();
    assert.equal(video.playbackRate, rate);
    assert.equal(video.currentTime, time);
  }
  elements["#assistNext"].onclick();
  assert.equal(video.currentTime, 30);
  video.seeking();
  elements["#assistNext"].onclick();
  assert.equal(video.currentTime, 60);
  video.seeking();
  assert.equal(elements["#assistNext"].disabled, true);
  elements["#assistPrev"].onclick();
  assert.equal(video.currentTime, 30);
  elements["#assistSpeed"].onclick();
  assert.equal(video.playbackRate, 1.25);
  elements["#assistSpeed"].onclick();
  video.src = "blob:other";
  video.emptied();
  assert.equal(video.playbackRate, 1.25);
  assert.equal(panel.hidden, true);
});

test("no auto-speed for unrelated, empty, overlapping or absent hints", async () => {
  for (const options of [{src: "blob:other"}, {windows: []}, {search: ""},
                         {windows: [{start_s: 30, end_s: 60}, {start_s: 50, end_s: 55}]}]) {
    const {video, elements} = await setup(options);
    assert.equal(video.currentTime, 0);
    assert.equal(video.playbackRate, 1.25);
    assert.equal(elements["#assistSpeed"]?.onclick, undefined);
  }
});
