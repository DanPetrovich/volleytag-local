const test = require("node:test");
const assert = require("node:assert/strict");
const { segment, originalOffset, nextOpen, clock } = require("../../web/moment-review.js");

const rows = [
  { key: "a", n: 1, start: 1, pause: 3.04, f: 9.24 },
  { key: "b", n: 1, start: 5.4, pause: 7.44, f: 9.68 },
  { key: "c", n: 2, start: 9.8, pause: 11.84, f: 29 },
];

test("no intro or adjacent clips, including at the end of the reel", () => {
  assert.deepEqual(segment(rows, 0, false, 14.2), {start: 25, mark: 76, last: 134});
  assert.deepEqual(segment(rows, 2, false, 14.2), {start: 245, mark: 296, last: 354});
  assert.throws(() => segment(rows, 2, false, 10));
});

test("original frame matches the marker and stays within the recording", () => {
  assert.deepEqual(segment(rows, 0, true, 30), {start: 156, mark: 231, last: 305});
  assert.deepEqual(segment(rows, 2, true, 30), {start: 650, mark: 725, last: 749});
  assert.equal(clock(59.999), "01:00,00");
});

test("every frame maps correctly through slow motion and the freeze", () => {
  const expected = [];
  for (let j = -32; j <= 25; j++) {
    const repeats = (j >= -7 && j <= 13 ? 3 : 1) + (j === 0 ? 10 : 0);
    for (let r = 0; r < repeats; r++) expected.push(j);
  }
  assert.equal(expected.length, 110);
  assert.deepEqual(expected.map((_, i) => originalOffset(i - 51)), expected);
});

test("resume, wrap and finish use individual moments even within the same rally", () => {
  assert.equal(nextOpen(rows, {a: "no", c: "yes"}), 1);
  assert.equal(nextOpen(rows, {a: "no", c: "yes"}, 2), 1);
  assert.equal(nextOpen(rows, {a: "no", b: "unclear", c: "yes"}), -1);
});
