"use strict";

const ReplayData = (() => {
  const scouting = typeof module !== "undefined" ? require("./scouting.js") : Scouting;
  const results = Object.fromEntries(Object.entries(scouting.results)
    .map(([action, labels]) => [action, Object.keys(labels)]));
  const grades = Object.entries(results).flatMap(([action, codes]) => codes.map(code => action + "/" + code));
  const scorers = ["player", "team", "error", "opponent"];
  const eventAnswers = new Set(["ok", "wrong_player", "unsure", "skip", ...grades]);
  const pointAnswers = new Set(["ok", "unsure", ...scorers]);
  const emptyAnswers = new Set(["ok", "missed", "unsure"]);
  const local = path => typeof path === "string" && path.startsWith("vision/runs/") &&
    !/[\\%?#\u0000-\u001f]/.test(path) && !path.split("/").some(part => !part || part === "." || part === "..");
  const text = value => typeof value === "string" && value.trim().length > 0;
  const positive = n => Number.isSafeInteger(n) && n > 0;
  const score = pair => Array.isArray(pair) && pair.length === 2 &&
    pair.every(n => Number.isSafeInteger(n) && n >= 0);
  const inside = (row, t) => Number.isFinite(t) && row.start_s <= t && t < row.end_s;
  const pixel = (n, limit) => Number.isInteger(n) && n >= 0 && n < limit;

  function checkPoint(point, previous) {
    const {index, scorer, note, before, after, gap} = point;
    if ((!scorers.includes(scorer) && scorer !== "unknown") || !text(note) || !score(before) || !score(after)) {
      throw new Error("Проверь счёт и описание очка в розыгрыше №" + index);
    }
    // Both score pairs are [opponent, us]. Only the interval between rallies may contain a gap.
    const them = after[0] - before[0], us = after[1] - before[1];
    if (them < 0 || us < 0 || them + us !== 1 || (scorer !== "unknown" && (them === 1) !== (scorer === "opponent"))) {
      throw new Error("Счёт не соответствует победителю розыгрыша №" + index);
    }
    const changed = previous && before.some((n, i) => n !== previous[i]);
    if (previous && before.some((n, i) => n < previous[i])) {
      throw new Error("Счёт уменьшился перед розыгрышем №" + index);
    }
    if (changed ? !text(gap) : gap !== undefined) {
      throw new Error("Проверь объяснение изменения счёта перед розыгрышем №" + index);
    }
  }

  function merge(proof, draft) {
    if (proof?.kind !== "volleytag.rally-replay" || proof.schema_version !== 1 ||
        !local(proof.draft) || !proof.draft.endsWith(".json") || !Number.isFinite(proof.fps) ||
        proof.fps <= 0 || !positive(proof.width) || !positive(proof.height)) {
      throw new Error("Проверь формат повторов, путь к черновику и параметры видео");
    }
    if (draft?.kind !== "volleytag.action-draft" || draft.schema_version !== 1 ||
        draft.player !== 51 || draft.confirmed !== false || !local(draft.video) ||
        String(draft.set) === "3" || draft.frozen_tests_used || proof.frozen_tests_used) {
      throw new Error("Нужен локальный черновик действий №51 вне контрольной выборки");
    }
    if (!Array.isArray(proof.items) || !Array.isArray(draft.items) || !draft.items.length ||
        proof.items.length !== draft.items.length) {
      throw new Error("Для каждого розыгрыша нужна одна запись об очке");
    }
    const ids = new Set();
    return draft.items.map((row, i) => {
      const point = proof.items[i], index = i + 1;
      if (row?.index !== index || point?.index !== index || !text(row.id) || ids.has(row.id) ||
          row.id !== point.id || typeof row.selected !== "boolean" || typeof row.review !== "boolean") {
        throw new Error("Проверь ID, порядок и признаки розыгрыша №" + index);
      }
      ids.add(row.id);
      if (!Number.isFinite(row.start_s) || !Number.isFinite(row.end_s) || row.start_s < 0 ||
          row.start_s >= row.end_s || (i && row.start_s < draft.items[i - 1].end_s)) {
        throw new Error("Проверь границы розыгрыша №" + index);
      }
      checkPoint(point, proof.items[i - 1]?.after);
      if (!Array.isArray(row.events) || !Array.isArray(point.marks) || row.events.length !== point.marks.length) {
        throw new Error("Число меток не совпадает с числом действий в розыгрыше №" + index);
      }
      const events = row.events.map((event, j) => {
        const mark = point.marks[j];
        if (!inside(row, event?.time_s) || mark?.event_s !== event.time_s || !inside(row, mark.t) ||
            (j && (event.time_s <= row.events[j - 1].time_s || mark.t <= point.marks[j - 1].t))) {
          throw new Error("Проверь время и порядок меток в розыгрыше №" + index);
        }
        const {action, result, status} = event;
        if (!["likely", "check"].includes(status) || typeof action !== "string" ||
            (action !== "other" && !Object.hasOwn(results, action)) ||
            (result === null ? status !== "check" : !results[action]?.includes(result))) {
          throw new Error("Проверь действие и оценку в розыгрыше №" + index);
        }
        if (typeof mark.visible !== "boolean" || (mark.visible ?
          !pixel(mark.x, proof.width) || !pixel(mark.y, proof.height) : mark.x !== null || mark.y !== null)) {
          throw new Error("Проверь видимость и координаты игрока в розыгрыше №" + index);
        }
        return {...event, mark};
      });
      return {...row, point, events};
    });
  }

  function filters(rows) {
    const groups = {all: rows, selected: [], others: [], review: [], points: []};
    for (const key of [...Object.keys(results), ...grades]) groups[key] = [];
    for (const row of rows) {
      groups[row.selected ? "selected" : "others"].push(row);
      if (row.review) groups.review.push(row);
      if (row.point.scorer === "player") groups.points.push(row);
      const keys = new Set();
      for (const event of row.events) {
        if (event.status !== "likely") continue;
        keys.add(event.action);
        keys.add(event.action + "/" + event.result);
      }
      for (const key of keys) groups[key].push(row);
    }
    return groups;
  }

  function readAnswers(payload, proofPath, rows) {
    if (payload === null) return {};
    if (payload?.kind !== "volleytag.rally-replay-results" || payload.schema_version !== 1 ||
        !local(proofPath) || payload.queue !== proofPath || !payload.answers ||
        typeof payload.answers !== "object" || Array.isArray(payload.answers)) {
      throw new Error("Файл ответов не соответствует подборке повторов");
    }
    const allowed = new Map();
    for (const row of rows) {
      allowed.set(row.id + "@point", pointAnswers);
      if (!row.events.length) allowed.set(row.id + "@empty", emptyAnswers);
      // Frame times can be refined, so saved answers use the original draft time.
      for (const event of row.events) allowed.set(row.id + "@" + event.time_s, eventAnswers);
    }
    for (const [key, value] of Object.entries(payload.answers)) {
      if (!allowed.get(key)?.has(value)) throw new Error("Неизвестный ответ или устаревшая метка " + key);
    }
    return {...payload.answers};
  }

  // Keep the blind draft intact. A point on the scoreboard cannot prove a contact.
  function revised(rows, answers) {
    const events = [], conflicts = [];
    for (const row of rows) {
      const decision = answers[row.id + "@point"];
      const scorer = !decision || decision === "ok" ? row.point.scorer : decision;
      const contacts = [];
      for (const event of row.events) {
        const answer = answers[row.id + "@" + event.time_s];
        if (grades.includes(answer)) {
          const [action, result] = answer.split("/");
          contacts.push({action, result});
        } else if (event.result && (answer === "ok" || (!answer && event.status === "likely"))) {
          contacts.push({action: event.action, result: event.result});
        }
      }
      const wins = contacts.filter(scouting.isPoint);
      const ourPoint = row.point.after[1] > row.point.before[1];
      if (wins.length && (!ourPoint || scorer !== "player" || wins.length !== 1)) {
        conflicts.push(row.index);
        events.push(...contacts.filter(e => !wins.includes(e)));
      } else {
        if (!wins.length && scorer === "player") conflicts.push(row.index);
        events.push(...contacts);
      }
    }
    return {events, conflicts};
  }

  return {merge, filters, readAnswers, revised, local};
})();

if (typeof module !== "undefined") module.exports = ReplayData;
