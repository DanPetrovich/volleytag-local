"use strict";

// Each contact has one role. The rally winner is recorded separately.
const Scouting = (() => {
  const pass = {
    perfect: "идеальный", positive: "позитивный", limited: "выбор за 3 м",
    negative: "один вариант", overpass: "переходящий / только возврат", error: "ошибка"
  };
  const labels = {
    reception: {label: "Приём", ...pass},
    attack: {
      label: "Атака", kill: "очко", positive: "сорвана контратака", covered: "подстраховали",
      defended: "соперник может атаковать", in_play: "в игре", blocked: "проигран блок", error: "ошибка"
    },
    serve: {label: "Подача", ace: "эйс", out_of_system: "выбитый приём", in_play: "в игре", error: "ошибка"},
    block: {label: "Блок", point: "очко", touch: "касание", blockout: "блокаут"},
    defense: {
      label: "Защита", perfect: "довёл до связки", positive: "под атаку", in_play: "поднял",
      overpass: "сразу за сетку", error: "не поднял"
    },
    set: {
      label: "Передача", perfect: "против 0–1 на блоке", positive: "против 2–3 на блоке",
      negative: "неудобная", overpass: "перешла за сетку", error: "ошибка"
    },
    freeball: {label: "Свободный мяч", ...pass},
    free_return: {label: "Перекидка", in_play: "в игре", error: "ошибка"},
    cover: {label: "Страховка", perfect: "под атаку", in_play: "поднял", error: "не поднял"},
    save: {label: "Спасение", in_play: "оставил в игре", error: "ошибка"}
  };
  const names = {other: "Другое"};
  const results = {};
  for (const [action, {label, ...grades}] of Object.entries(labels)) {
    names[action] = label;
    results[action] = grades;
  }

  const isPoint = ({action, result}) =>
    (action === "attack" && result === "kill") ||
    (action === "serve" && result === "ace") ||
    (action === "block" && result === "point");

  // Return counts so callers can pool several sets before dividing. No denominator => no rate.
  function stats(events) {
    const counts = {points: 0};
    for (const [key, choices] of Object.entries(results)) {
      counts[key] = {total: 0};
      for (const grade of Object.keys(choices)) counts[key][grade] = 0;
    }
    for (const {action, result, status} of events) {
      if (status === "check") continue;
      if (!Object.hasOwn(results, action) || !Object.hasOwn(results[action], result)) {
        throw new Error("Неизвестное действие или оценка");
      }
      counts[action].total++;
      counts[action][result]++;
      if (isPoint({action, result})) counts.points++;
    }
    const {attack, reception, set} = counts;
    attack.kills = attack.kill;
    attack.losses = attack.blocked + attack.error;
    for (const pass of [reception, counts.freeball]) {
      pass.positiveOnly = pass.positive;
      pass.positive += pass.perfect;
      pass.options = pass.positive + pass.limited;
    }
    set.attackable = set.perfect + set.positive;
    return counts;
  }

  function metrics(events) {
    const {points, attack: a, reception: r, set: s, freeball, free_return, cover, save} = stats(events);
    const ratio = (value, n) => n ? value + "/" + n + " (" + Math.round(100 * value / n) + "%)" : "—";
    return [
      ["Очки", points], ["Реализация атаки", ratio(a.kills, a.total)],
      ["Эффективность атаки", ratio(a.kills - a.losses, a.total)],
      ["Приём # и +", ratio(r.positive, r.total)], ["Есть выбор #, + и !", ratio(r.options, r.total)],
      ["Удобные передачи", ratio(s.attackable, s.total)], ["Свободные мячи", freeball.total],
      ["Перекидки", free_return.total], ["Страховки", cover.total], ["Спасения", save.total]
    ];
  }
  return {labels, names, results, stats, metrics, isPoint};
})();

if (typeof module !== "undefined") module.exports = Scouting;
