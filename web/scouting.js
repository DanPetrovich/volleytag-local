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

  // Keep the short names used by saved reviews. Explain them from the player's
  // perspective, including whose team can make the next attack.
  const actions = {
    serve: "Ты вводишь мяч в игру подачей.",
    reception: "Ты первым играешь мяч после подачи соперника. Смотри, какие варианты были у связующего в момент паса.",
    freeball: "Ты первым играешь простую переброску соперника. Оцени доводку как на приёме, но считай её отдельно.",
    defense: "Ты играешь после удара или прицельной скидки соперника. Смотри, что смогли сделать свои после твоего касания.",
    cover: "Ты подбираешь отскок от чужого блока после своей атаки или удара партнёра.",
    set: "Ты направляешь мяч партнёру под удар. Передача снизу из глубины тоже считается.",
    save: "Ты выручаешь после касания партнёра. Задача — оставить мяч своим, когда дать адресный пас под удар не получается.",
    free_return: "Ты переправляешь мяч сопернику ради продолжения игры. Целевая скидка в пустое место считается атакой.",
    attack: "Ты пытаешься выиграть мяч ударом или скидкой. Оцени ближайшее продолжение, даже если очко разыграли гораздо позже.",
    block: "Ты коснулся мяча соперника на блоке. Прыжка рядом с мячом для отметки недостаточно."
  };
  const passGuide = {
    perfect: "Связующий может разыграть все подготовленные комбинации, включая быстрый пас в центр, если он предусмотрен.",
    positive: "Есть хотя бы два реальных варианта атаки. Связующий пасует у сетки, в передней зоне или с самой линии трёх метров.",
    limited: "Связующий пасует из-за линии трёх метров, но может дать хотя бы в два направления. Например, на оба края.",
    negative: "Остался только один реальный вариант атаки. Например, вынужденный высокий пас в зону 4.",
    overpass: "После твоего касания мяч сразу перелетел сетку или своим осталось только перебросить его.",
    error: "После твоего приёма соперник сразу получил очко. Своим не удалось продолжить игру."
  };
  const meanings = {
    reception: passGuide,
    freeball: passGuide,
    attack: {
      kill: "Твой удар или скидка сразу принесли очко. Сюда входит и отскок от чужого блока в аут.",
      positive: "Соперник поднял твой удар, но не смог организовать ответную атаку. Например, ему пришлось просто перебросить мяч.",
      covered: "Соперник заблокировал твой удар, но ты или партнёр подняли отскок и продолжили игру. Кто позже взял очко, неважно.",
      defended: "Соперник поднял твой удар и сохранил возможность дать пас под ответную атаку.",
      in_play: "После удара игра продолжилась. Если видно, смог ли соперник организовать атаку, выбери более точную оценку.",
      blocked: "Соперник заблокировал твой удар и сразу взял очко. Если свои подняли отскок и игра продолжилась, выбирай «подстраховали».",
      error: "Ты сам проиграл мяч в атаке. Например, ударил в сетку, в антенну или в аут без касания блока."
    },
    defense: {
      perfect: "Ты довёл чужой удар прямо к связующему. Он может спокойно дать передачу.",
      positive: "Ты поднял удар или скидку. Даже если за мячом пришлось бежать, свои смогли дать пас под удар. Выигрывать очко необязательно.",
      in_play: "Ты сохранил мяч в игре, но своим пришлось спасать или перебрасывать его. Подходит и когда продолжения не видно.",
      overpass: "От твоих рук мяч сразу перелетел сетку на сторону соперника.",
      error: "Ты коснулся мяча в защите, но спасти его не удалось. Соперник выиграл очко этим ударом."
    },
    serve: {
      ace: "Ты выиграл очко самой подачей. Соперник не смог продолжить игру даже после касания мяча.",
      out_of_system: "Ты сорвал обычный розыгрыш соперника. Например, после приёма ему остался только вынужденный высокий пас на край.",
      in_play: "Соперник принял подачу и может разыграть атаку. Подходит и когда качество приёма не видно.",
      error: "Подача принесла очко сопернику. Например, мяч попал в сетку или улетел в аут."
    },
    block: {
      point: "Ты коснулся чужого удара на блоке, и этот блок сразу принёс твоей команде очко.",
      touch: "Мяч задел твои руки на блоке, и игра продолжилась на любой из сторон.",
      blockout: "После чужого удара мяч задел твои руки на блоке и ушёл в аут. Очко получил соперник."
    },
    set: {
      perfect: "Ты дал удобный пас под удар. У соперника нет блока или успел только один блокирующий.",
      positive: "Ты дал удобный пас под удар, но соперник успел поставить двойной или тройной блок.",
      negative: "Твой пас дошёл до нападающего, но ему пришлось тянуться, отклоняться или прерывать разбег.",
      overpass: "Ты пасовал партнёру, но мяч перелетел через сетку к сопернику.",
      error: "Из-за ошибки передачи соперник сразу получил очко. Партнёру не удалось сыграть мяч."
    },
    cover: {
      perfect: "Ты поднял отскок от чужого блока так, что свои могут снова атаковать.",
      in_play: "Ты спас отскок от чужого блока. Игра продолжилась, возможности для новой атаки пока не видно.",
      error: "Ты коснулся отскока от чужого блока, но сохранить мяч не удалось."
    },
    save: {
      in_play: "После неудачного касания партнёра ты достал мяч и дал своим возможность сыграть ещё раз.",
      error: "Ты пытался выручить партнёра и коснулся мяча, но соперник всё равно сразу получил очко."
    },
    free_return: {
      in_play: "Ты просто вернул мяч на ту сторону. В число атак эта перекидка не входит. Если она сразу принесла очко, отметь выигранную атаку.",
      error: "Ты пытался просто вернуть мяч, но проиграл очко, например попал в сетку или в аут."
    }
  };

  function explain(action, result) {
    if (!Object.hasOwn(actions, action)) return "";
    if (result == null) return actions[action];
    return Object.hasOwn(meanings[action], result) ? meanings[action][result] : "";
  }

  // The guide is read-only. Browsing another grade must never submit a choice.
  function showGuide(host, entries = []) {
    const make = (tag, text, cls = "") => {
      const el = document.createElement(tag);
      el.className = cls;
      el.textContent = text;
      return el;
    };
    const line = (title, body, cls) => {
      const div = make("div", "", cls);
      div.append(make("strong", title + ". "), make("span", body));
      return div;
    };
    const seen = new Set(), hints = [], relevant = new Set();
    for (const entry of entries) {
      if (!entry) continue;
      const {action, result} = entry;
      const body = explain(action, result);
      const key = action + "/" + result;
      if (!body || seen.has(key)) continue;
      relevant.add(action);
      seen.add(key);
      const title = names[action] + (result == null ? "" : " · " + results[action][result]);
      hints.push(line(title, body, "scout-hint"));
    }
    const guide = make("details", "", "scout-guide");
    guide.open = !!host.querySelector?.(".scout-guide")?.open;
    guide.append(make("summary", "Как выбрать оценку"),
      make("p", "Оцени одно касание. Посмотри, от кого пришёл мяч и кто смог сыграть дальше. Можно открыть любую группу без изменения разметки."));
    for (const action of new Set([...relevant, ...Object.keys(actions)])) {
      const group = make("details", "", "scout-group");
      group.open = relevant.has(action);
      group.append(make("summary", names[action]), make("p", actions[action]));
      for (const [result, label] of Object.entries(results[action])) {
        group.append(line(label, explain(action, result), "scout-choice"));
      }
      guide.append(group);
    }
    host.replaceChildren(...hints, guide);
  }

  const isPoint = ({action, result, grade_status}) => grade_status !== "check" && (
    (action === "attack" && result === "kill") ||
    (action === "serve" && result === "ace") ||
    (action === "block" && result === "point"));

  // Return counts so callers can pool several sets before dividing. No denominator => no rate.
  function stats(events) {
    const counts = {points: 0};
    for (const [key, choices] of Object.entries(results)) {
      counts[key] = {total: 0, pending: 0};
      for (const grade of Object.keys(choices)) counts[key][grade] = 0;
    }
    for (const {action, result, status, grade_status} of events) {
      if (status === "check") continue;
      if (grade_status === "check" && Object.hasOwn(results, action) &&
          (result == null || Object.hasOwn(results[action], result))) {
        counts[action].total++;
        counts[action].pending++;
        continue;
      }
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
    const ratio = (value, n, pending=0) => n ? value + "/" + n + " (" +
      Math.round(100 * value / n) + "%)" + (pending ? " · уточнить " + pending : "") : "—";
    return [
      ["Очки", points], ["Реализация атаки", ratio(a.kills, a.total, a.pending)],
      ["Эффективность атаки", a.pending ? "Уточнить исходы" : ratio(a.kills - a.losses, a.total)],
      ["Приём # и +", ratio(r.positive, r.total-r.pending)], ["Есть выбор #, + и !", ratio(r.options, r.total-r.pending)],
      ["Удобные передачи", ratio(s.attackable, s.total-s.pending)], ["Свободные мячи", freeball.total],
      ["Перекидки", free_return.total], ["Страховки", cover.total], ["Спасения", save.total]
    ];
  }
  return {labels, names, results, stats, metrics, isPoint, explain, showGuide};
})();

if (typeof module !== "undefined") module.exports = Scouting;
