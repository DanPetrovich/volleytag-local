"use strict";

function playbackTimeline(rows, reserve) {
  const events = rows.flatMap(r => r.events.filter(e => reserve || !e.reserve).map(e => ({
    ...e, id: r.id, set: r.set
  }))).sort((a, b) => a.t - b.t);
  return events.map((e, i) => ({
    ...e, index: i,
    start: Math.max(0, e.t - .52, i ? (events[i - 1].t + e.t) / 2 : 0),
    end: Math.min(e.t + 3.06, i + 1 < events.length ? (e.t + events[i + 1].t) / 2 : Infinity)
  }));
}

function playbackPosition(samples, t) {
  let lo = 0, hi = samples.length;
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (samples[m][0] < t) lo = m + 1;
    else hi = m;
  }
  const a = samples[lo - 1], b = samples[lo];
  if (a && b && b[0] - a[0] <= .36) {
    const k = (t - a[0]) / (b[0] - a[0]);
    if (Math.hypot(a[1] - b[1], a[2] - b[2]) < Math.min(a[3], b[3]) * .7) {
      return [a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
    }
  }
  const one = a && (!b || t - a[0] < b[0] - t) ? a : b;
  return one && Math.abs(one[0] - t) < .11 ? one.slice(1, 3) : null;
}

function playbackClock(t) {
  const m = Math.floor(t / 60);
  const two = n => String(n).padStart(2, "0");
  return (m >= 60 ? Math.floor(m / 60) + ":" : "") + two(m % 60) + ":" + two(Math.floor(t % 60));
}

// A changed score can precede the first visible serve. Offer video, never a synthetic event.
function playbackGaps(rows) {
  const gaps = new Map();
  rows.forEach((row, i) => {
    if (!row.gap) return;
    const start = Math.max(i ? rows[i-1].end : 0, row.start - 90);
    if (start < row.start) gaps.set("gap-" + row.id, {id: row.id, start, end: row.start});
  });
  return gaps;
}

function startPlayback() {
  const $ = id => document.getElementById(id);
  const games = JSON.parse($("data").textContent);
  const video = $("video"), list = $("list"), clock = playbackClock;
  const names = {...Scouting.names, reception: "Приём подачи", freeball: "Приём перекидки"};
  const simple = {
    attack: {positive: "соперник не смог атаковать", blocked: "очко соперника на блоке",
             covered: "свои подняли после блока", kill: "очко №51"},
    serve: {out_of_system: "сорвал приём соперника"},
    defense: {positive: "можно атаковать", perfect: "довёл до связующего"},
    block: {blockout: "от рук в аут", point: "очко №51", touch: "игра продолжается"}
  };
  function grade(e) {
    if (!e.result) return "оценки нет";
    if (e.result === "limited") return "пас из-за трёх метров";
    return simple[e.action]?.[e.result] || Scouting.results[e.action][e.result];
  }
  const title = e => names[e.action] + " · " + grade(e);
  const confidence = e => e.reserve ? "Резерв ИИ" : e.review ? "ИИ сомневается" : "Прогноз ИИ";
  const point = e => !e.pending && !e.uncertain && Scouting.isPoint(e);
  const add = (select, value, text) => $(select).add(new Option(text, value));
  const tag = (name, text, cls = "") => {
    const node = document.createElement(name);
    node.textContent = text;
    node.className = cls;
    return node;
  };
  let game, all = [], shown = [], last = null, selected = null, ready = false;
  let previous, next, gaps, drawing = false;
  const buttons = new Map();

  function seek(t, play = false) {
    if (!ready) return;
    video.currentTime = Math.max(0, Math.min(video.duration, t));
    if (play) video.play().catch(syncPlay);
    render();
  }

  function go(event) {
    if (!event || !ready) return;
    selected = event;
    if ($("screen").getBoundingClientRect().top < 0) $("screen").scrollIntoView();
    seek(event.t - 2, true);
  }

  function syncPlay() {
    $("play").querySelector("use").setAttribute("href", video.paused ? "#go" : "#pause");
    $("play").setAttribute("aria-label", video.paused ? "Смотреть" : "Пауза");
    if (!video.paused) $("center").hidden = true;
    if (!video.paused && !drawing) {
      drawing = true;
      requestAnimationFrame(frame);
    }
  }

  function frame() {
    render();
    drawing = !video.paused;
    if (drawing) requestAnimationFrame(frame);
  }

  function focusOn(event) {
    if (event === last) return;
    buttons.get(last)?.classList.remove("active");
    last = event;
    const active = buttons.get(event);
    if (active) {
      active.classList.add("active");
      const b = active.getBoundingClientRect(), l = list.getBoundingClientRect();
      if (b.top < l.top || b.bottom > l.bottom) list.scrollTop += b.top - l.top - l.height / 3;
    }
  }

  function render() {
    if (!ready) return;
    const t = video.currentTime;
    $("clock").textContent = clock(t) + " / " + clock(video.duration);
    $("seek").value = t;
    $("progress").style.width = (100 * t / video.duration) + "%";
    const live = all.find(e => e.start <= t && t < e.end);
    if (selected && (t < selected.t - 2.2 || t >= selected.end)) selected = null;
    const cue = selected || (shown.includes(live) ? live : null);
    const index = shown.indexOf(cue);
    next = index >= 0 ? shown[index + 1] : shown.find(e => e.t > t);
    previous = index >= 0 ? shown[index - 1] : [...shown].reverse().find(e => e.t <= t);
    $("prev").disabled = !previous;
    $("next").disabled = !next;
    const row = game.rows.find(r => t >= r.start && t <= r.end);
    const gap = !row && Array.from(gaps.values()).find(g => t >= g.start && t < g.end);
    $("flag").hidden = !row && !gap && !live;
    const r = live || row;
    if (r) $("flag").textContent = "Партия " + r.set + "   ·   Розыгрыш " + r.id.slice(1);
    else if (gap) $("flag").textContent = "Пробел в счёте до №" + gap.id.slice(1);
    $("caption").hidden = !live;
    if (live) {
      $("caption").classList.toggle("warn", live.review || live.reserve);
      $("confidence").textContent = "№51   ·   " + confidence(live) + "   ·   " + clock(live.t);
      $("label").textContent = title(live);
    }
    const pos = $("locate").getAttribute("aria-pressed") === "true" && playbackPosition(game.tracks, t);
    $("cursor").hidden = !pos;
    if (pos) {
      $("cursor").style.left = (pos[0] * 100) + "%";
      $("cursor").style.top = Math.max(10, pos[1] * 100 - 1) + "%";
    }
    focusOn(cue || next);
    const info = live || selected;
    $("headline").textContent = info ? confidence(info) + " · " + clock(info.t) + " · №" + info.id.slice(1)
      : gap ? "Есть разрыв между показаниями табло" : "Матч целиком";
    $("summary").textContent = info ? title(info) : next
      ? "Дальше · " + clock(next.t) + " · " + names[next.action] : "Больше отметок в списке нет";
    $("detail").textContent = info ? info.note : gap
      ? "Проверь, была ли игра до следующей подачи. Само изменение счёта не доказывает, что был розыгрыш."
      : "Выбери действие в списке или смотри матч по порядку.";
    $("explain").textContent = info && info.result ? Scouting.explain(info.action, info.result) : "";
  }

  function filter() {
    const type = $("type").value, part = $("part").value;
    selected = last = null;
    all = playbackTimeline(game.rows, $("reserve").checked);
    shown = all.filter(e => (!part || String(e.set) === part) && (!type || type === e.action ||
      (type === "points" && point(e)) || (type === "review" && e.review)));
    list.replaceChildren();
    list.scrollTop = 0;
    buttons.clear();
    $("ticks").replaceChildren();
    $("total").textContent = shown.length + " из " + all.length;
    for (const e of shown) {
      const button = tag("button", "", "entry" + (e.review || e.reserve ? " warn" : ""));
      const text = tag("span", names[e.action]);
      text.append(tag("small", (e.reserve ? "Резерв · " : "") + grade(e), "grade"));
      button.append(tag("time", clock(e.t)), text, tag("span", "№" + e.id.slice(1), "id"));
      button.addEventListener("click", () => go(e));
      list.append(button);
      buttons.set(e, button);
      if (ready) {
        const tick = tag("b", "", e.review ? "warn" : "");
        tick.style.left = 100 * e.t / video.duration + "%";
        $("ticks").append(tick);
      }
    }
    if (!shown.length) list.append(tag("p", "Подходящих действий нет. Попробуй другую партию или тип.", "empty"));
    render();
  }

  function openGame(i, rally = "") {
    ready = false;
    game = games[i] || games[0];
    gaps = playbackGaps(game.rows);
    $("game").value = String(games.indexOf(game));
    document.title = game.title + " · №51 · VolleyTag";
    video.pause();
    $("error").hidden = $("flag").hidden = $("caption").hidden = $("cursor").hidden = true;
    $("center").hidden = false;
    $("part").replaceChildren();
    $("type").replaceChildren();
    $("rally").replaceChildren();
    add("rally", "", "К розыгрышу");
    for (const [key, gap] of gaps) add("rally", key, "Пробел до №" + gap.id.slice(1) + " · " + clock(gap.start));
    for (const r of game.rows) add("rally", r.id, "№" + r.id.slice(1) + " · " + clock(r.start));
    const actions = playbackTimeline(game.rows, true);
    add("part", "", "Все партии");
    for (const s of new Set(game.rows.map(r => r.set))) add("part", s, "Партия " + s);
    add("type", "", "Все действия");
    add("type", "points", "Очки №51");
    add("type", "review", "Спорные");
    for (const a of new Set(actions.map(e => e.action))) add("type", a, names[a]);
    $("locate").hidden = !game.tracks.length;
    $("locate").setAttribute("aria-pressed", "false");
    $("reserve").checked = false;
    const count = actions.filter(e => e.reserve).length;
    $("reserve").parentElement.hidden = !count;
    $("extra").textContent = "Показать резерв ИИ (+" + count + ")";
    $("status").textContent = game.rows.length + " розыгрышей · " +
      (game.paired ? "Два просмотра ИИ" : "Один просмотр ИИ") +
      (game.rows.some(r => r.gap) ? " · Есть пробелы в счёте" : "");
    $("summary").textContent = "Загружаю запись…";
    $("headline").textContent = $("detail").textContent = $("explain").textContent = "";
    filter();
    video.onloadedmetadata = () => {
      ready = true;
      video.playbackRate = Number($("speed").value);
      $("seek").max = video.duration;
      const row = game.rows.find(r => r.id === rally) || game.rows[0];
      seek(rally === "start" ? 0 : (gaps.get(rally)?.start ?? row.start - 1));
      filter();
    };
    video.src = game.video;
  }

  function toggle() {
    if (video.paused) video.play().catch(syncPlay);
    else video.pause();
  }

  function full() {
    if (document.fullscreenElement) document.exitFullscreen();
    else $("screen").requestFullscreen?.();
  }

  games.forEach((g, i) => add("game", i, g.title));
  $("game").disabled = games.length === 1;
  $("game").onchange = () => {
    const index = Number($("game").value);
    history.replaceState(null, "", "#game=" + (index + 1));
    openGame(index);
  };
  $("rally").onchange = () => {
    const key = $("rally").value;
    const gap = gaps.get(key);
    const r = game.rows.find(x => x.id === key);
    if (!r && !gap) return;
    selected = null;
    $("rally").value = "";
    history.replaceState(null, "", "#game=" + (games.indexOf(game) + 1) + "&rally=" + key);
    seek(gap ? gap.start : r.start - 1, true);
  };
  for (const id of ["part", "type", "reserve"]) $(id).onchange = filter;
  $("play").onclick = $("center").onclick = video.onclick = toggle;
  $("next").onclick = () => go(next);
  $("prev").onclick = () => go(previous);
  $("again").onclick = () => { selected = null; seek(0, true); };
  $("speed").onchange = () => { video.playbackRate = Number($("speed").value); };
  $("back").onclick = () => { selected = null; seek(video.currentTime - 3); };
  $("ahead").onclick = () => { selected = null; seek(video.currentTime + 3); };
  $("seek").oninput = () => { selected = null; seek(Number($("seek").value)); };
  $("full").onclick = full;
  $("locate").onclick = () => {
    $("locate").setAttribute("aria-pressed", String($("locate").getAttribute("aria-pressed") !== "true"));
    render();
  };
  video.onplay = video.onpause = video.onended = syncPlay;
  video.onseeked = video.ontimeupdate = render;
  video.onerror = () => {
    $("error").hidden = false;
    $("center").hidden = true;
    ready = false;
  };
  document.addEventListener("keydown", e => {
    if (e.altKey || e.ctrlKey || e.metaKey || e.target.matches("input,select")) return;
    if (e.code === "Space" && e.target.matches("button:focus-visible")) return;
    const actions = {Space: toggle, ArrowLeft: $("back").onclick, ArrowRight: $("ahead").onclick, KeyF: full};
    if (Object.hasOwn(actions, e.code)) { e.preventDefault(); actions[e.code](); }
  });
  function fromHash() {
    const params = new URLSearchParams(location.hash.slice(1));
    openGame(Number(params.get("game")) - 1, params.get("rally"));
  }
  window.addEventListener("hashchange", fromHash);
  fromHash();
}

if (typeof module !== "undefined") module.exports = {playbackTimeline, playbackPosition, playbackClock, playbackGaps};
if (typeof document !== "undefined") startPlayback();
