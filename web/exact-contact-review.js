"use strict";

const $ = selector => document.querySelector(selector);
const params = new URLSearchParams(location.search);
const relative = path => path.replace(/^\/+/, "");
const queuePath = relative(params.get("queue") || "vision/runs/touch-temporal-v1/exact-contact-queue.json");
const resultPath = relative(params.get("result") || (params.get("queue")
  ? queuePath.replace(/\.json$/i, "-answers.json")
  : "vision/runs/touch-temporal-v1/exact-contact-results.json"));
const video = $("#video"), timeline = $("#timeline");
const state = { queue: [], index: 0, answers: {}, pending: null, phase: "loading", speed: .5,
  loop: null, zoomed: false };
const actions = { serve: "Подача", attack: "Атака", defense: "Защита", reception: "Приём",
  block: "Блок", set: "Передача", freeball: "Свободный мяч", free_return: "Перекидка",
  cover: "Страховка", save: "Спасение", other: "Другое действие" };
const decisions = {
  KeyT: ["#untimed", "contact_no_frame"],
  KeyC: ["#contact", "contact"], KeyG: ["#nongame", "nongame_contact"],
  KeyN: ["#none", "no_contact"], KeyO: ["#offscreen", "offscreen_contact"], KeyU: ["#uncertain", "uncertain"]
};
const buttons = Object.fromEntries(Object.values(decisions).map(([id, kind]) => [kind, $(id)]));
const current = () => state.queue[state.index];
const fps = () => Number.isFinite(current().fps) && current().fps > 0 ? current().fps : 30;
const firstPending = () => state.queue.findIndex(item => !Object.hasOwn(state.answers, item.id));
const ready = () => state.phase === "ready";

function reviewCue() {
  const item = current(), cue = item?.review_cue_s;
  return item?.input_source === "manual" && Number.isFinite(cue) &&
    cue > item.window_start_s && cue < Math.min(item.window_end_s, video.duration) ? cue : null;
}

function clock(seconds) {
  const ms = Math.round(seconds * 1000);
  return String(Math.floor(ms / 60000)).padStart(2, "0") + ":" + ((ms % 60000) / 1000).toFixed(3).padStart(6, "0");
}

function status(text, error = false) {
  $("#saved").textContent = text;
  $("#saved").classList.toggle("error", error);
}

function phase(name) {
  state.phase = name;
  const done = name === "done";
  const previous = state.answers[current()?.id];
  document.querySelectorAll("main button, #timeline").forEach(control => { control.disabled = !ready(); });
  $("#complete").hidden = !done;
  $("#cue").hidden = $("#cue").disabled = !ready() || reviewCue() === null;
  $("#back").disabled = !done && (!ready() || state.index === 0);
  $("#back").textContent = done ? "← К последнему ответу" : "← Назад";
  $("#resume").hidden = !previous || done;
  $("#retry").hidden = $("#retry").disabled = name !== "retry";
  $("#previous").textContent = previous && !done
    ? "Сохранён ответ · " + buttons[previous.decision].textContent.trim().slice(1).trim() : "";
  if (state.queue.length) {
    const count = Object.keys(state.answers).length;
    $("#progress").textContent = (done ? "" : `Фрагмент ${state.index + 1} · `) + `Проверено ${count} из ${state.queue.length}`;
  }
}

function validateQueue(queue) {
  if (queue?.kind !== "volleytag.exact-contact-queue" || !Array.isArray(queue.items) || !queue.items.length) {
    throw new Error("Пустая очередь или неверный формат");
  }
  const ids = new Set();
  for (const item of queue.items) {
    if (!item || typeof item.id !== "string" || !item.id || ids.has(item.id) ||
        typeof item.video !== "string" || !item.video ||
        ![item.window_start_s, item.approx_time_s, item.window_end_s].every(Number.isFinite) ||
        item.window_start_s < 0 || item.window_start_s >= item.window_end_s ||
        item.approx_time_s < item.window_start_s || item.approx_time_s > item.window_end_s) {
      throw new Error("Проверь ID, видео и границы фрагментов");
    }
    ids.add(item.id);
  }
  return queue.items;
}

async function readFile(path, optional = false) {
  const response = await fetch("/" + path, { cache: "no-store" });
  if (optional && response.status === 404) return null;
  if (!response.ok) throw new Error("Ошибка чтения файла, HTTP " + response.status);
  const data = await response.json();
  if (!data) throw new Error("Пустой файл");
  return data;
}

async function readAnswers() {
  const result = await readFile(resultPath, true);
  if (!result) return {};
  if (result.kind !== "volleytag.exact-contact-results" || typeof result.queue !== "string" ||
      relative(result.queue) !== queuePath || !result.answers ||
      typeof result.answers !== "object" || Array.isArray(result.answers)) {
    throw new Error("Файл ответов не соответствует очереди");
  }
  const ids = new Set(state.queue.map(item => item.id));
  for (const [id, row] of Object.entries(result.answers)) {
    if (!ids.has(id) || row?.item_id !== id || !Object.hasOwn(buttons, row.decision)) {
      throw new Error("Проверь ID и решения в файле ответов");
    }
  }
  return result.answers;
}

function setZoom(enabled, x = .5, y = .5) {
  state.zoomed = enabled;
  video.classList.toggle("zoomed", enabled);
  video.style.transformOrigin = `${100 * x}% ${100 * y}%`;
  $("#zoom").setAttribute("aria-pressed", String(enabled));
  $("#zoom").textContent = enabled ? "Весь кадр" : "Приблизить ×3";
}

function stopLoop() {
  if (!state.loop) return;
  state.loop = null;
  video.playbackRate = state.speed;
  $("#loop").setAttribute("aria-pressed", "false");
  $("#loop").textContent = "Момент ×0,25";
  $("#slow").setAttribute("aria-pressed", String(state.speed === .5));
  $("#normal").setAttribute("aria-pressed", String(state.speed === 1));
}

function toggleLoop() {
  video.pause();
  if (state.loop) return stopLoop();
  const start = Math.max(Number(timeline.min), video.currentTime - .4);
  const end = Math.min(Number(timeline.max), video.currentTime + .4);
  if (start >= end) return;
  state.loop = { start, end };
  $("#loop").setAttribute("aria-pressed", "true");
  $("#loop").textContent = "Стоп повтора";
  $("#slow").setAttribute("aria-pressed", "false");
  $("#normal").setAttribute("aria-pressed", "false");
  video.playbackRate = .25;
  video.currentTime = start;
  play();
}

function play() {
  if (!ready()) return;
  if (video.currentTime >= Number(timeline.max)) video.currentTime = current().window_start_s;
  video.play().catch(error => {
    if (error.name !== "AbortError" && ready()) {
      stopLoop();
      status("Для запуска нажми пробел");
    }
  });
}

function loadItem(index, autoplay = false) {
  video.pause();
  stopLoop();
  setZoom(false);
  state.index = index;
  const item = current(), previous = state.answers[item.id];
  phase("loading");
  $("#action").textContent = actions[item.action] || "Проверка касания";
  const label = item.input_source === "visual_check" ? "№51 · Проверка по видео" :
    `Метка в журнале ${clock(item.approx_time_s)}`;
  $("#meta").textContent = `Источник ${item.source + 1} · ${label} · ${Number(fps().toFixed(2))} кадр/с`;
  const source = new URL("/" + relative(item.video), location.origin).href;
  function position() {
    timeline.min = item.window_start_s;
    timeline.max = Math.min(item.window_end_s, video.duration);
    if (!(Number(timeline.max) > item.window_start_s)) {
      status("Фрагмент вне видео. Проверь очередь.", true);
      return;
    }
    video.playbackRate = state.speed;
    const cue = reviewCue();
    const target = previous?.exact_contact_time_s ?? (!previous && cue !== null ? cue - 1.5 : item.window_start_s);
    video.currentTime = Math.max(item.window_start_s, Math.min(Number(timeline.max), target));
    phase("ready");
    if (autoplay) play();
  }
  if (video.src === source && video.readyState >= 1) position();
  else {
    video.onloadedmetadata = () => { video.onloadedmetadata = null; position(); };
    video.src = source;
    video.load();
  }
}

function resume(autoplay = false) {
  const next = firstPending();
  if (next >= 0) return loadItem(next, autoplay);
  video.pause();
  stopLoop();
  setZoom(false);
  phase("done");
  $("#action").textContent = "Проверка завершена";
  $("#meta").textContent = "";
  status("Готово ✓ Все ответы записаны в файл");
}

async function save() {
  if (!state.pending || (state.phase !== "retry" && !ready())) return;
  phase("saving");
  status("Сохраняю…");
  try {
    // Refuse stale snapshots. A lost POST response may already have reached disk.
    const stored = JSON.stringify(await readAnswers());
    if (stored !== JSON.stringify(state.pending.answers)) {
      if (stored !== JSON.stringify(state.answers)) {
        throw new Error("Ответы изменились в другой вкладке. Перезагрузи страницу");
      }
      const response = await fetch("/api/save-dataset-audit", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(state.pending)
      });
      if (!response.ok) throw new Error("HTTP " + response.status);
      const ack = await response.json();
      if (ack.ok !== true || ack.path !== resultPath) throw new Error("Нет подтверждения записи в выбранный файл");
    }
  } catch (error) {
    phase("retry");
    status("Запись не подтверждена. " + error.message, true);
    return;
  }
  state.answers = state.pending.answers;
  state.pending = null;
  status("Сохранено ✓");
  resume(true);
}

function answer(kind) {
  if (!ready()) return;
  video.pause();
  stopLoop();
  const item = current();
  if (video.seeking || video.readyState < 2 || video.currentTime < item.window_start_s ||
      video.currentTime > Number(timeline.max)) {
    status("Дождись нужного кадра и нажми ещё раз");
    return;
  }
  const exact = ["contact", "nongame_contact"].includes(kind) ? Number(video.currentTime.toFixed(3)) : null;
  const row = {
    item_id: item.id, decision: kind, exact_contact_time_s: exact,
    offset_from_approx_s: exact === null ? null : Number((exact - item.approx_time_s).toFixed(3)),
    answered_at: new Date().toISOString()
  };
  state.pending = {
    auditPath: resultPath, schema_version: 1, kind: "volleytag.exact-contact-results", queue: queuePath,
    answers: { ...state.answers, [item.id]: row }, updated_at: row.answered_at
  };
  return save();
}

function seek(time) {
  video.pause();
  stopLoop();
  video.currentTime = Math.max(Number(timeline.min), Math.min(Number(timeline.max), time));
}
function back() {
  if (state.phase === "done") loadItem(state.queue.length - 1);
  else if (ready() && state.index > 0) loadItem(state.index - 1);
}
function setSpeed(rate) {
  stopLoop();
  video.playbackRate = state.speed = rate;
  $("#slow").setAttribute("aria-pressed", String(rate === .5));
  $("#normal").setAttribute("aria-pressed", String(rate === 1));
}

video.onplay = () => { $("#play").textContent = "Ⅱ Пауза"; };
video.onpause = () => { $("#play").textContent = "▶ Играть"; };
video.onerror = () => {
  if (ready() || state.phase === "loading") {
    phase("error");
    status("Видео недоступно. Проверь файл и перезагрузи страницу.", true);
  }
};
video.ontimeupdate = () => {
  if (!ready()) return;
  const end = Number(timeline.max);
  if (state.loop && !video.seeking && video.currentTime >= state.loop.end) {
    const ended = video.ended;
    video.currentTime = state.loop.start;
    if (ended) play();
  } else if (!state.loop && video.currentTime >= end) {
    video.pause();
    if (video.currentTime > end) video.currentTime = end;
  }
  $("#time").textContent = clock(video.currentTime);
  timeline.value = video.currentTime;
};
timeline.oninput = () => { if (ready()) seek(Number(timeline.value)); };
$("#slow").onclick = () => setSpeed(.5);
$("#normal").onclick = () => setSpeed(1);
$("#prevFrame").onclick = () => seek(video.currentTime - 1 / fps());
$("#nextFrame").onclick = () => seek(video.currentTime + 1 / fps());
$("#play").onclick = () => {
  if (video.paused) return play();
  video.pause();
  stopLoop();
};
$("#loop").onclick = toggleLoop;
$("#zoom").onclick = () => setZoom(!state.zoomed);
video.onclick = event => {
  if (!ready()) return;
  if (state.zoomed) return setZoom(false);
  const rect = video.getBoundingClientRect();
  setZoom(true, (event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height);
};
$("#replay").onclick = () => { seek(current().window_start_s); play(); };
$("#cue").onclick = () => {
  const cue = reviewCue();
  if (ready() && cue !== null) seek(cue);
};
$("#retry").onclick = save;
$("#back").onclick = back;
$("#resume").onclick = () => resume();
for (const [kind, button] of Object.entries(buttons)) {
  button.onclick = event => { if (event.detail < 2) return answer(kind); };
}
const shortcuts = { Space: "#play", ArrowLeft: "#prevFrame", ArrowRight: "#nextFrame",
  KeyL: "#loop", KeyR: "#replay", Backspace: "#back" };
document.addEventListener("keydown", event => {
  if (event.ctrlKey || event.metaKey || event.altKey || event.isComposing) return;
  const selector = shortcuts[event.code] || decisions[event.code]?.[0];
  if (!selector) return;
  event.preventDefault();
  if (event.repeat && !event.code.startsWith("Arrow")) return;
  if (!$(selector).disabled) $(selector).click();
});
window.addEventListener("beforeunload", event => {
  if (state.phase === "saving") { event.preventDefault(); event.returnValue = true; }
});

async function init() {
  phase("loading");
  try {
    if (!queuePath.endsWith(".json") || !resultPath.endsWith(".json") || resultPath === queuePath) {
      throw new Error("Укажи разные файлы JSON для очереди и ответов");
    }
    state.queue = validateQueue(await readFile(queuePath));
    state.answers = await readAnswers();
    status("Ответы сохраняются автоматически");
    resume();
  } catch (error) {
    phase("error");
    status("Не удалось открыть задание. " + error.message, true);
  }
}
init();
