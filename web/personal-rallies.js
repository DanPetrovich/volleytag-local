"use strict";

const $ = selector => document.querySelector(selector);
const params = new URLSearchParams(location.search);
const queuePath = (params.get("queue") || "").replace(/^\//, "");
const resultPath = queuePath.replace(/\.json$/, "-answers.json");
let blind = params.get("blind") === "1";
const video = $("#video"), timeline = $("#timeline");
const labels = {
  player51_touch: "Касание", no_player51_touch: "Нет касания",
  uncertain: "Не уверен", bad_window: "Сбой нарезки"
};
const decisions = { yes: "player51_touch", no: "no_player51_touch", unsure: "uncertain", bad: "bad_window" };
const filters = ["all", "confirmed", "selected", "uncertain"];
const state = { phase: "loading", items: [], rows: [], answers: {}, pending: null,
  filter: "all", current: null, speed: 1, queue: null, reel: false, visual: false };
const answerOf = item => Object.hasOwn(state.answers, item.id) ? state.answers[item.id].decision : null;
const index = () => state.rows.indexOf(state.current);
const ready = () => state.phase === "ready";
const canWatchReel = () => !blind || (state.filter === "confirmed" && state.items.every(answerOf));
const clock = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
const local = path => typeof path === "string" && path.startsWith("vision/runs/") &&
  !/[\\%?#\u0000-\u001f]/.test(path) && !path.split("/").some(part => !part || part === "." || part === "..");
const url = path => "/" + path.split("/").map(encodeURIComponent).join("/");

async function read(path, optional = false) {
  const response = await fetch(url(path), { cache: "no-store", redirect: "error" });
  if (optional && response.status === 404) return null;
  if (!response.ok) throw new Error("Ошибка чтения файла, HTTP " + response.status);
  const data = await response.json();
  if (!data) throw new Error("Пустой файл");
  return data;
}

function validate(queue) {
  if (queue.kind !== "volleytag.personal-rallies" || queue.schema_version !== 1 ||
      !["experiment", "audit"].includes(queue.mode) || queue.frozen_tests_used !== false ||
      queue.player !== 51 || !Array.isArray(queue.items) ||
      !queue.items.length) throw new Error("Проверь формат и назначение очереди");
  const ids = new Set(), sources = new Map();
  for (const row of queue.items) {
    if (!row || typeof row.id !== "string" || !row.id || ids.has(row.id) || !local(row.video) ||
        typeof row.selected !== "boolean" || !Number.isFinite(row.window_start_s) ||
        !Number.isFinite(row.window_end_s) || row.window_start_s < 0 || row.window_end_s <= row.window_start_s) {
      throw new Error("Проверь видео, ID и границы фрагментов");
    }
    ids.add(row.id);
    if (!sources.has(row.video)) sources.set(row.video, sources.size);
  }
  // Keep the generator's match order, but always play each match chronologically.
  return queue.items.map(item => ({ ...item, source: sources.size > 1 ? sources.get(item.video) + 1 : 0 }))
    .sort((a, b) => a.source - b.source || a.window_start_s - b.window_start_s);
}

async function readAnswers() {
  const data = await read(resultPath, true);
  if (!data) return {};
  if (data.schema_version !== 1 || data.kind !== "volleytag.personal-rallies-results" ||
      data.queue !== queuePath || !data.answers || typeof data.answers !== "object" || Array.isArray(data.answers)) {
    throw new Error("Файл ответов не соответствует подборке");
  }
  const ids = new Set(state.items.map(item => item.id));
  for (const [id, row] of Object.entries(data.answers)) {
    if (!ids.has(id) || row?.item_id !== id || !Object.hasOwn(labels, row.decision) ||
        typeof row.answered_at !== "string" || !Number.isFinite(Date.parse(row.answered_at))) {
      throw new Error("Проверь сохранённые ответы");
    }
  }
  return data.answers;
}

function status(message, error = false) {
  $("#status").textContent = message;
  $("#status").classList.toggle("error", error);
}

function phase(name) {
  state.phase = name;
  document.querySelectorAll("button, #timeline").forEach(button => { button.disabled = !ready(); });
  $("#prev").disabled = !ready() || index() < 1;
  $("#next").disabled = !ready() || index() >= state.rows.length - 1;
  $("#confirmed").disabled = !ready() || !Number($("#numConfirmed").textContent);
  $("#selected").disabled = !ready() || blind || !Number($("#numSelected").textContent);
  $("#uncertain").disabled = !ready() || $("#uncertain").hidden;
  $("#reel").disabled = !ready() || !canWatchReel();
  $("#retry").disabled = $("#retry").hidden = name !== "retry";
}

function interval(item) {
  return (item.source ? "Видео " + item.source + " · " : "") +
    clock(item.window_start_s) + " – " + clock(item.window_end_s);
}

function render(filter) {
  const selected = blind ? [] : state.items.filter(row => row.selected);
  const uncertain = state.visual ? state.items.filter(row => row.visual_estimate === "uncertain") : [];
  const confirmed = state.items.filter(row => answerOf(row) === "player51_touch");
  const groups = { all: state.items, selected, uncertain, confirmed };
  state.filter = groups[filter].length ? filter : "all";
  state.rows = groups[state.filter];
  $("#selected").hidden = blind;
  $("#uncertain").hidden = !uncertain.length;
  $("#reel").hidden = !canWatchReel();
  $("#numSelected").textContent = blind ? "" : selected.length;
  $("#numUncertain").textContent = uncertain.length || "";
  $("#numAll").textContent = state.items.length;
  $("#numConfirmed").textContent = confirmed.length;
  for (const name of filters) $("#" + name).setAttribute("aria-pressed", String(state.filter === name));
  const checked = Object.keys(state.answers).length;
  $("#progress").textContent = "Проверено " + checked + " из " + state.items.length;
  $("#meter").max = state.items.length;
  $("#meter").value = checked;
  $("#mode").textContent = {
    all: blind ? "Проверка без подсказок" : "Все фрагменты",
    confirmed: "Подтверждено тобой",
    selected: state.visual ? "Подборка ИИ" : "Возможные касания",
    uncertain: "ИИ сомневается"
  }[state.filter];
  $("#total").textContent = clock(Math.round(state.rows.reduce((s, r) => s + r.window_end_s - r.window_start_s, 0))) + " видео";
  $("#list").replaceChildren(...state.rows.map((item, i) => {
    const button = document.createElement("button");
    const decision = answerOf(item);
    button.dataset.answer = decision || "";
    const number = document.createElement("span"), tag = document.createElement("span");
    number.className = "index";
    number.textContent = String(i + 1).padStart(2, "0");
    tag.className = "tag";
    tag.textContent = decision ? labels[decision] : Math.round(item.window_end_s - item.window_start_s) + " с";
    button.append(number, interval(item), tag);
    button.onclick = () => openItem(item, true);
    return button;
  }));
}

function setReel(enabled) {
  state.reel = enabled;
  $("#reel").setAttribute("aria-pressed", String(enabled));
  $("#reel").title = enabled ? "Остановить показ списка" : "С первого фрагмента в списке, без записи ответов";
  $("#reel").textContent = enabled ? "Стоп показа" : "Смотреть подряд";
}

function play() {
  if (!ready()) return;
  const item = state.current;
  if (video.currentTime >= Number(timeline.max)) video.currentTime = Number(timeline.min);
  video.play().catch(error => {
    if (error.name !== "AbortError" && ready() && item === state.current) {
      setReel(false);
      status("Для запуска нажми пробел");
    }
  });
}

function openItem(item, autoplay = false) {
  if (!item || state.pending) return;
  video.pause();
  state.current = item;
  phase("loading");
  $("#title").textContent = "Фрагмент " + (index() + 1) + " из " + state.rows.length;
  $("#interval").textContent = interval(item);
  const buttons = $("#list").children;
  for (const button of buttons) button.removeAttribute("aria-current");
  buttons[index()].setAttribute("aria-current", "true");
  buttons[index()].scrollIntoView({ block: "nearest", container: "nearest" });
  const previous = answerOf(item);
  for (const [id, decision] of Object.entries(decisions)) {
    $("#" + id).setAttribute("aria-pressed", String(previous === decision));
  }
  const source = new URL(url(item.video), location.origin).href;
  function position() {
    if (!Number.isFinite(video.duration) || item.window_end_s > video.duration + .05 ||
        item.window_start_s >= video.duration) {
      setReel(false);
      status("Фрагмент выходит за пределы видео. Проверь очередь.", true);
      return;
    }
    timeline.min = item.window_start_s;
    timeline.max = Math.min(item.window_end_s, video.duration);
    timeline.value = video.currentTime = item.window_start_s;
    $("#elapsed").textContent = clock(0);
    $("#duration").textContent = clock(Math.ceil(timeline.max - timeline.min));
    video.playbackRate = state.speed;
    phase("ready");
    status(previous ? "Твой ответ · " + labels[previous] : "Ответы сохраняются отдельно от статистики");
    if (autoplay) play();
  }
  if (video.src === source && video.readyState >= 1) position();
  else {
    video.onloadedmetadata = () => { video.onloadedmetadata = null; position(); };
    video.src = source;
    video.load();
  }
}

function show(filter) {
  setReel(false);
  render(filter);
  openItem(state.rows.find(item => !answerOf(item)) || state.rows[0]);
}

async function persist() {
  const stale = "Файл изменился в другой вкладке. Перезагрузи страницу.";
  if (JSON.stringify(await read(queuePath)) !== state.queue) throw new Error(stale);
  const stored = JSON.stringify(await readAnswers());
  if (stored === JSON.stringify(state.pending.answers)) return; // POST succeeded but its reply was lost.
  if (stored !== JSON.stringify(state.answers)) throw new Error(stale);
  const response = await fetch("/api/save-dataset-audit", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(state.pending)
  });
  if (!response.ok) throw new Error("HTTP " + response.status);
  const ack = await response.json();
  if (ack.ok !== true || ack.path !== resultPath) throw new Error("Сервер не подтвердил запись файла");
}

async function save() {
  if (!state.pending || (!ready() && state.phase !== "retry")) return;
  phase("saving");
  status("Сохраняю…");
  try {
    if (navigator.locks) await navigator.locks.request(resultPath, persist);
    else await persist();
  } catch (error) {
    phase("retry");
    status("Запись не подтверждена. " + error.message, true);
    return;
  }
  state.answers = state.pending.answers;
  state.pending = null;
  const old = index();
  render(state.filter);
  const order = [...state.rows.slice(old + 1), ...state.rows.slice(0, old + 1)];
  const next = order.find(item => !answerOf(item));
  if (next) {
    openItem(next, true);
    if (ready()) status("Сохранено ✓");
  }
  else {
    openItem(state.rows.includes(state.current) ? state.current : state.rows[0]);
    status(state.rows.length === state.items.length ? "Все ответы сохранены ✓" : "Ответы в этом списке сохранены ✓");
  }
}

function answer(decision) {
  if (!ready()) return;
  setReel(false);
  video.pause();
  if (video.seeking || video.readyState < 2) {
    status("Дождись загрузки видео и нажми ещё раз");
    return;
  }
  const id = state.current.id, now = new Date().toISOString();
  state.pending = { schema_version: 1, kind: "volleytag.personal-rallies-results",
    queue: queuePath, auditPath: resultPath, updated_at: now,
    answers: { ...state.answers, [id]: { item_id: id, decision, answered_at: now } } };
  return save();
}

video.onplay = () => { $("#play").textContent = "Ⅱ Пауза"; };
video.onpause = () => { $("#play").textContent = "▶ Играть"; };
video.onerror = () => {
  setReel(false);
  if (state.pending) return;
  phase("error");
  status("Видео недоступно. Проверь исходный файл и перезагрузи страницу.", true);
};
video.ontimeupdate = () => {
  if (!ready()) return;
  const end = Number(timeline.max), start = Number(timeline.min);
  if (video.currentTime >= end) {
    if (state.reel && (!video.paused || video.ended) && !video.seeking) {
      const next = state.rows[index() + 1];
      if (next) return openItem(next, true);
      setReel(false);
      status("Просмотр списка завершён");
    }
    video.pause();
    if (video.currentTime > end) video.currentTime = end;
  } else if (video.currentTime < start) video.currentTime = start;
  timeline.value = video.currentTime;
  $("#elapsed").textContent = video.currentTime >= end ? $("#duration").textContent : clock(video.currentTime - start);
};
timeline.oninput = () => { video.pause(); video.currentTime = Number(timeline.value); };
$("#prev").onclick = () => openItem(state.rows[index() - 1], true);
$("#next").onclick = () => openItem(state.rows[index() + 1], true);
$("#play").onclick = () => video.paused ? play() : video.pause();
$("#reel").onclick = () => {
  if (!ready() || !canWatchReel()) return;
  setReel(!state.reel);
  if (state.reel) openItem(state.rows[0], true);
  else video.pause();
};
video.onclick = () => $("#play").click();
$("#replay").onclick = () => { video.currentTime = Number(timeline.min); play(); };
$("#slow").onclick = () => {
  state.speed = state.speed === 1 ? .5 : 1;
  video.playbackRate = state.speed;
  $("#slow").setAttribute("aria-pressed", String(state.speed === .5));
};
$("#retry").onclick = save;
for (const name of filters) $("#" + name).onclick = () => show(name);
for (const [id, decision] of Object.entries(decisions)) {
  $("#" + id).onclick = event => { if (event.detail < 2) return answer(decision); };
}
const shortcuts = { Space: "play", KeyR: "replay", ArrowLeft: "prev", ArrowRight: "next",
  KeyT: "yes", KeyN: "no", KeyU: "unsure", KeyB: "bad" };
document.addEventListener("keydown", event => {
  if (event.ctrlKey || event.metaKey || event.altKey || event.isComposing || !Object.hasOwn(shortcuts, event.code)) return;
  event.preventDefault();
  if (!event.repeat) $("#" + shortcuts[event.code]).click();
});
window.addEventListener("beforeunload", event => {
  if (state.pending) { event.preventDefault(); event.returnValue = true; }
});

async function init() {
  phase("loading");
  try {
    if (!local(queuePath) || !queuePath.endsWith(".json") || params.has("result")) {
      throw new Error("Укажи очередь JSON из vision/runs через параметр queue");
    }
    const queue = await read(queuePath);
    state.items = validate(queue);
    state.queue = JSON.stringify(queue);
    blind = blind || queue.mode === "audit";
    state.visual = !blind && queue.selection_source === "visual_review";
    $("#warning").hidden = blind || queue.mode !== "experiment";
    if (state.visual) {
      $("#selected").title = "Возможные касания по оценке ИИ";
      const mixed = state.items.some(row => row.selected && row.visual_estimate === "uncertain");
      $("#warning").textContent = "ИИ отобрал фрагменты по кадрам и мог пропустить касания." +
        (mixed ? " Спорные эпизоды тоже входят в подборку." : "");
    }
    state.answers = await readAnswers();
    const view = params.get("view");
    show(!blind && filters.includes(view) ? view : "all");
  } catch (error) {
    phase("error");
    status("Не удалось открыть подборку. " + error.message, true);
  }
}

init();
