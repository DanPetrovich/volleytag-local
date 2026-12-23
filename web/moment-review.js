"use strict";

const fps = 25;
const frame = seconds => Math.round(seconds * fps);
const clamp = (x, low, high) => Math.min(high, Math.max(low, x));
const labels = {no: "Нет", yes: "Да", unclear: "Не видно"};

function segment(items, index, original, duration) {
  const item = items[index];
  const mark = frame(original ? item.f : item.pause);
  const start = original ? Math.max(0, mark - 3 * fps) : frame(item.start);
  const end = original ? mark + 3 * fps : frame(items[index + 1]?.start ?? duration);
  const last = Math.min(end, frame(duration)) - 1;
  if (!(start <= mark && mark <= last)) throw Error("Нет нужного кадра");
  return {start, mark, last};
}

// The reel triples frames -7 through +13 and holds the proposed frame for 10 extra frames.
function originalOffset(delta) {
  if (delta < -26) return delta + 19;
  if (delta < -5) return Math.floor((delta + 5) / 3);
  if (delta < 8) return 0;
  if (delta < 47) return 1 + Math.floor((delta - 8) / 3);
  return delta - 33;
}

function nextOpen(items, answers, after = -1) {
  for (let step = 1; step <= items.length; step++) {
    const i = (after + step) % items.length;
    if (!Object.hasOwn(answers, items[i].key)) return i;
  }
  return -1;
}

function clock(seconds) {
  const hundredths = Math.round(seconds * 100);
  const pad = x => String(x).padStart(2, "0");
  return pad(Math.floor(hundredths / 6000)) + ":" + pad(Math.floor(hundredths / 100) % 60)
    + "," + pad(hundredths % 100);
}

if (typeof module !== "undefined") module.exports = {segment, originalOffset, nextOpen, clock};
if (typeof document !== "undefined") init();

async function init() {
  const $ = id => document.getElementById(id);
  const video = document.querySelector("video");
  const choices = [...document.querySelectorAll(".choice")];
  const error = message => {
    $("error").textContent = message;
    $("error").hidden = !message;
  };
  let items, state;
  try {
    const response = await fetch("/api/moments");
    if (!response.ok) throw Error();
    ({items, ...state} = await response.json());
  } catch {
    error("Не удалось открыть список. Проверь локальный сервер и обнови страницу.");
    return;
  }

  let index = 0, original = false, clip, saving = false, ready = false, lastAnswer = -1;
  const item = () => items[index];
  const at = () => Math.floor(video.currentTime * fps + 0.0001);
  const buttons = items.map((row, i) => {
    const button = document.createElement("button");
    button.textContent = i + 1;
    button.onclick = () => select(i);
    document.querySelector("nav").append(button);
    return button;
  });

  function controls() {
    for (const button of choices) button.disabled = saving || !ready;
    $("prev").disabled = saving || !index;
    $("next").disabled = saving || index === items.length - 1;
    $("clear").disabled = saving;
    $("skip").disabled = saving || nextOpen(items, state.answers) < 0;
    for (const id of ["scrub", "mark", "back", "forward", "play", "again"]) $(id).disabled = !ready;
  }

  function render() {
    const answers = state.answers;
    const values = Object.values(answers);
    const count = values.length;
    const done = count === items.length;
    const picked = answers[item().key];
    $("number").textContent = "Момент " + (index + 1) + " из " + items.length;
    $("rally").textContent = "Партия " + item().s + "  ·  Розыгрыш №" + item().n;
    $("stamp").textContent = "Отметка в матче  ·  " + clock(item().t);
    $("progress").max = items.length;
    $("progress").value = count;
    $("count").textContent = done ? "Все ответы сохранены" : "Готово " + count + " из " + items.length;
    $("summary").textContent = Object.entries(labels).map(([k, label]) =>
      label + " " + values.filter(x => x === k).length).join("   ·   ") + "   ·   Осталось " + (items.length - count);
    $("status").textContent = saving ? "Сохраняю…" : done ? "Все ответы сохранены"
      : lastAnswer >= 0 ? "№" + (lastAnswer + 1) + " сохранён"
      : picked ? "Ответ сохранён" : "Без ответа";
    $("clear").hidden = !picked;
    for (const b of choices) b.setAttribute("aria-pressed", String(b.dataset.choice === picked));
    buttons.forEach((b, i) => {
      const row = items[i], choice = answers[row.key];
      if (choice) b.dataset.choice = choice;
      else delete b.dataset.choice;
      b.setAttribute("aria-current", String(i === index));
      b.title = "Розыгрыш №" + row.n + " · " + clock(row.t) + " · " + (labels[choice] || "Без ответа");
    });
    controls();
  }

  function seek(target) {
    video.currentTime = (clamp(target, clip.start, clip.last) + 0.12) / fps;
  }

  function play() {
    video.play().catch(() => { $("play").textContent = "Пуск"; });
  }

  function load(mode, offset = null) {
    original = mode;
    ready = false;
    clip = null;
    video.pause();
    video.style.visibility = "hidden";
    $("loading").hidden = false;
    $("time").hidden = true;
    $("source").setAttribute("aria-pressed", String(mode));
    $("reel").setAttribute("aria-pressed", String(!mode));
    controls();
    const start = () => {
      try {
        clip = segment(items, index, mode, video.duration);
      } catch {
        error("Отметка за пределами видео. Проверь исходный файл.");
        return;
      }
      $("scrub").max = clip.last - clip.start;
      $("tick").style.left = (clip.mark - clip.start) / (clip.last - clip.start) * 100 + "%";
      video.playbackRate = Number($("speed").value);
      seek(offset === null ? clip.start : clip.mark + offset);
      if (offset === null) play();
    };
    const path = mode ? "/source.mp4" : "/reel.mp4";
    video.onloadedmetadata = null;
    if (video.getAttribute("src") !== path || video.error) video.src = path;
    if (video.readyState >= 1) start();
    else video.onloadedmetadata = start;
  }

  function select(i, saved = -1) {
    if (saving || i < 0 || i >= items.length) return;
    index = i;
    lastAnswer = saved;
    load(original);
    render();
  }

  function step(direction) {
    if (!ready) return;
    video.pause();
    if (original) seek(at() + direction);
    else load(true, originalOffset(at() - clip.mark) + direction);
  }

  function toggle() {
    if (!ready) return;
    if (!video.paused) return video.pause();
    if (at() >= clip.last) seek(clip.start);
    play();
  }

  function update() {
    if (!clip || video.seeking || !ready) return;
    $("scrub").value = at() - clip.start;
    if (original) {
      $("time").textContent = "Кадр  " + clock(at() / fps);
      $("time").hidden = false;
    }
    if (!video.paused && at() >= clip.last) {
      if ($("loop").checked) seek(clip.start);
      else {
        video.pause();
        seek(clip.mark);
      }
    }
  }

  function tick() {
    update();
    if (!video.paused) requestAnimationFrame(tick);
  }
  video.onseeked = () => {
    if (!clip || video.seeking || at() < clip.start || at() > clip.last) return;
    if (!ready) {
      ready = true;
      video.style.visibility = "visible";
      $("loading").hidden = true;
      controls();
    }
    update();
  };
  video.onerror = () => {
    ready = false;
    controls();
    error("Видео не открылось. Попробуй другой режим или обнови страницу.");
  };
  video.onplay = () => { $("play").textContent = "Пауза"; tick(); };
  video.onpause = () => { $("play").textContent = "Пуск"; };
  video.ontimeupdate = update;
  video.onended = () => {
    if (ready && $("loop").checked) $("again").click();
  };
  document.addEventListener("visibilitychange", () => { if (document.hidden) video.pause(); });
  video.onclick = $("play").onclick = toggle;
  $("again").onclick = () => { seek(clip.start); play(); };
  $("mark").onclick = () => { video.pause(); seek(clip.mark); };
  $("scrub").oninput = () => { video.pause(); seek(clip.start + Number($("scrub").value)); };
  $("speed").onchange = () => {
    video.playbackRate = Number($("speed").value);
    $("speed").blur();
  };
  $("back").onclick = () => step(-1);
  $("forward").onclick = () => step(1);
  $("source").onclick = () => load(true);
  $("reel").onclick = () => load(false);
  $("prev").onclick = () => select(index - 1);
  $("next").onclick = () => select(index + 1);
  $("skip").onclick = () => select(nextOpen(items, state.answers));

  async function answer(choice) {
    if (saving || !ready) return;
    const {batch, revision} = state;
    const key = item().key;
    const advance = choice && $("auto").checked && !Object.hasOwn(state.answers, key);
    saving = true;
    video.pause();
    error("");
    render();
    let next = -1;
    try {
      const response = await fetch("/api/moments", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({batch, revision, key, choice}),
      });
      if (response.status === 409) {
        error("Ответы изменились в другой вкладке. Обнови страницу перед продолжением.");
        return;
      }
      if (!response.ok) throw Error();
      state = await response.json();
      lastAnswer = choice ? index : -1;
      if (advance) next = nextOpen(items, state.answers, index);
    } catch {
      error("Сохранение не подтверждено. Проверь соединение и повтори ответ.");
    } finally {
      saving = false;
      if (next >= 0) select(next, index);
      else render();
    }
  }
  for (const b of choices) b.onclick = event => {
    if (event.detail <= 1) answer(b.dataset.choice);
  };
  $("clear").onclick = () => answer(null);
  document.addEventListener("keydown", event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.target.tagName === "SELECT") return;
    const commands = {Space: "play", KeyR: "again", KeyM: "mark", ArrowLeft: "prev",
      ArrowRight: "next", Comma: "back", Period: "forward"};
    const choice = choices[Number(event.key) - 1];
    const button = choice || $(commands[event.code]);
    if (!button) return;
    event.preventDefault();
    if (!event.repeat || ["Comma", "Period"].includes(event.code)) button.click();
  });

  document.querySelector("main").hidden = false;
  select(Math.max(0, nextOpen(items, state.answers)));
}
