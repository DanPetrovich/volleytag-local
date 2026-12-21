"use strict";

const $ = s => document.querySelector(s);
const video = $("video");
const params = new URLSearchParams(location.search);
const source = params.get("src");
const target = source?.replace(/\.json$/, "-answers.json");
const {names, results: labels} = Scouting;
const outcome = {
  player:"Очко №51", team:"Забил партнёр", error:"Ошибка соперника",
  opponent:"Очко соперника", unknown:"Автор неясен"
};
const views = {selected:"Мои розыгрыши", points:"Мои очки", review:"Спорные", all:"Вся партия", others:"Без меня"};
const url = path => "/" + path.split("/").map(encodeURIComponent).join("/");
const label = e => names[e.action] + " · " + (labels[e.action]?.[e.result] || "Без оценки");
const score = pair => pair.join("–");
const pad = i => String(i).padStart(2, "0");
const clock = t => Math.floor(t / 60) + ":" + pad(Math.floor(t % 60));
const exact = t => clock(Math.round(t * 100) / 100) + "," + pad(Math.round(t * 100) % 100);
const ref = (row, event) => row.id + "@" + (event?.time_s ?? "empty");
const pointKey = row => row.id + "@point";
let proof, draft, rows, groups, current, filter, answers, pending, saving = false;
let hold, lastTime, frame;
function node(tag, value = "", style = "") {
  const el = document.createElement(tag);
  el.textContent = value;
  el.className = style;
  return el;
}
function button(text, fn, style) {
  const el = node("button", text, style);
  el.onclick = fn;
  return el;
}
function status(text, failed = false) {
  $("#status").textContent = text;
  $("#status").classList.toggle("bad", failed);
}
async function load(path, optional = false) {
  if (!ReplayData.local(path) || !path.endsWith(".json")) throw Error("Нужен локальный файл разметки");
  const res = await fetch(url(path), {cache:"no-store", redirect:"error"});
  if (optional && res.status === 404) return null;
  if (!res.ok) throw Error("Не удалось открыть разметку, HTTP " + res.status);
  const data = await res.json();
  if (!data) throw Error("Пустой файл разметки");
  return data;
}

async function saved() {
  return ReplayData.readAnswers(await load(target, true), source, rows);
}
async function persist() {
  const same = (a,b) => JSON.stringify(a) === JSON.stringify(b);
  if (!same(await load(source), proof) || !same(await load(proof.draft), draft)) {
    throw Error("Разметка изменилась. Обнови страницу.");
  }
  const previous = await saved();
  if (same(previous, pending)) return;
  if (!same(previous, answers)) throw Error("В другой вкладке есть изменения. Обнови страницу.");
  const res = await fetch("/api/save-dataset-audit", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify({kind:"volleytag.rally-replay-results", schema_version:1,
      queue:source, auditPath:target, answers:pending, updated_at:new Date().toISOString()})
  });
  const reply = await res.json();
  if (!res.ok || !reply.ok || reply.path !== target || !same(await saved(), pending)) {
    throw Error("Сервер не подтвердил сохранение");
  }
}
function refreshSaved() {
  const count = Object.keys(answers).length;
  status(count ? "Сохранено решений · " + count : "Твои решения сохраняются отдельно");
  const {events, conflicts} = ReplayData.revised(rows, answers);
  const metrics = $("#metrics");
  metrics.replaceChildren();
  for (const [name,value] of Scouting.metrics(events)) {
    metrics.append(node("p",name + " · " + value));
  }
  if (conflicts.length) metrics.append(node("p","Сверь автора очка и действие в №" + conflicts.join(", "),"check"));
  for (const [i, row] of groups[filter].entries()) {
    const done = Boolean(answers[pointKey(row)]) && (row.events.length ?
      row.events.every(e => answers[ref(row,e)]) : Boolean(answers[ref(row)]));
    $("#list").children[i].querySelector(".done").textContent = done ? "✓ " : "";
  }
}
async function save() {
  if (saving || !pending) return;
  saving = true;
  status("Сохраняю…");
  $("#retry").hidden = true;
  document.querySelectorAll("select").forEach(s => s.disabled = true);
  try {
    if (navigator.locks) await navigator.locks.request(target, persist);
    else await persist();
    answers = pending;
    pending = null;
    refreshSaved();
    document.querySelectorAll("select").forEach(s => s.disabled = false);
  } catch (e) {
    status("Не сохранено. " + e.message, true);
    $("#retry").hidden = false;
  } finally { saving = false; }
}
function explainGrade(event) {
  const value = event && (pending || answers)[ref(current, event)];
  const [action, result] = (value || "").split("/");
  const entry = result ? {action, result} : ["wrong_player", "skip"].includes(value) ? null : event;
  Scouting.showGuide($("#actionGuide"), entry ? [entry] : []);
}
function decision(key, kind, description, event) {
  const select = node("select");
  select.setAttribute("aria-label",description);
  const add = (text,value) => select.add(new Option(text,value));
  add(kind === "point" ? "Проверить очко" : "Твоя оценка…", "");
  add("✓ Всё верно","ok");
  add("Не уверен","unsure");
  if (kind === "event") {
    add("Коснулся другой игрок","wrong_player");
    add("Убрать действие","skip");
    for (const [action, options] of Object.entries(labels)) {
      for (const [result, text] of Object.entries(options)) add(names[action] + " · " + text, action + "/" + result);
    }
  } else if (kind === "point") {
    for (const [k,v] of Object.entries(outcome)) if (k !== "unknown") add(v,k);
  } else add("Пропущено касание","missed");
  select.value = (pending || answers)[key] || "";
  select.disabled = Boolean(pending);
  select.classList.toggle("done",Boolean(select.value));
  if (event) select.onfocus = () => explainGrade(event);
  select.onchange = () => {
    pending = {...answers};
    if (select.value) pending[key] = select.value;
    else delete pending[key];
    select.classList.toggle("done",Boolean(select.value));
    if (event) explainGrade(event);
    save();
  };
  return select;
}
$("#retry").onclick = save;

function pause() {
  clearTimeout(hold);
  hold = null;
  video.pause();
  cancelAnimationFrame(frame);
}
function play() {
  clearTimeout(hold);
  hold = null;
  video.play().catch(e => {
    if (e.name !== "AbortError") $("#error").textContent = "Нажми ▶ под видео для воспроизведения";
  });
}
function seek(t, run = false) {
  pause();
  const end = current.end_s - .5 / proof.fps;
  lastTime = video.currentTime = Math.max(current.start_s, Math.min(end,t));
  paint(lastTime);
  if (run) play();
}
function toggle() {
  if (!video.paused) return pause();
  if (video.currentTime >= current.end_s - .6 / proof.fps) seek(current.start_s,true);
  else play();
}
function zoom(mark) {
  $("#zoom").setAttribute("aria-pressed",String(Boolean(mark)));
  $("#screen").classList.toggle("zoom",Boolean(mark));
  if (!mark) return;
  // Keep the frame filled even on serves near the edge of the recording.
  const origin = ratio => 100 * Math.min(1,Math.max(0,(ratio * 2.4 - .5) / 1.4)) + "%";
  video.style.transformOrigin = origin(mark.x / proof.width) + " " + origin(mark.y / proof.height);
}
$("#zoom").onclick = () => {
  if ($("#screen").classList.contains("zoom")) return zoom(null);
  const dist = e => Math.abs(e.mark.t - video.currentTime);
  const nearest = current.events.filter(e => e.mark.visible).sort((a,b) => dist(a) - dist(b))[0];
  if (!nearest) return;
  seek(nearest.mark.t);
  zoom(nearest.mark);
};
function paint(t) {
  $("#time").value = exact(t);
  $("#seek").value = (t - current.start_s) / (current.end_s - current.start_s);
  const idx = current.events.findLastIndex(e => t >= e.mark.t - .18);
  const e = current.events[idx];
  const show = e && t < e.mark.t + 1.4;
  if (!e || !e.mark.visible || Math.abs(t - e.mark.t) > .6) {
    if ($("#screen").classList.contains("zoom")) zoom(null);
  }
  $("#winner").hidden = t < current.end_s - 1.5;
  const marker = $("#marker"), badge = $("#badge");
  marker.hidden = !(show && e.mark.visible && Math.abs(t - e.mark.t) < .16);
  badge.hidden = !show;
  if (show) {
    const doubt = e.status === "check";
    const text = label(e) + (doubt ? " · Спорно" : "") + (!e.mark.visible ? " · За кадром" : "");
    if (badge.textContent !== text) badge.textContent = text;
    badge.classList.toggle("check",doubt);
    marker.classList.toggle("check",doubt);
    if (!marker.hidden) {
      marker.style.left = 100 * e.mark.x / proof.width + "%";
      marker.style.top = 100 * e.mark.y / proof.height + "%";
      marker.classList.toggle("edge",e.mark.x > proof.width * .91);
    }
  }
  Array.from($("#actions").children).forEach((el,i) => el.classList.toggle("current", i === idx && Boolean(show)));
}
function tick() {
  cancelAnimationFrame(frame);
  if (!current || video.paused) return;
  if (!video.seeking) {
    const t = video.currentTime;
    const event = current.events.find(e => lastTime < e.mark.t && t >= e.mark.t);
    if (event && $("#auto").getAttribute("aria-pressed") === "true") {
      seek(event.mark.t);
      // Seek clamps to the last displayable frame. Consume even a later sub-frame mark once.
      lastTime = event.mark.t;
      hold = setTimeout(play, 1050);
      return;
    }
    if (t >= current.end_s) return seek(current.end_s);
    paint(t);
    lastTime = t;
  }
  frame = requestAnimationFrame(tick);
}
video.onplaying = () => { $("#error").textContent = ""; tick(); };
video.ontimeupdate = tick;
video.onplay = () => { $("#play").textContent = "Ⅱ"; };
video.onpause = () => { $("#play").textContent = "▶"; };
video.onerror = () => status("Не удалось открыть исходную запись.", true);
$("#screen").onclick = $("#play").onclick = toggle;
$("#seek").oninput = e => seek(current.start_s + Number(e.target.value) * (current.end_s - current.start_s));
$("#back").onclick = () => seek(video.currentTime - 1/proof.fps);
$("#forward").onclick = () => seek(video.currentTime + 1/proof.fps);
$("#full").onclick = () => seek(current.start_s,true);
$("#slow").onclick = () => {
  video.playbackRate = video.playbackRate === 1 ? .5 : 1;
  $("#slow").setAttribute("aria-pressed",String(video.playbackRate === .5));
};
$("#auto").onclick = () => {
  const enabled = $("#auto").getAttribute("aria-pressed") !== "true";
  $("#auto").setAttribute("aria-pressed",String(enabled));
  if (hold && !enabled) play();
};

function renderDetails(row) {
  const events = $("#actions"), ticks = $("#ticks");
  events.replaceChildren();
  ticks.replaceChildren();
  for (const e of row.events) {
    const t = e.mark.t, doubt = e.status === "check";
    const tick = node("i","",doubt ? "check" : "");
    tick.style.left = 100 * (t - row.start_s) / (row.end_s - row.start_s) + "%";
    ticks.append(tick);
    const card = node("article"), line = node("div","","row");
    const jump = button(exact(t),() => { explainGrade(e); seek(t); },"jump");
    jump.title = "Остановить на этом кадре";
    line.append(jump, node("b",label(e) + (doubt ? " · Спорно" : ""),doubt ? "check":""),
      button("▶ Повтор",() => { explainGrade(e); seek(t - 1.6,true); }),
      decision(ref(row,e),"event","Проверить действие на " + exact(t),e));
    card.append(line,node("p",e.note));
    events.append(card);
  }
  if (!row.events.length) {
    const el = node("article"), line = node("div","","row");
    const choice = row.player_decision;
    const message = choice?.count_as_touch ? "Касание по твоему решению · без оценки" :
      choice ? "Ты исключил касание" : "ИИ не отметил твоих действий";
    line.append(node("b",message), decision(ref(row),"empty","Проверить отсутствие оценки"));
    el.append(line);
    events.append(el);
  }
  const point = row.point, line = node("div","","row");
  line.append(node("span",score(point.before) + " → " + score(point.after),"score"),
    node("b",outcome[point.scorer],point.scorer === "player" ? "win":""),
    button("▶ Концовка",() => seek(row.end_s - 5,true)),
    decision(pointKey(row),"point","Кому присудить очко"));
  $("#outcome").replaceChildren(line,node("p",point.note));
  if (point.gap) $("#outcome").append(node("p",point.gap,"check"));
}
function relevant(row) {
  if (filter === "points") return row.events.find(e => ["kill","point","ace"].includes(e.result) && e.status === "likely");
  if (filter === "review") return row.events.find(e => e.status === "check");
  return row.events.find(e => e.status === "likely" && (e.action === filter || e.action + "/" + e.result === filter));
}
function openRow(row, preview = false) {
  if (!row) return;
  zoom(null);
  current = row;
  $("#zoom").disabled = !row.events.some(e => e.mark.visible);
  $("#winner").textContent = outcome[row.point.scorer] + " · " + score(row.point.after);
  $("#winner").classList.toggle("win",row.point.scorer === "player");
  const collection = groups[filter], idx = collection.indexOf(row);
  $("#previous").disabled = idx < 1;
  $("#next").disabled = idx === collection.length - 1;
  $("#title").textContent = "Розыгрыш №" + row.index;
  $("#position").textContent = (idx + 1) + " из " + collection.length;
  const list = $("#list"), card = list.children[idx];
  list.querySelector('[aria-current=true]')?.removeAttribute("aria-current");
  card.setAttribute("aria-current","true");
  const rect = card.getBoundingClientRect(), box = list.getBoundingClientRect();
  if (rect.top < box.top) list.scrollTop += rect.top - box.top;
  if (rect.bottom > box.bottom) list.scrollTop += rect.bottom - box.bottom;
  renderDetails(row);
  const event = relevant(row) || row.events[0];
  explainGrade(event);
  if (preview) seek(event?.mark.t ?? row.start_s);
  else seek(row.start_s,true);
}
function show(key, initial = null) {
  const collection = groups[key];
  if (!collection?.length) return;
  filter = key;
  document.querySelectorAll("[data-filter]").forEach(el => el.setAttribute("aria-pressed",String(el.dataset.filter === key)));
  const [action,result] = key.split("/");
  $("#collection").textContent = views[key] || names[action] + (result ? " · " + labels[action][result] : "");
  $("#count").textContent = "Розыгрышей · " + collection.length;
  const list = $("#list");
  list.replaceChildren();
  for (const row of collection) {
    const card = button("",() => openRow(row)), line = node("span","","row");
    const number = node("b","№" + row.index);
    number.prepend(node("span","","done win"));
    line.append(number, node("time",clock(row.start_s)), node("span",outcome[row.point.scorer],
      "flag" + (row.point.scorer === "player" ? " win" : "")));
    const caption = row.events.map(e => label(e) + (e.status === "check" ? " ?" : "")).join("  /  ");
    const empty = row.player_decision?.count_as_touch ? "По твоему решению" : "Без действий";
    card.append(line,node("small",caption || empty,row.review ? "check" : ""));
    list.append(card);
  }
  list.scrollTop = 0;
  if (!pending) refreshSaved();
  openRow(initial || collection[0],true);
}
function filterButton(key, title, count) {
  const control = button(title,() => show(key));
  control.dataset.filter = key;
  control.append(node("strong",count));
  control.disabled = !count;
  return control;
}
function buildStats() {
  const graded = rows.flatMap(r => r.events).filter(e => e.status === "likely");
  for (const [k,v] of Object.entries(views)) $("#filters").append(filterButton(k,v,groups[k].length));
  $("#total").textContent = graded.length;
  for (const [action, grades] of Object.entries(labels)) {
    const subset = graded.filter(e => e.action === action);
    if (!subset.length) continue;
    const div = node("div","","options");
    div.append(filterButton(action,names[action],subset.length));
    for (const [result,text] of Object.entries(grades)) {
      const n = subset.filter(e => e.result === result).length;
      if (n) div.append(filterButton(action + "/" + result,text,n));
    }
    $("#results").append(div);
  }
  const gaps = rows.filter(r => r.point.gap).map(r => "№" + r.index);
  $("#score").textContent = "Счёт в порядке табло — соперник и наша команда. " +
    (gaps.length ? "Между фрагментами счёт меняется перед " + gaps.join(", ") + ". Эти очки не приписаны игрокам." : "");
}
function move(direction) {
  const collection = groups[filter];
  openRow(collection[collection.indexOf(current) + direction]);
}
$("#previous").onclick = () => move(-1);
$("#next").onclick = () => move(1);
document.addEventListener("keydown",event => {
  if (!current || event.altKey || event.ctrlKey || event.metaKey ||
      event.target.matches("input,select,button,summary")) return;
  const action = {" ":toggle, ArrowRight:() => move(1), ArrowLeft:() => move(-1)}[event.key];
  if (action) { event.preventDefault(); action(); }
});
async function start() {
  if (!source?.endsWith("/proof.json")) throw Error("Открой ссылку на разбор партии с файлом proof.json");
  proof = await load(source);
  draft = await load(proof.draft);
  rows = ReplayData.merge(proof,draft);
  groups = ReplayData.filters(rows);
  answers = await saved();
  $("#match").textContent = "Партия " + draft.set;
  const requested = params.get("view");
  const row = rows.find(r => r.index === Number(params.get("rally")));
  const key = Object.hasOwn(groups,requested) && groups[requested].length ? requested : "selected";
  const firstGroup = groups[key].length && (!row || groups[key].includes(row)) ? key : "all";
  video.onloadedmetadata = () => {
    if (video.videoWidth !== proof.width || video.videoHeight !== proof.height ||
        video.duration + .05 < rows.at(-1).end_s) {
      pause();
      document.querySelector("main").hidden = true;
      status("Размер или длительность видео не совпадает с разметкой",true);
      return;
    }
    document.querySelector("main").hidden = false;
    buildStats();
    show(firstGroup,row);
  };
  video.src = url(draft.video);
}
start().catch(e => status(e.message,true));
