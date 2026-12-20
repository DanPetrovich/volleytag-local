const $=selector=>document.querySelector(selector),params=new URLSearchParams(location.search);
const queuePath=params.get("queue"),resultPath=params.get("result"),video=$("#video");
const state={queue:null,rallies:[],pendingStart:null,editing:null,auditAnswers:{},auditItemIds:[]};
const undoStack = [];
let saveQueue = Promise.resolve(), latestRevision = 0, savedRevision = 0;
const clock=value=>{const m=Math.floor(value/60),s=value-m*60;return `${String(m).padStart(2,"0")}:${s.toFixed(2).padStart(5,"0")}`};
function auditedCount(){return state.auditItemIds.filter(id=>state.auditAnswers[id]).length}
function recordAudit(id,decision){state.auditAnswers[id]={rally_id:id,decision,reviewed_at:new Date().toISOString()};if(!state.auditItemIds.includes(id))state.auditItemIds.push(id)}
function render(){
  state.rallies.sort((a,b)=>a.start_s-b.start_s);
  $("#count").textContent=`${state.rallies.length} розыгрышей · проверено ${auditedCount()}/${state.auditItemIds.length}`;
  const pending=state.pendingStart,editing=state.editing;
  $("#undo").disabled = !(editing || pending || undoStack.length);
  $("#pending").classList.toggle("active",Boolean(pending));
  $("#pending").textContent=editing?`Исправляем ${editing.side==="start"?"начало":"конец"} розыгрыша №${editing.index+1}. Поставь видео в нужный момент и нажми соответствующую кнопку.`:(pending?`${Number.isInteger(pending.replace_index)?`Переразмечаем розыгрыш №${pending.replace_index+1}. `:""}Начало: ${clock(pending.time_s)} (${pending.confidence==="exact"?"видно":"оценка"}). Теперь отметь конец.`:"Жду начало следующего розыгрыша");
  $("#start").disabled=Boolean(pending)||Boolean(editing&&editing.side!=="start");$("#startInferred").disabled=$("#start").disabled;
  $("#end").disabled=(!pending&&!editing)||Boolean(editing&&editing.side!=="end");$("#endInferred").disabled=$("#end").disabled;
  $("#rallies").innerHTML=state.rallies.map((row,index)=>`<li><b>№${index+1} · ${clock(row.start_s)}–${clock(row.end_s)}</b> <small>${(row.end_s-row.start_s).toFixed(1)} с · ${row.start_confidence==="exact"?"начало видно":"начало оценено"} · ${row.end_confidence==="exact"?"конец видно":"конец оценён"}${state.auditAnswers[row.id]?` · ✓ ${state.auditAnswers[row.id].decision==="correct"?"проверено":"исправлено"}`:""}</small><br><button data-action="correct" data-index="${index}">✓ верно</button><button data-action="seek" data-index="${index}" data-side="start">к началу</button><button data-action="edit" data-index="${index}" data-side="start">исправить начало</button><button data-action="seek" data-index="${index}" data-side="end">к концу</button><button data-action="edit" data-index="${index}" data-side="end">исправить конец</button><button data-action="delete" data-index="${index}">это не розыгрыш</button></li>`).join("");
  document.querySelectorAll("#rallies button").forEach(button=>button.onclick=()=>handleRallyAction(button));
}
function remember(time) {
  const { rallies, auditAnswers, auditItemIds } = state;
  undoStack.push({ time, snapshot: structuredClone({ rallies, auditAnswers, auditItemIds }) });
  if (undoStack.length > 100) undoStack.shift();
}
function finish(row, decision) {
  recordAudit(row.id, decision);
  state.pendingStart = state.editing = null;
  render();
  save();
  const next = state.rallies.find(candidate => !state.auditAnswers[candidate.id]);
  if (next) { video.pause(); video.currentTime = next.start_s; }
}
function handleRallyAction(button) {
  const { action, side } = button.dataset;
  const index = Number(button.dataset.index), row = state.rallies[index];
  if (action === "seek") { video.pause(); video.currentTime = row[side + "_s"]; return; }
  if (state.pendingStart || state.editing) {
    $("#saved").textContent = "Сначала закончи правку или отмени её";
    return;
  }
  if (action === "edit") {
    video.pause(); video.currentTime = row[side + "_s"];
    state.editing = { index, side };
    render();
  } else if (action === "correct") {
    remember(row.start_s);
    finish(row, "correct");
  } else if (action === "delete" && confirm(`Удалить розыгрыш №${index + 1}?`)) {
    remember(row.start_s);
    state.rallies.splice(index, 1);
    finish(row, "not_rally");
  }
}
function savedStatus() {
  return !state.pendingStart && state.auditItemIds.length && auditedCount() === state.auditItemIds.length
    ? "Аудит готов ✓" : "✓ сохранено";
}
function save() {
  // Serialize now, then POST one snapshot at a time so an old write cannot win.
  const body = JSON.stringify({
    auditPath: resultPath, schema_version: 2, kind: "volleytag.rally-interval-timeline-results",
    queue: queuePath, split: state.queue.split, frozen_tests_used: state.queue.frozen_tests_used,
    rallies: state.rallies, pending_start: state.pendingStart, audit_item_ids: state.auditItemIds,
    audit_answers: state.auditAnswers, updated_at: new Date().toISOString()
  });
  const revision = ++latestRevision;
  $("#saved").textContent = "сохраняю…";
  saveQueue = saveQueue.then(async () => {
    try {
      const response = await fetch("/api/save-dataset-audit", { method: "POST", headers: { "Content-Type": "application/json" }, body });
      if (!response.ok) throw new Error(await response.text());
      savedRevision = revision;
      if (revision === latestRevision) $("#saved").textContent = savedStatus();
    } catch (error) {
      if (revision === latestRevision) $("#saved").textContent = "Ошибка сохранения: " + error.message;
    }
  });
}
window.addEventListener("beforeunload", event => {
  if (savedRevision !== latestRevision) { event.preventDefault(); event.returnValue = true; }
});
function current(){return Number(video.currentTime.toFixed(3))}
function overlaps(start, end, except) {
  return state.rallies.some(row => row !== except && start <= row.end_s && end >= row.start_s);
}
function editBoundary(side, time, confidence) {
  if (state.editing.side !== side) return;
  const row = state.rallies[state.editing.index];
  const start = side === "start" ? time : row.start_s, end = side === "end" ? time : row.end_s;
  if (start >= end || overlaps(start, end, row)) {
    $("#saved").textContent = "Проверь порядок границ и пересечения с соседями";
    return;
  }
  remember(row[side + "_s"]);
  row[side + "_s"] = time;
  row[side + "_confidence"] = confidence;
  finish(row, "adjusted");
}
function markStart(confidence) {
  const time = current();
  if (!state.queue || state.pendingStart || time < state.queue.start_s || time >= state.queue.end_s) return;
  if (state.editing) return editBoundary("start", time, confidence);
  // Keep the five-second shortcut for replacing a prefilled, unreviewed rally.
  const index = state.rallies.findIndex(row => !state.auditAnswers[row.id] &&
    Math.abs(time - row.start_s) <= 5 && time < row.end_s);
  if (overlaps(time, time, state.rallies[index])) {
    $("#saved").textContent = "Начало пересекается с другим розыгрышем";
    return;
  }
  state.pendingStart = { time_s: time, confidence };
  if (index >= 0) state.pendingStart.replace_index = index;
  render(); save();
}
function nextRallyId() {
  // Rejected rows still own their IDs in the audit history.
  const used = new Set([...state.auditItemIds, ...Object.keys(state.auditAnswers), ...state.rallies.map(row => row.id)]);
  let index = 1, id;
  do { id = "rally-" + String(index++).padStart(3, "0"); } while (used.has(id));
  return id;
}
function markEnd(confidence) {
  const time = current(), pending = state.pendingStart;
  if (!state.queue || time < state.queue.start_s || time > state.queue.end_s) return;
  if (state.editing) return editBoundary("end", time, confidence);
  if (!pending) return;
  if (time <= pending.time_s) { $("#saved").textContent = "Конец должен быть после начала"; return; }
  const candidate = state.rallies[pending.replace_index];
  // An entire new rally can fit just before a suggested start.
  const existing = candidate && time > candidate.start_s ? candidate : null;
  if (overlaps(pending.time_s, time, existing)) {
    $("#saved").textContent = "Розыгрыш пересекается с соседним";
    return;
  }
  if (existing && pending.time_s < existing.start_s &&
      !confirm("Конец заходит на следующий розыгрыш. Заменить его обе границы?")) return;
  remember(pending.time_s);
  const row = existing || { id: nextRallyId() };
  Object.assign(row, { start_s: pending.time_s, start_confidence: pending.confidence, end_s: time, end_confidence: confidence });
  if (!existing) state.rallies.push(row);
  finish(row, existing ? "adjusted" : "added");
}
function seek(delta){video.pause();video.currentTime=Math.max(state.queue.start_s,Math.min(state.queue.end_s,video.currentTime+delta))}
video.ontimeupdate=()=>{$("#clock").textContent=clock(video.currentTime);$("#timeline").value=video.currentTime;if(state.queue&&video.currentTime>=state.queue.end_s){video.pause();video.currentTime=state.queue.end_s}};
$("#timeline").oninput=event=>{video.pause();video.currentTime=Number(event.target.value)};
$("#start").onclick=()=>markStart("exact");$("#startInferred").onclick=()=>markStart("inferred");$("#end").onclick=()=>markEnd("exact");$("#endInferred").onclick=()=>markEnd("inferred");
$("#back").onclick=()=>seek(-2);$("#forward").onclick=()=>seek(2);$("#backFine").onclick=()=>seek(-.1);$("#forwardFine").onclick=()=>seek(.1);
$("#undo").onclick = () => {
  if (state.editing) { state.editing = null; render(); return; }
  if (state.pendingStart) state.pendingStart = null;
  else {
    const entry = undoStack.pop();
    if (!entry) return;
    Object.assign(state, entry.snapshot);
    video.pause(); video.currentTime = entry.time;
  }
  render(); save();
};
document.addEventListener("keydown",event=>{if(event.code==="Space"){event.preventDefault();video.paused?video.play():video.pause();return}const key=event.key.toLowerCase();if(key==="s")markStart("exact");else if(key==="i")markStart("inferred");else if(key==="e")markEnd("exact");else if(key==="u")markEnd("inferred");else if(event.key==="ArrowLeft"){event.preventDefault();seek(event.shiftKey ? -.1 : -2)}else if(event.key==="ArrowRight"){event.preventDefault();seek(event.shiftKey ? .1 : 2)}});
async function readTask(path, optional = false) {
  const response = await fetch(`/${path}?v=${Date.now()}`);
  if (optional && response.status === 404) return null;
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}
Promise.all([readTask(queuePath), readTask(resultPath, true)]).then(([queue, result]) => {
  // A read failure or a mismatched old file must never turn into a blank writable audit.
  if (!queuePath || !resultPath || typeof queue.frozen_tests_used !== "boolean" ||
      (result && (result.queue !== queuePath || result.split !== queue.split ||
       result.frozen_tests_used !== queue.frozen_tests_used || !Array.isArray(result.rallies)))) {
    throw new Error("Проверь очередь, файл ответов и выборку");
  }
  state.rallies = result?.rallies || [];
  const ids = state.rallies.map(row => row.id);
  if (new Set(ids).size !== ids.length) throw new Error("Повторяются ID розыгрышей");
  state.pendingStart = result?.pending_start || null;
  state.auditAnswers = result?.audit_answers || {};
  state.auditItemIds = result?.audit_item_ids || ids;
  state.queue = queue;
  video.src = new URL(`/${queue.video}`, location.origin).href;
  $("#timeline").min = queue.start_s; $("#timeline").max = queue.end_s;
  video.addEventListener("loadedmetadata", () => {
    const next = state.rallies.find(row => !state.auditAnswers[row.id]);
    video.currentTime = state.pendingStart?.time_s ?? next?.start_s ?? state.rallies.at(-1)?.end_s ?? queue.start_s;
    render();
    $("#saved").textContent = savedStatus();
  }, { once: true });
}).catch(error => $("#saved").textContent = "Не удалось открыть задание: " + error.message);
