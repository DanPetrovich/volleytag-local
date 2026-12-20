const video = document.querySelector('#video');
const els = Object.fromEntries([...document.querySelectorAll('[id]')].map(el => [el.id, el]));
const pageParams = new URLSearchParams(location.search);
const matchName = pageParams.get('match') || '';
const legacySlug = matchName.replace(/[^a-z0-9_-]/gi, '').slice(0, 80);
// Preserve all unambiguous old keys. '~' never occurred in a legacy slug.
const matchSlug = matchName === legacySlug ? legacySlug : '~' + encodeURIComponent(matchName);
const STORAGE_KEY = matchSlug ? `volleytag-51-events-v2:${matchSlug}` : 'volleytag-51-events-v2';
const SETTINGS_KEY = matchSlug ? `volleytag-51-settings-v2:${matchSlug}` : 'volleytag-51-settings-v2';
const SHEETS_KEY = 'volleytag-sheets-settings-v1';
const MATCH_DETAILS_KEY = matchSlug ? `${SHEETS_KEY}:${matchSlug}` : SHEETS_KEY;
const MATCH_ID_KEY = matchSlug ? `volleytag-current-match-id-v1:${matchSlug}` : 'volleytag-current-match-id-v1';

const labels = {
  reception: { label: 'Приём', perfect: 'идеальный', positive: 'позитивный', negative: 'негативный', error: 'ошибка' },
  attack: { label: 'Атака', kill: 'очко', in_play: 'в игре', blocked: 'блок', error: 'ошибка' },
  serve: { label: 'Подача', ace: 'эйс', out_of_system: 'выбитый приём', in_play: 'в игре', error: 'ошибка' },
  block: { label: 'Блок', point: 'очко', touch: 'касание', blockout: 'блокаут' },
  defense: { label: 'Защита', perfect: 'довёл до связки', in_play: 'просто поднял', error: 'не поднял' }
};

let events = loadJson(STORAGE_KEY, []);
let objectUrl = null;
let toastTimer = null;
let voiceHoldTimer = null;
let voiceHoldStarted = false;
let sessionRevision = 0;
let mediaRecorder = null;
let microphoneStream = null;
let recordingStartPending = false;
let videoMutedBeforeVoice = false;
let videoMuteChangedForVoice = false;

function loadJson(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
}

function pad(number, size = 2) { return String(number).padStart(size, '0'); }
function formatTime(seconds, decimal = false) {
  if (!Number.isFinite(seconds)) seconds = 0;
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const secs = Math.floor(seconds % 60);
  return `${pad(hours)}:${pad(minutes)}:${pad(secs)}${decimal ? `.${Math.floor((seconds % 1) * 10)}` : ''}`;
}

function percent(value, total) { return total ? `${Math.round(value / total * 100)}%` : '—'; }
function count(action, result) { return events.filter(e => e.action === action && (!result || e.result === result)).length; }

function save() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(events));
  localStorage.setItem(SETTINGS_KEY, JSON.stringify({ player: els.playerNumber.value, set: els.setNumber.value, pause: els.pauseAfterTag.checked, voiceOffset: els.voiceOffset.value }));
  els.saveState.textContent = 'Сохранено локально';
}

function saveSheetsSettings() {
  const details = {
    date: els.matchDate.value, competition: els.competition.value.trim(), opponent: els.opponent.value.trim(),
    sets: els.setsPlayed.value
  };
  if (matchSlug) localStorage.setItem(MATCH_DETAILS_KEY, JSON.stringify(details));
  localStorage.setItem(SHEETS_KEY, JSON.stringify({
    ...(matchSlug ? loadJson(SHEETS_KEY, {}) : details),
    endpoint: els.sheetsEndpoint.value.trim(), token: els.sheetsToken.value
  }));
}

function currentMatchId() {
  let id = localStorage.getItem(MATCH_ID_KEY);
  if (!id) { id = crypto.randomUUID(); localStorage.setItem(MATCH_ID_KEY, id); }
  return id;
}

async function sendToSheets() {
  const endpoint = els.sheetsEndpoint.value.trim();
  const token = els.sheetsToken.value;
  if (!events.length) return showToast('Сначала разметь хотя бы одно действие');
  if (events.some(e => e.player !== (Number(els.playerNumber.value) || 51))) {
    return showToast('Проверь номер игрока. В таблицу отправляются действия одного игрока.');
  }
  if (!endpoint || !token) return showToast('Добавь URL и ключ подключения');
  if (!els.matchDate.value || !els.opponent.value.trim()) return showToast('Укажи дату и соперника');
  saveSheetsSettings();
  els.sendToSheets.disabled = true;
  els.sendToSheets.textContent = 'Отправляю…';
  try {
    await fetch(endpoint, {
      method: 'POST', mode: 'no-cors', headers: { 'Content-Type': 'text/plain;charset=utf-8' },
      body: JSON.stringify({
        token, match: { id: currentMatchId(), date: els.matchDate.value, competition: els.competition.value.trim(),
          opponent: els.opponent.value.trim(), sets: Number(els.setsPlayed.value) || 1,
          player: Number(els.playerNumber.value) || 51 }, events
      })
    });
    els.sheetsHint.textContent = 'Браузер не видит ответ Google Sheets. Проверь матч на листах «Матчи» и «События».';
    showToast('Запрос отправлен, запись не подтверждена');
  } catch {
    els.sheetsHint.textContent = 'Не удалось отправить. Проверь URL веб-приложения и интернет.';
    showToast('Ошибка отправки в таблицу');
  } finally {
    els.sendToSheets.disabled = false;
    els.sendToSheets.textContent = 'Отправить матч в таблицу';
  }
}

function showToast(message) {
  els.toast.textContent = message;
  els.toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.remove('show'), 1200);
}

function seekBy(seconds) {
  if (video.readyState < 1 || !Number.isFinite(video.duration)) {
    showToast('Видео ещё загружается — секунду');
    return;
  }
  video.currentTime = Math.min(video.duration, Math.max(0, video.currentTime + seconds));
}

function eventContext() {
  return {
    player: Number(els.playerNumber.value) || 51, set: Number(els.setNumber.value),
    score: els.score.value.trim(), note: els.note.value.trim()
  };
}

function addEvent(action, result, meta = {}) {
  const event = {
    id: crypto.randomUUID(), ...(meta.context ?? eventContext()), action, result,
    timestamp: Number((meta.timestamp ?? video.currentTime).toFixed(2)),
    detail: meta.detail || null, rallyOutcome: meta.rallyOutcome || null,
    transcript: meta.transcript || null, source: meta.source || 'manual',
    createdAt: new Date().toISOString()
  };
  events.push(event);
  if (els.pauseAfterTag.checked && meta.source !== 'voice') video.pause();
  if (els.note.value.trim() === event.note) els.note.value = '';
  save();
  render();
  showToast(`${labels[action].label}: ${labels[action][result]}`);
}

function setVoiceState(state, title, text) {
  els.voiceBar.className = `voice-bar card ${state || ''}`;
  els.voiceTitle.textContent = title;
  els.voiceText.textContent = text;
}

async function startVoiceRecording() {
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    setVoiceState('', 'Запись голоса недоступна', 'Открой разметчик в Chrome, Safari или Яндекс Браузере');
    return;
  }
  const meta = {
    timestamp: Math.max(0, video.currentTime - (Number(els.voiceOffset.value) || 0)),
    context: eventContext(), revision: sessionRevision
  };
  recordingStartPending = true;
  try {
    microphoneStream ||= await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }
    });
    if (!voiceHoldStarted) {
      releaseMicrophone();
      return;
    }
    const audioChunks = [];
    const preferredType = ['audio/webm;codecs=opus', 'audio/mp4'].find(type => MediaRecorder.isTypeSupported(type)) || '';
    mediaRecorder = new MediaRecorder(microphoneStream, preferredType ? { mimeType: preferredType } : undefined);
    mediaRecorder.ondataavailable = event => { if (event.data.size) audioChunks.push(event.data); };
    videoMutedBeforeVoice = video.muted;
    video.muted = true;
    videoMuteChangedForVoice = true;
    const mimeType = mediaRecorder.mimeType || 'audio/webm';
    mediaRecorder.onstop = () => {
      video.muted = videoMutedBeforeVoice;
      videoMuteChangedForVoice = false;
      sendVoiceAudio(new Blob(audioChunks, { type: mimeType }), meta);
    };
    mediaRecorder.start();
    setVoiceState('listening', 'Слушаю…', 'Говори, пока удерживаешь пробел');
  } catch (error) {
    if (videoMuteChangedForVoice) video.muted = videoMutedBeforeVoice;
    videoMuteChangedForVoice = false;
    const message = error.name === 'NotAllowedError' ? 'Разреши доступ к микрофону' : error.message;
    setVoiceState('', 'Голосовая отметка не записана', message);
  } finally {
    recordingStartPending = false;
  }
}

function stopVoiceRecording() {
  if (mediaRecorder?.state === 'recording') mediaRecorder.stop();
  else if (!recordingStartPending) setVoiceState('', 'Ничего не записалось', 'Зажми пробел чуть дольше и говори');
}

function releaseMicrophone() {
  microphoneStream?.getTracks().forEach(track => track.stop());
  microphoneStream = null;
}

function cancelVoice() {
  clearTimeout(voiceHoldTimer);
  voiceHoldTimer = null;
  voiceHoldStarted = false;
  if (mediaRecorder?.state === 'recording') {
    mediaRecorder.onstop = null;
    mediaRecorder.stop();
    if (videoMuteChangedForVoice) video.muted = videoMutedBeforeVoice;
    videoMuteChangedForVoice = false;
    setVoiceState('', 'Запись отменена', 'Удерживай пробел в окне разметки');
  }
  releaseMicrophone();
}

window.addEventListener('blur', cancelVoice);
window.addEventListener('pagehide', cancelVoice);

async function sendVoiceAudio(blob, meta) {
  if (blob.size < 500) return setVoiceState('', 'Запись слишком короткая', 'Зажми пробел и произнеси действие');
  setVoiceState('processing', 'Распознаю и разбираю…', 'Отправляю короткую запись в Groq');
  try {
    const response = await fetch('/api/transcribe-voice', { method: 'POST', headers: { 'Content-Type': blob.type }, body: blob });
    const data = await response.json();
    if (!response.ok || !data.ok) throw new Error(data.error || 'Не удалось разобрать команду');
    if (meta.revision !== sessionRevision) throw new Error('Разметка уже заменена или очищена');
    const transcript = data.transcript;
    const parsed = data.event;
    if (!validResult(parsed.action, parsed.result)) {
      throw new Error(`Не понял «${transcript}». Ответ модели: ${parsed.action || 'нет действия'} / ${parsed.result || 'нет результата'}`);
    }
    addEvent(parsed.action, parsed.result, {
      timestamp: meta.timestamp, context: meta.context,
      detail: parsed.detail, rallyOutcome: parsed.rallyOutcome, transcript, source: 'voice'
    });
    const outcome = parsed.rallyOutcome === 'won' ? ' · выиграли' : parsed.rallyOutcome === 'lost' ? ' · проиграли' : '';
    setVoiceState('success', `${labels[parsed.action].label}: ${labels[parsed.action][parsed.result]}${outcome}`, `«${transcript}»`);
    setTimeout(() => setVoiceState('', 'Удерживай пробел и говори', 'Например: «атака, забил, выиграли»'), 1800);
  } catch (error) {
    setVoiceState('', 'Команда не добавлена', error.message);
  }
}

function removeEvent(id) {
  events = events.filter(event => event.id !== id);
  save(); render();
}

function undo() {
  if (!events.length) return;
  const removed = events.pop();
  save(); render();
  showToast(`Отменено: ${labels[removed.action].label.toLowerCase()}`);
}

function render() {
  els.playerLabel.textContent = els.playerNumber.value || '51';
  const receptionTotal = count('reception');
  const perfect = count('reception', 'perfect');
  const positive = count('reception', 'positive');
  const attackTotal = count('attack');
  const kills = count('attack', 'kill');
  const attackErrors = count('attack', 'error') + count('attack', 'blocked');
  const serveTotal = count('serve');
  const aces = count('serve', 'ace');
  const outOfSystem = count('serve', 'out_of_system');
  const serveErrors = count('serve', 'error');
  const blockPoints = count('block', 'point');
  const defenseTotal = count('defense');
  const perfectDefense = count('defense', 'perfect');
  const playableDefense = count('defense', 'in_play');

  els.totalPoints.textContent = kills + aces + blockPoints;
  els.positiveReception.textContent = percent(perfect + positive, receptionTotal);
  els.positiveReceptionDetail.textContent = `${perfect + positive} из ${receptionTotal}`;
  els.perfectReception.textContent = percent(perfect, receptionTotal);
  els.perfectReceptionDetail.textContent = `${perfect} из ${receptionTotal}`;
  els.attackRate.textContent = percent(kills, attackTotal);
  els.attackRateDetail.textContent = `${kills} из ${attackTotal}`;
  els.attackEfficiency.textContent = attackTotal ? `${Math.round((kills - attackErrors) / attackTotal * 100)}%` : '—';
  els.attackEfficiencyDetail.textContent = `${kills} − ${attackErrors} / ${attackTotal}`;
  els.servePressure.textContent = percent(aces + outOfSystem, serveTotal);
  els.servePressureDetail.textContent = `${aces + outOfSystem} из ${serveTotal} · эйсы + выбитые`;
  els.serveErrors.textContent = serveErrors;
  els.serveErrorsDetail.textContent = `${serveTotal} подач`;
  els.defenseRate.textContent = percent(perfectDefense + playableDefense, defenseTotal);
  els.defenseRateDetail.textContent = `${perfectDefense + playableDefense} из ${defenseTotal}`;
  els.perfectDefense.textContent = percent(perfectDefense, defenseTotal);
  els.perfectDefenseDetail.textContent = `${perfectDefense} из ${defenseTotal}`;
  els.eventCount.textContent = events.length;
  els.undoButton.disabled = !events.length;

  if (!events.length) {
    els.eventLog.innerHTML = '<div class="empty-log">Первая отметка появится здесь.<br>Запусти видео и нажми кнопку действия.</div>';
    return;
  }

  els.eventLog.innerHTML = [...events].reverse().map(event => `
    <div class="event" data-id="${event.id}">
      <button class="event-time ghost" data-jump="${event.timestamp}" title="Перейти к моменту">${formatTime(event.timestamp)}</button>
      <div class="event-main"><b>${labels[event.action].label} · ${labels[event.action][event.result]}${event.detail === 'blockout' ? ' · от блока в аут' : ''}</b><small>Сет ${event.set}${event.rallyOutcome === 'won' ? ' · розыгрыш выигран' : event.rallyOutcome === 'lost' ? ' · розыгрыш проигран' : ''}${event.score ? ` · ${escapeHtml(event.score)}` : ''}${event.note ? ` · ${escapeHtml(event.note)}` : ''}</small></div>
      <button class="delete-event" data-delete="${event.id}" title="Удалить">×</button>
    </div>`).join('');
}

function escapeHtml(value) {
  return String(value).replace(/[&<>'"]/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[char]));
}

function csvCell(value) {
  const text = String(value ?? '');
  return /[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

function download(name, content, type) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url; link.download = name; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportCsv() {
  const header = ['timestamp','seconds','set','score','player','action','result','detail','rally_outcome','source','transcript','note'];
  const rows = events.map(e => [formatTime(e.timestamp, true), e.timestamp, e.set, e.score, e.player, e.action, e.result, e.detail, e.rallyOutcome, e.source, e.transcript, e.note]);
  download(`volleyball-${els.playerNumber.value || 51}-events.csv`, '\ufeff' + [header, ...rows].map(row => row.map(csvCell).join(',')).join('\n'), 'text/csv;charset=utf-8');
}

function validResult(action, result) {
  return typeof action === 'string' && Object.hasOwn(labels, action) &&
    typeof result === 'string' && result !== 'label' && Object.hasOwn(labels[action], result);
}

function validBackup(data) {
  if (!Array.isArray(data?.events) || !data.events.length) return false;
  const ids = new Set();
  for (const row of data.events) {
    if (!row || typeof row.id !== 'string' || !/^[a-zA-Z0-9_-]+$/.test(row.id) || ids.has(row.id) ||
        !validResult(row.action, row.result) || !Number.isFinite(row.timestamp) || row.timestamp < 0 ||
        [row.note, row.score].some(text => text != null && typeof text !== 'string') ||
        !Number.isInteger(row.set) || row.set < 1 || row.set > 5 ||
        !Number.isInteger(row.player) || row.player < 0 || row.player > 999) return false;
    ids.add(row.id);
  }
  return true;
}

document.querySelectorAll('[data-action]').forEach(button => button.addEventListener('click', () => addEvent(button.dataset.action, button.dataset.result)));
document.querySelectorAll('[data-seek]').forEach(button => button.addEventListener('click', () => seekBy(Number(button.dataset.seek))));

els.playButton.addEventListener('click', () => video.paused ? video.play() : video.pause());
video.addEventListener('play', () => els.playButton.textContent = 'Ⅱ Пауза');
video.addEventListener('pause', () => els.playButton.textContent = '▶ Смотреть');
els.videoToggle.addEventListener('click', () => video.paused ? video.play() : video.pause());
video.addEventListener('timeupdate', () => els.timecode.textContent = formatTime(video.currentTime, true));
video.addEventListener('error', () => { els.videoEmpty.hidden = false; });
video.addEventListener('loadedmetadata', () => { els.videoEmpty.hidden = true; });

function loadVideoFile(file) {
  if (!file || !file.type.startsWith('video/')) return showToast('Перетащи видеофайл');
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file);
  video.src = objectUrl;
  video.load();
  els.videoEmpty.hidden = true;
  showToast(`Видео загружено: ${file.name}`);
}

function loadVideoFromQuery() {
  const videoPath = pageParams.get('video');
  if (!videoPath) return;
  const source = new URL(videoPath, location.href);
  if (source.origin !== location.origin) return showToast('Разрешены только локальные видео проекта');
  video.src = source.href;
  video.load();
  els.videoEmpty.hidden = true;
}

function applyQueryMetadata() {
  if (pageParams.has('date')) els.matchDate.value = pageParams.get('date');
  if (pageParams.has('competition')) els.competition.value = pageParams.get('competition');
  if (pageParams.has('opponent')) els.opponent.value = pageParams.get('opponent');
  if (pageParams.has('sets')) els.setsPlayed.value = pageParams.get('sets');
}

els.videoFile.addEventListener('change', event => {
  loadVideoFile(event.target.files[0]);
  event.target.value = '';
});
els.pickVideoButton.addEventListener('click', event => { event.stopPropagation(); els.videoFile.click(); });
const videoShell = document.querySelector('.video-shell');
['dragenter', 'dragover'].forEach(type => videoShell.addEventListener(type, event => {
  event.preventDefault();
  videoShell.classList.add('dragging');
}));
['dragleave', 'drop'].forEach(type => videoShell.addEventListener(type, event => {
  event.preventDefault();
  videoShell.classList.remove('dragging');
}));
videoShell.addEventListener('drop', event => loadVideoFile(event.dataTransfer.files[0]));

document.querySelectorAll('[data-tag-tab]').forEach(tab => tab.addEventListener('click', () => {
  document.querySelectorAll('[data-tag-tab]').forEach(item => item.classList.toggle('active', item === tab));
  document.querySelectorAll('.tag-group').forEach(group => { group.hidden = !group.classList.contains(tab.dataset.tagTab); });
}));

els.eventLog.addEventListener('click', event => {
  const jump = event.target.closest('[data-jump]');
  const del = event.target.closest('[data-delete]');
  if (jump) { video.currentTime = Number(jump.dataset.jump); video.pause(); }
  if (del) removeEvent(del.dataset.delete);
});

els.undoButton.addEventListener('click', undo);
els.exportCsv.addEventListener('click', exportCsv);
els.sendToSheets.addEventListener('click', sendToSheets);
els.exportJson.addEventListener('click', () => download(`volleyball-${els.playerNumber.value || 51}-backup.json`, JSON.stringify({
  version: 1, player: Number(els.playerNumber.value) || 51, matchId: localStorage.getItem(MATCH_ID_KEY),
  exportedAt: new Date().toISOString(), events
}, null, 2), 'application/json'));
els.importJson.addEventListener('change', async event => {
  const file = event.target.files[0]; if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    if (!validBackup(data)) return showToast('В копии нет событий или есть ошибки. Разметка сохранена.');
    const activeId = localStorage.getItem(MATCH_ID_KEY);
    const backupId = data.matchId ?? data.match_id;
    const detach = Boolean(activeId || backupId) && activeId !== backupId;
    const message = [
      `Загрузить событий из копии: ${data.events.length}?`,
      events.length && `Текущая разметка (${events.length}) будет заменена. Сначала сохрани её в JSON.`,
      detach && 'Привязка к Google Sheets не совпадает. Следующая отправка создаст отдельный матч.'
    ].filter(Boolean).join('\n');
    if ((events.length || detach) && !confirm(message)) return;
    // Commit the validated list before changing the live session or its Sheets ID.
    localStorage.setItem(STORAGE_KEY, JSON.stringify(data.events));
    if (detach) localStorage.removeItem(MATCH_ID_KEY);
    sessionRevision++;
    events = data.events;
    render(); showToast(`Загружено событий: ${events.length}`);
  } catch { showToast('Не удалось загрузить копию JSON'); }
  finally { event.target.value = ''; }
});
els.clearAll.addEventListener('click', () => {
  if (!events.length || !confirm(`Удалить все события (${events.length})? Сначала можно скачать резервную копию JSON.`)) return;
  sessionRevision++;
  events = []; localStorage.removeItem(MATCH_ID_KEY); save(); render(); showToast('Разметка очищена · начат новый матч');
});
[els.playerNumber, els.setNumber, els.pauseAfterTag, els.voiceOffset].forEach(el => el.addEventListener('change', () => { save(); render(); }));
[els.matchDate, els.competition, els.opponent, els.setsPlayed, els.sheetsEndpoint, els.sheetsToken]
  .forEach(el => el.addEventListener('change', saveSheetsSettings));

document.addEventListener('keydown', event => {
  const typing = ['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName);
  if (typing) return;
  if (event.metaKey || event.ctrlKey || event.altKey) {
    if ((event.metaKey || event.ctrlKey) && !event.shiftKey && !event.altKey && event.code === 'KeyZ') {
      event.preventDefault(); if (!event.repeat) undo();
    }
    return;
  }
  if (event.code === 'Space') {
    event.preventDefault();
    if (event.repeat || voiceHoldTimer || voiceHoldStarted || recordingStartPending) return;
    voiceHoldTimer = setTimeout(() => {
      voiceHoldTimer = null; voiceHoldStarted = true;
      startVoiceRecording();
    }, 180);
    return;
  }
  if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') { event.preventDefault(); seekBy(event.key === 'ArrowLeft' ? -5 : 5); return; }
  if (event.repeat || !/^Key[A-Z]$/.test(event.code)) return;
  const button = document.querySelector(`[data-key="${event.code.slice(3)}"]`);
  if (button) { event.preventDefault(); button.click(); button.classList.add('flash'); setTimeout(() => button.classList.remove('flash'), 150); }
});

document.addEventListener('keyup', event => {
  if (event.code !== 'Space' || (!voiceHoldTimer && !voiceHoldStarted)) return;
  event.preventDefault();
  if (voiceHoldTimer) {
    clearTimeout(voiceHoldTimer); voiceHoldTimer = null;
    video.paused ? video.play() : video.pause();
    return;
  }
  if (voiceHoldStarted) {
    voiceHoldStarted = false;
    stopVoiceRecording();
  }
});

window.addEventListener('keydown', event => {
  if (event.code === 'Space' && !['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName)) event.preventDefault();
}, { passive: false });

const settings = loadJson(SETTINGS_KEY, {});
if (settings.player) els.playerNumber.value = settings.player;
if (settings.set) els.setNumber.value = settings.set;
if (typeof settings.pause === 'boolean') els.pauseAfterTag.checked = settings.pause;
if (settings.voiceOffset != null) els.voiceOffset.value = settings.voiceOffset;
const sheetsSettings = loadJson(SHEETS_KEY, {});
const matchDetails = loadJson(MATCH_DETAILS_KEY, {});
const localConfig = window.VOLLEYTAG_CONFIG || {};
function restoreMatchDetails() {
  els.matchDate.value = matchDetails.date || new Date().toISOString().slice(0, 10);
  els.competition.value = matchDetails.competition || '';
  els.opponent.value = matchDetails.opponent || '';
  els.setsPlayed.value = matchDetails.sets || 3;
  applyQueryMetadata();
}
restoreMatchDetails();
els.sheetsEndpoint.value = sheetsSettings.endpoint || localConfig.endpoint || '';
els.sheetsToken.value = sheetsSettings.token || localConfig.token || '';
if (matchSlug !== legacySlug && !localStorage.getItem(STORAGE_KEY) &&
    localStorage.getItem('volleytag-51-events-v2' + (legacySlug ? ':' + legacySlug : ''))) {
  els.sheetsHint.textContent = `Старая версия могла объединить несколько матчей. Проверь прежнюю разметку ${legacySlug ? 'с ?match=' + legacySlug : 'без параметра match'} и перенеси её через JSON.`;
}
render();
// Legacy local configuration can preload a default match on DOMContentLoaded.
// Restore the explicit session after that callback, before loading suggestions.
window.addEventListener('DOMContentLoaded', () => {
  if (matchSlug) {
    restoreMatchDetails();
    if (!pageParams.has('video') && video.src && !objectUrl) {
      video.removeAttribute('src');
      video.load();
      els.videoEmpty.hidden = false;
    }
  }
  if (!objectUrl) loadVideoFromQuery();
});
window.addEventListener('pageshow', () => {
  applyQueryMetadata();
  if (!video.src) loadVideoFromQuery();
});
