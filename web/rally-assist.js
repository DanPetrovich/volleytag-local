// Optional local suggestions. Never tag a point or skip any part of the recording.
(async function () {
  const params = new URLSearchParams(location.search);
  if (!params.has('assist')) return;
  if (document.readyState === 'loading') {
    await new Promise(resolve => window.addEventListener('DOMContentLoaded', resolve, {once: true}));
  }
  const panel = document.querySelector('#assist');
  const video = document.querySelector('#video');
  const prev = panel.querySelector('#assistPrev');
  const next = panel.querySelector('#assistNext');
  const speed = panel.querySelector('#assistSpeed');
  const rail = panel.querySelector('#assistRail');
  const title = panel.querySelector('#assistTitle');
  const info = panel.querySelector('#assistInfo');

  function local(path) {
    const url = new URL(path, location.href);
    if (url.origin !== location.origin || !url.pathname.startsWith('/vision/runs/')) {
      throw new Error('Ожидается локальный файл в папке vision/runs.');
    }
    return url.href;
  }

  try {
    const response = await fetch(local(params.get('assist')), {cache: 'no-store', redirect: 'error'});
    if (!response.ok) throw new Error('Нет файла подсказок.');
    const data = await response.json();
    const {start_s: start, end_s: end, windows} = data;
    if (data.kind !== 'volleytag.rally-assist.v1' || !params.get('match') ||
        !Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start ||
        !Array.isArray(windows) || windows.some(({start_s: a, end_s: b}, i) =>
          !Number.isFinite(a) || !Number.isFinite(b) || a < start || b > end || a >= b ||
          (i && a < windows[i - 1].end_s))) {
      throw new Error('Проверь формат подсказок и идентификатор матча.');
    }
    const source = local('/' + data.video.split('/').map(encodeURIComponent).join('/'));
    if (video.src && video.src !== source) throw new Error('Подсказки относятся к другому видео.');
    if (!video.src) video.src = source;
    if (!windows.length) throw new Error('Модель не нашла фрагментов. Доступен полный просмотр.');

    const clock = t => Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2, '0');
    const percent = seconds => (100 * seconds / (end - start)) + '%';
    const jump = index => { if (index >= 0) video.currentTime = windows[index].start_s; };
    const markers = windows.map(({start_s: a, end_s: b}, index) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.style.left = percent(a - start);
      button.style.width = percent(b - a);
      button.title = 'Фрагмент ' + (index + 1) + ' · ' + clock(a) + '–' + clock(b);
      button.setAttribute('aria-label', button.title);
      button.onclick = () => jump(index);
      rail.append(button);
      return button;
    });
    const cursor = document.createElement('i');
    rail.append(cursor);
    info.textContent = clock(start) + '–' + clock(end) + ' · Возможны пропуски. Ускорение меняет скорость между отметками, видео идёт целиком.';

    let auto = false, previousRate = 1, active = -1;
    function setAuto(enabled) {
      if (enabled) previousRate = video.playbackRate;
      auto = enabled;
      speed.setAttribute('aria-pressed', String(auto));
      if (!auto) video.playbackRate = previousRate;
    }
    function refresh() {
      if (video.src !== source || video.readyState < 1 || video.duration + .5 < end) {
        if (auto) setAuto(false);
        panel.hidden = true;
        return;
      }
      panel.hidden = false;
      const t = video.currentTime;
      const inside = t >= start && t < end;
      cursor.hidden = !inside;
      cursor.style.left = percent(t - start);
      const current = windows.findIndex(w => t >= w.start_s && t < w.end_s);
      if (active !== current) {
        if (active >= 0) markers[active].removeAttribute('aria-current');
        if (current >= 0) markers[current].setAttribute('aria-current', 'true');
        active = current;
      }
      title.textContent = current < 0 ? 'Фрагменты игры · ' + windows.length :
        'Фрагмент ' + (current + 1) + ' из ' + windows.length;
      const right = windows.findIndex(w => w.start_s > t + .05);
      const left = current >= 0 ? current - 1 : windows.findLastIndex(w => w.start_s < t);
      next.disabled = right < 0;
      prev.disabled = left < 0;
      next.onclick = () => jump(right);
      prev.onclick = () => jump(left);
      if (auto) {
        const rate = inside ? (current >= 0 ? 1 : 2.5) : previousRate;
        if (video.playbackRate !== rate) video.playbackRate = rate;
      }
    }
    speed.onclick = () => { setAuto(!auto); refresh(); };
    for (const event of ['timeupdate', 'seeking', 'loadedmetadata', 'emptied', 'play']) {
      video.addEventListener(event, refresh);
    }
    function startReview() {
      if (video.src === source && !video.currentTime && video.duration >= end) video.currentTime = start;
      refresh();
    }
    if (video.readyState >= 1) startReview();
    else video.addEventListener('loadedmetadata', startReview, {once: true});
  } catch (error) {
    panel.textContent = 'Подсказки отключены. ' + error.message;
    panel.hidden = false;
  }
})();
