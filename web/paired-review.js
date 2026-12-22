"use strict";

const PairReview = ((Scouting) => {
  const attention = r => r.flags.some(f => ["contact", "check", "boundary", "gap"].includes(f));
  const sources = r => [...(r.a?.events || []), ...(r.b?.events || [])];
  const winners = {team:"Забил партнёр", player:"Очко №51", opponent:"Очко соперника",
    unknown:"Автор неясен", error:"Ошибка соперника"};
  const winnerKey = r => r.id + ".winner";
  function priority(r) {
    const views = [r.a?.events || [], r.b?.events || []];
    if (r.journal) views.push(r.journal);
    // Include both the raw predictions and the versions counted in statistics.
    const outcomes = new Set();
    for (const events of views) {
      if (events.some(e => Scouting.isPoint({action:e.action,result:e.result}))) outcomes.add("point");
      const counted = events.filter(e => e.status !== "check");
      outcomes.add(counted.some(Scouting.isPoint) ? "point" : counted.length ? "touch" : "none");
      if (events.length && !counted.length) outcomes.add("touch");
    }
    return outcomes.size > 1;
  }
  const filters = {
    priority: ["Участие и очки", priority],
    gaps: ["Скачки счёта", r => r.recovered || r.flags.includes("gap")],
    zoom: ["Нашлись при повторе", r => r.slots.some(s => s.zoom)],
    missing: ["Только в журнале", r => !!r.journal?.length && !sources(r).length],
    extra: ["Только у ИИ", r => r.journal?.length === 0 && !!sources(r).length],
    uncertain: ["Могли пропустить", r => attention(r) && !sources(r).length],
    contact: ["Касания", attention],
    grade: ["Оценки", r => r.flags.includes("grade")],
    review: ["Вся проверка", r => !!r.flags.length],
    selected: ["С участием", r => !!sources(r).length],
    play: ["Без одиночных подач", r => sources(r).some(e => e.action !== "serve")],
    points: ["Возможные очки", r => sources(r).some(e => Scouting.isPoint({action:e.action,result:e.result}))],
    journal: ["ИИ 1 и журнал", r => r.different],
    all: ["Все", () => true]
  };
  function valid(s, value) {
    if (["none", "unsure"].includes(value)) return true;
    if (["a", "b", "h"].includes(value)) return !!s[value]?.result;
    if (typeof value !== "string") return false;
    const parts = value.split("/");
    return parts.length === 2 && Object.hasOwn(Scouting.results, parts[0]) &&
      Object.hasOwn(Scouting.results[parts[0]], parts[1]);
  }
  function parse(data, saved) {
    if (saved === null) return {};
    if (saved?.kind !== "volleytag.paired-decisions" || saved.schema_version !== 1 ||
        saved.lock !== data.lock || !saved.answers || typeof saved.answers !== "object" || Array.isArray(saved.answers))
      throw Error("Другая версия файла решений.");
    const slots = new Map(data.rows.flatMap(r => r.slots.map(s => [s.id, s])));
    const outcomes = new Set(data.rows.map(winnerKey));
    for (const [k,v] of Object.entries(saved.answers)) {
      if (outcomes.has(k) && typeof v === "string" && Object.hasOwn(winners,v)) continue;
      if (!slots.has(k) || !valid(slots.get(k),v)) throw Error("Повреждённое решение " + k);
    }
    return saved.answers;
  }
  function chosen(s, answers) {
    const v = answers[s.id];
    if (!v) return s.a?.status === "likely" ? s.a : null;
    if (v === "none" || v === "unsure") return null;
    if (v.includes("/")) {
      const [action,result] = v.split("/");
      return {action,result};
    }
    return {...s[v], status:"likely", grade_status:"likely"};
  }
  const done = (r, answers) => r.slots.every(s => !!answers[s.id]) &&
    (!r.flags.includes("winner") || !!answers[winnerKey(r)]);
  return {filters, parse, chosen, done, valid, winnerKey, winners};
})(typeof module !== "undefined" ? require("./scouting.js") : Scouting);

if (typeof module !== "undefined") module.exports = PairReview;
else startPairedReview();

function startPairedReview() {
  const $ = id => document.getElementById(id);
  const data = JSON.parse($("data").textContent);
  const video = document.querySelector("video");
  const {filters, chosen, done, winners, winnerKey} = PairReview;
  const labels = {a:"ИИ 1", b:"ИИ 2", h:"Журнал"};
  const reasons = {contact:"Состав действий", check:"Нужен повтор", boundary:"Границы или счёт",
    gap:"Скачок счёта перед подачей", grade:"Разная оценка", winner:"Кто выиграл очко"};
  const describe = e => e ? Scouting.names[e.action] + " · " +
    (Scouting.results[e.action]?.[e.result] || "без оценки") +
    (e.grade_status === "check" && e.result ? " (оценка?)" : "") : "Нет отметки";
  const el = (tag, text, cls = "") => {
    const n = document.createElement(tag);
    n.className = cls;
    n.textContent = text;
    return n;
  };
  const button = (text, fn, active) => {
    const b = el("button",text);
    b.onclick = fn;
    if (active !== undefined) b.setAttribute("aria-pressed", String(active));
    return b;
  };
  const stamp = t => Math.floor(t/60) + ":" + String(Math.floor(t%60)).padStart(2,"0");
  const precise = t => stamp(t) + "," + Math.floor(t*10+1e-6)%10;
  const score = r => r.before.join("–") + " → " + r.after.join("–");
  const ratio = (x,n) => n ? (100*x/n).toFixed(1).replace(".",",") + "%" : "—";
  const number = r => r.id.slice(1);
  const sets = [...new Set(data.rows.map(r => r.set))];
  const scope = () => data.rows.filter(r => !Number($("set").value) ||
    r.set === Number($("set").value));
  const joint = !!data.summary.journal;
  if (data.summary.agreement) {
    $("audit").hidden = false;
    const report = data.summary;
    const table = $("evidenceTable");
    const metric = (label,fn) => {
      const tr = el("tr","");
      tr.append(el("td",label), ...["a","b"].map(k => el("td",fn(report.agreement[k],report[k]))));
      table.append(tr);
    };
    const head = el("tr","");
    head.append(...["Весь матч","ИИ 1","ИИ 2"].map(label => el("th",label)));
    table.append(head);
    metric(report.unassigned ? "Нашли среди привязанных к видео" : "Нашли из отмеченных розыгрышей",(_,s) => s.shared + " / " + report.journal.rallies);
    metric("Сверх журнала",(_,s) => s.rallies - s.shared);
    metric("Касания",s => s.events);
    metric("Совпали по времени ±2 с",s => s.strict + " / " + s.marked);
    metric("Совпали по типу среди пар",s => s.same_type + " / " + s.pairs);
    metric("Совпали тип и оценка",s => s.same_grade + " / " + s.pairs);
    metric("Совпали личные очки по действиям",s => s.same_points + " / " + s.marked_points);
    $("coverage").textContent = report.unassigned ?
      "Охват матча неполный. Вне найденных розыгрышей осталось касаний из журнала — " +
      report.unassigned + " (" + data.outside.map(e => precise(e.time_s)).join(", ") + ")." :
      "Вместе нашли " + report.union.shared + " из " + report.journal.rallies +
      " отмеченных розыгрышей. Ещё " + (report.union.rallies-report.union.shared) + " появились только у ИИ.";
  }
  let filter, list, current, focus, left, right, answers = {};
  let saving = false, ready = false, repeat = false, autoplay = false;
  let started = null, elapsed = 0, timer;
  const measured = () => elapsed + (started === null ? 0 : (performance.now()-started)/1000);
  const displayTime = () => {
    $("watch").textContent = (started === null ? "Засечь время" : "Пауза") + " · " + stamp(measured());
  };
  $("watch").onclick = () => {
    if (started === null) {
      started = performance.now();
      timer = setInterval(displayTime,500);
    } else {
      elapsed = measured();
      started = null;
      clearInterval(timer);
    }
    displayTime();
  };
  document.onvisibilitychange = () => {
    if (document.hidden && started !== null) $("watch").click();
  };
  const error = message => { $("error").textContent = message; };
  const pageStats = rows => {
    const active = r => r.slots.map(s => chosen(s,answers)).filter(Boolean);
    const events = rows.flatMap(active);
    const m = Scouting.stats(events);
    const cards = $("numbers");
    cards.replaceChildren();
    function card(name, value, sub) {
      const c = el("div", "", "card");
      c.append(el("small",name),el("strong",String(value)),el("small",sub));
      cards.append(c);
    }
    card("Участие", rows.filter(r => active(r).length).length + " из " + rows.length,
      "Касания · " + events.length);
    card("Личные очки",m.points,"Атака " + m.attack.kills + " · блок " + m.block.point + " · эйсы " + m.serve.ace);
    card("Реализация атаки",ratio(m.attack.kills,m.attack.total),
      m.attack.kills + " из " + m.attack.total + (m.attack.pending ?
        " · уточнить " + m.attack.pending : " · КПД " + ratio(m.attack.kills-m.attack.losses,m.attack.total)));
    const graded = m.reception.total-m.reception.pending;
    card("Приём # и +",ratio(m.reception.positive,graded),
      m.reception.positive + " из " + graded + " · с выбором " + m.reception.options +
      (m.reception.pending ? " · уточнить " + m.reception.pending : ""));
    const compare = $("compare");
    compare.replaceChildren();
    const columns = ["a","b",...(joint ? ["h"] : [])].map(k => rows.flatMap(r =>
      (k === "h" ? r.journal : r[k]?.events || []).filter(e => e.status !== "check")));
    columns.push(events);
    function line(tag, values) {
      const tr = el("tr","");
      for (const s of values) tr.append(el(tag,s));
      compare.append(tr);
    }
    line("th",["Показатель","ИИ 1","ИИ 2",...(joint ? ["Журнал"] : []),"С решениями"]);
    line("td",["Касания",...columns.map(col => col.length)]);
    const scores = columns.map(col => Scouting.metrics(col));
    scores[0].forEach(([name],i) => line("td",[name,...scores.map(c => c[i][1])]));
    const unsure = rows.flatMap(r => r.slots).filter(s => answers[s.id] === "unsure").length;
    const pending = events.filter(e => e.grade_status === "check").length;
    const conflicts = rows.filter(r => {
      const pts = active(r).filter(Scouting.isPoint).length;
      const src = r.a || r.b;
      const owner = answers[winnerKey(r)];
      return pts > 1 || (pts && src.after[0] === src.before[0]) ||
        (owner && owner !== "unknown" && (owner === "player") !== !!pts);
    });
    $("warning").textContent = [
      data.summary.unassigned ? "Не привязано отметок журнала по матчу · " + data.summary.unassigned : "",
      unsure ? "Не различить · " + unsure : "",
      pending ? "Учтены действия без подтверждённой оценки · " + pending : "",
      conflicts.length ? "Проверь личные очки в №" + conflicts.map(number).join(", ") : ""
    ].filter(Boolean).join(" · ");
    $("info").textContent = "Учтены уверенные действия. Сохранено решений по матчу · " +
      Object.keys(answers).length + ". " + (joint ? "Сравнение с журналом добавлено после фиксации обеих версий." : "");
  };

  let savedTime = 0;
  async function load() {
    const res = await fetch("answers.json", {cache:"no-store"});
    if (res.status === 404) return {};
    if (!res.ok) throw Error("Нет доступа к файлу решений.");
    const body = await res.json();
    const values = PairReview.parse(data,body);
    if (Number.isFinite(body.review_seconds) && body.review_seconds >= 0)
      savedTime = body.review_seconds;
    return values;
  }
  async function save(s,value) {
    if (saving || !ready || (value && !(s.owner ? Object.hasOwn(winners,value) : PairReview.valid(s,value)))) return;
    saving = true;
    $("status").textContent = "Сохраняю…";
    error("");
    function disable() {
      for (const n of $("slots").querySelectorAll("select")) n.disabled = true;
    }
    disable();
    async function persist() {
      const fresh = await load();
      if (fresh[s.id] !== answers[s.id]) {
        answers = fresh;
        throw Error("В другой вкладке решение изменилось. Проверь новый вариант.");
      }
      if (value) fresh[s.id] = value;
      else delete fresh[s.id];
      const body = {kind:"volleytag.paired-decisions",schema_version:1,lock:data.lock,
        auditPath:data.target,answers:fresh};
      const seconds = Math.max(savedTime,Math.round(measured()));
      if (seconds) body.review_seconds = seconds;
      const response = await fetch("/api/save-dataset-audit", {
        method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)
      });
      const reply = await response.json();
      if (!response.ok || !reply.ok || reply.path !== data.target) throw Error("Сервер отклонил запись.");
      const readback = await load();
      if (JSON.stringify(readback) !== JSON.stringify(fresh)) throw Error("Не удалось проверить сохранение.");
      answers = readback;
    }
    try {
      if (navigator.locks) await navigator.locks.request(data.target,persist);
      else await persist();
      $("status").textContent = value ? "Сохранено и проверено" : "Решение снято";
    } catch (e) {
      $("status").textContent = "Проверь сохранение";
      error(e.message);
    } finally {
      saving = false;
      refresh();
    }
  }

  function tick() {
    const t = video.currentTime;
    $("seek").value = t;
    $("clock").textContent = precise(t);
    const pin = $("pin");
    const mark = [focus,...current.slots.map(s => s.a || s.b)].find(e =>
      Number.isFinite(e?.x) && Math.abs(t-e.time_s) < .28);
    pin.hidden = !mark;
    if (!pin.hidden) {
      pin.style.left = 100*mark.x/1920 + "%";
      pin.style.top = 100*mark.y/1080 + "%";
    }
  }
  function play() {
    video.play().catch(e => { if (e.name !== "AbortError") error("Нажми ▶ для воспроизведения."); });
  }
  function seek(t, run=false) {
    video.pause();
    video.currentTime = Math.max(left,Math.min(right,t));
    tick();
    if (run) play();
  }
  function preview(e) {
    focus = e;
    if (e.time_s > right || e.time_s < left) {
      left = Math.min(e.time_s,left);
      right = Math.max(e.time_s+1,right);
      $("seek").min = left;
      $("seek").max = right;
    }
    seek(e.time_s);
    Scouting.showGuide($("guide"), [e]);
  }
  function renderSlots() {
    const slots = $("slots"), notes = $("evidence");
    slots.replaceChildren();
    notes.replaceChildren();
    for (const k of ["a","b"]) {
      const r = current[k];
      if (!r) continue;
      notes.append(el("p",labels[k] + " · " + score(r) + " · " + winners[r.scorer],"ice"),el("p",r.note || ""));
      for (const e of r.events) notes.append(el("p",precise(e.time_s) + " · " + e.note));
    }
    if (current.replay) {
      notes.append(el("p","Повтор на крупных кадрах","ice"),el("p",current.replay));
    }
    for (const [i,s] of current.slots.entries()) {
      const box = el("article","");
      const active = chosen(s,answers);
      const val = answers[s.id];
      const why = val === "unsure" ? "Не различить" : active ? describe(active) : "Без касания";
      box.append(el("b",(current.slots.length > 1 ? i+1 + ". " : "") +
        (val ? "Твой выбор · " : "В расчёте · ") + why, val ? "lime" : ""));
      const input = document.createElement("select");
      input.disabled = !ready || saving;
      input.setAttribute("aria-label","Решение по касанию " + (i+1));
      input.add(new Option("Моё решение…",""));
      for (const key of joint ? ["a","b","h"] : ["a","b"]) {
        const e = s[key];
        const b = button("",() => preview(e));
        b.className = "choice";
        b.disabled = !e;
        b.append(el("span",labels[key]),el("b",describe(e) + (e?.status === "check" ? " ?" : "")),
          el("small",e ? precise(e.time_s) : "—"));
        if (e?.note) b.title = e.note;
        box.append(b);
        if (e?.result) input.add(new Option(labels[key] + " · " + describe(e),key));
      }
      if (s.zoom) {
        const e = s.zoom;
        const b = button("",() => preview(e));
        b.className = "choice";
        b.append(el("span","Повтор"),el("b",Scouting.names[e.action] +
          (e.status === "check" ? " ?" : "")),el("small",precise(e.time_s)));
        box.append(b,el("small",e.note));
      }
      input.add(new Option("Нет моего касания","none"));
      input.add(new Option("Не различить · исключить","unsure"));
      for (const [action,values] of Object.entries(Scouting.results)) {
        const group = document.createElement("optgroup");
        group.label = Scouting.names[action];
        for (const result of Object.keys(values))
          group.append(new Option(describe({action,result}), action + "/" + result));
        input.append(group);
      }
      input.value = val || "";
      const guide = () => Scouting.showGuide($("guide"), [active,s.a,s.b,s.h,s.zoom]);
      if (!i) guide();
      input.onfocus = guide;
      input.onchange = () => save(s,input.value);
      box.append(input);
      slots.append(box);
    }
    const outcome = el("article","");
    const id = winnerKey(current);
    const select = document.createElement("select");
    select.disabled = !ready || saving;
    select.setAttribute("aria-label","Кому досталось очко");
    select.add(new Option("Уточнить исход…",""));
    for (const [key,label] of Object.entries(winners)) select.add(new Option(label,key));
    select.value = answers[id] || "";
    select.onchange = () => save({id,owner:true},select.value);
    const authors = ["a","b"].filter(k => current[k]).map(k => labels[k] + " · " + winners[current[k].scorer]);
    outcome.append(el("b","Кому досталось очко"),el("p",authors.join(" / "),"muted"),select,
      el("small","Личное очко считается по действию. Здесь можно уточнить автора отдельно."));
    slots.append(outcome);
  }

  function refresh() {
    renderSlots();
    const rows = scope();
    pageStats(rows);
    const i = list.indexOf(current);
    $("prev").disabled = i === 0;
    $("next").disabled = i === list.length-1;
    $("pending").disabled = list.every(r => done(r,answers));
    $("position").textContent = (i+1) + " / " + list.length;
    $("list").replaceChildren(...list.map(r => {
      const saved = done(r,answers);
      const b = button((saved ? "✓ " : "") + number(r), () => open(r), r === current);
      b.className = saved ? "done" : r.flags.length ? "flag" : "";
      b.title = score(r.a || r.b) + " · " + stamp(r.start);
      return b;
    }));
    const item = $("list").children[i], container = $("list");
    if (item.offsetTop < container.scrollTop || item.offsetTop + item.offsetHeight > container.scrollTop + container.clientHeight)
      container.scrollTop = Math.max(0, item.offsetTop-8);
  }
  function open(r,run=false) {
    if (!r) return;
    current = r;
    left = Math.max(0,r.start-1.6);
    right = r.end+1.6;
    $("seek").min = left;
    $("seek").max = right;
    $("rally").textContent = "№" + number(r) + " · Партия " + r.set;
    $("score").textContent = score(r.a || r.b);
    const flags = r.flags.map(f => r.recovered && f === "grade" ? "Без оценки" : reasons[f]);
    if (r.recovered) {
      flags.unshift("Нашли по скачку счёта" + (r.partial ? ". Видна только часть розыгрыша" : ""));
      flags.push("В статистику попадут только подтверждённые действия");
    }
    const gap = r.score_gap;
    if (gap) {
      const why = {disputed:"Просмотры расходятся", ambiguous:"Не удалось выделить одно очко",
        unconfirmed:"Игру и счёт не удалось подтвердить", failed:"Ошибка просмотра", invalid:"Некорректный ответ"};
      flags.push(why[gap.status], "Решения ниже относятся к следующему розыгрышу");
    }
    if (r.slots.some(s => s.zoom)) flags.push("Найдено при повторе · уточни действие и исход");
    if (r.different) flags.push("Расхождение с журналом");
    $("reason").textContent = flags.join(" · ") || "Оба просмотра совпали";
    if (gap && gap.end > gap.start) {
      const link = el("a","Открыть промежуток " + stamp(gap.start) + "–" + stamp(gap.end));
      link.href = data.video + "#t=" + gap.start + "," + gap.end;
      link.target = "_blank";
      link.rel = "noopener";
      $("reason").append(" ",link);
    }
    focus = r.slots[0].a || r.slots[0].b;
    history.replaceState(null,"","#" + r.id);
    refresh();
    seek(left,run);
  }
  function choose(key, row) {
    const rows = scope();
    const groups = Object.entries(filters).map(([id,[name,fn]]) => [id,name,rows.filter(fn)])
      .filter(([, ,items]) => items.length);
    filter = groups.some(([k]) => k === key) ? key : groups[0][0];
    list = groups.find(([k]) => k === filter)[2];
    $("filters").replaceChildren(...groups.map(([k,name,items]) =>
      button(name + " · " + items.length,() => choose(k),k === filter)));
    $("duration").textContent = "В подборке " + list.length + " · " +
      stamp(Math.round(list.reduce((t,r) => t+r.end-r.start,0))) + " игры без пауз и повторов";
    open(list.includes(row) ? row : list[0]);
  }

  function csv() {
    const lines = [["Партия","Розыгрыш","Счёт","Время, с","ИИ 1","ИИ 2","Журнал","Решение","В расчёте","Очко","Твой выбор исхода"]];
    for (const r of scope()) {
      for (const s of r.slots) {
        const e = chosen(s,answers);
        const t = e?.time_s ?? s.a?.time_s ?? s.b?.time_s ?? s.zoom?.time_s ?? s.h?.time_s;
        lines.push([r.set,number(r),score(r.a || r.b),t ?? "",describe(s.a),describe(s.b),
          joint ? describe(s.h) : "",answers[s.id] || "",describe(e),e && Scouting.isPoint(e) ? 1 : 0,
          winners[answers[winnerKey(r)]] || ""]);
      }
    }
    if (data.summary.replay) {
      lines[0].push("Гипотеза при повторе");
      scope().flatMap(r => r.slots).forEach((s,i) =>
        lines[i+1].push(s.zoom ? Scouting.names[s.zoom.action] : ""));
    }
    const str = lines.map(r => r.map(v => '"' + String(v).replaceAll('"','""') + '"').join(";")).join("\r\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob(["\ufeff"+str],{type:"text/csv;charset=utf-8"}));
    a.download = "volleytag-paired-" + data.lock.slice(0,8) + ".csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href),1000);
  }
  $("export").onclick = csv;
  $("reel").hidden = !data.reel;
  if (data.extended) $("extended").hidden = false;
  $("title").textContent = document.title = data.title;
  $("match").textContent = sets.map(n => {
    const r = data.rows.filter(row => row.set === n).at(-1);
    $("set").add(new Option("Партия " + n,String(n)));
    return (r.a || r.b).after.join("–");
  }).join("  /  ");
  $("set").onchange = () => choose(filter);
  $("prev").onclick = () => open(list[list.indexOf(current)-1]);
  $("next").onclick = () => open(list[list.indexOf(current)+1]);
  $("pending").onclick = () => {
    const i = list.indexOf(current)+1;
    open([...list.slice(i),...list.slice(0,i)].find(r => !done(r,answers)));
  };
  $("slower").onclick = () => {
    video.playbackRate = video.playbackRate === 1 ? .5 : 1;
    $("slower").setAttribute("aria-pressed",String(video.playbackRate === .5));
  };
  function modes(loop, auto) {
    repeat = loop;
    autoplay = auto;
    $("loop").setAttribute("aria-pressed",String(loop));
    $("autoplay").setAttribute("aria-pressed",String(auto));
  }
  $("loop").onclick = () => modes(!repeat,false);
  $("autoplay").onclick = () => {
    modes(false,!autoplay);
    if (autoplay) seek(left,true);
  };
  $("play").onclick = () => {
    if (!video.paused) video.pause();
    else if (video.currentTime >= right-.03) seek(left,true);
    else play();
  };
  $("full").onclick = () => seek(left,true);
  $("seek").oninput = () => seek(Number($("seek").value));
  $("back").onclick = () => seek(video.currentTime-.1);
  $("forward").onclick = () => seek(video.currentTime+.1);
  video.onclick = $("play").onclick;
  video.onplay = () => { $("play").textContent = "Ⅱ"; };
  video.onpause = () => { $("play").textContent = "▶"; };
  video.ontimeupdate = () => {
    if (!current) return;
    tick();
    if (video.paused || video.currentTime < right) return;
    if (repeat) return seek(left,true);
    const next = list[list.indexOf(current)+1];
    if (autoplay && next) return open(next,true);
    video.pause();
    modes(false,false);
  };
  video.onerror = () => error("Не удалось открыть запись матча.");
  document.onkeydown = e => {
    if (e.target.matches("input,button,select,summary") || e.altKey || e.ctrlKey || e.metaKey) return;
    const target = {" ":"play",ArrowRight:"next",ArrowLeft:"prev"}[e.key];
    if (target) { e.preventDefault(); $(target).click(); }
  };
  video.src = data.video;
  function route() {
    const initial = data.rows.find(r => "#" + r.id === location.hash);
    const requested = location.hash.slice(1);
    $("set").value = "0";
    choose(initial ? "all" : Object.hasOwn(filters,requested) ? requested : "contact",initial);
  }
  globalThis.onhashchange = route;
  route();
  $("status").textContent = "Загружаю решения…";
  load().then(values => {
    answers = values;
    elapsed = savedTime;
    displayTime();
    $("watch").disabled = false;
    ready = true;
    $("status").textContent = "Решения сохраняются отдельно";
    refresh();
  }).catch(e => {
    $("status").textContent = "Доступен только просмотр";
    error(e.message);
  });
}
