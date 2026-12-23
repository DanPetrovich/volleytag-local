"use strict";

const Selection = (() => {
  function parse(data, value) {
    if (value === null) return {};
    if (value.lock !== data.lock || !value.answers || typeof value.answers !== "object" ||
        Array.isArray(value.answers)) throw Error("Другая версия подборки.");
    const keys = new Set(data.rows.map(r => r.id));
    if (Object.entries(value.answers).some(([k,v]) => !keys.has(k) || !["yes","no","unsure"].includes(v)))
      throw Error("Проверь файл решений.");
    return value.answers;
  }

  function groups(rows, answers) {
    const review = rows.filter(r => r.decision === "review");
    const selected = rows.filter(r => answers[r.id] ? answers[r.id] !== "no" : r.decision !== "skip");
    const kept = rows.filter(r => r.decision==="keep" && answers[r.id]!=="no");
    const groups = {review, selected, kept, all:rows};
    const guided=rows.filter(r=>r.reason==="tracked");
    const touches=rows.filter(r=>r.reason==="participation");
    if (touches.length) groups.touches=touches;
    const twiceNo=review.filter(doubleNo);
    if (twiceNo.length) {
      groups.priority=review.filter(r=>!doubleNo(r));
      groups.twiceNo=twiceNo;
    }
    const alternatives=review.filter(r=>r.alternatives?.length);
    if (guided.length) groups.guided=guided;
    if (alternatives.length) groups.alternatives=alternatives;
    return groups;
  }

  function doubleNo(r) {
    const votes=r.readings.filter(v=>v.verdict);
    return votes.length===2 && votes.every(v=>v.verdict==="no");
  }

  function boxes(row, time) {
    const samples=row?.tracking;
    if (!samples?.length) return [];
    const i=Math.round((time-samples[0][0])*4);
    const frame=samples[i];
    if (!frame || Math.abs(frame[0]-time)>.15) return [];
    return frame.slice(1);
  }

  function nextPending(rows, answers, after) {
    const i = rows.indexOf(after)+1;
    return [...rows.slice(i), ...rows.slice(0,i)].find(r => !answers[r.id]);
  }
  return {parse, groups, nextPending, boxes, doubleNo};
})();

if (typeof module !== "undefined") module.exports = Selection;
else startSelection();

function startSelection() {
  const $ = id => document.getElementById(id);
  const data = JSON.parse($("data").textContent);
  const video = document.querySelector("video");
  const names = {review:"Проверить",selected:"Подборка с запасом",kept:"Отобраны ИИ",all:"Все",
                 priority:"В первую очередь",twiceNo:"Два «нет»",
                 touches:"Подтвердили участие", guided:"Подтверждены с трекером", alternatives:"Другая версия касания"};
  const reasons = {
    participation:"Оба просмотра подтвердили участие. Они могли заметить разные касания. Тип действия и очки не оценивали.",
    tracked:"Повтор с рамками подтвердил действие. Сравни с исходными версиями ниже.",
    boundary:"Проверь границы и счёт. Решение относится только к этому розыгрышу.",
    empty:"Касания не нашли, но остались сомнения. Посмотри целиком.",
    uncertain:"Касание под вопросом. Версии расходятся или не хватает подтверждения.",
    paired:"Оставили в подборке. Два просмотра нашли одно и то же касание.",
    verified:"Оставили в подборке. Дополнительный просмотр подтвердил касание.",
    replay:"После повтора касаний не нашли. Можно вернуть розыгрыш в подборку.",
    clear:"Оба просмотра не нашли касаний. Можно вернуть розыгрыш в подборку."
  };
  const labels = {yes:"Оставлен",no:"Исключён",unsure:"Оставлен с сомнением"};
  const duration = t => Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0");
  const stamp = t => {
    if (!data.touch) return duration(t)+","+Math.floor(t*10+1e-6)%10;
    const ticks=Math.round(t*100);
    return duration(ticks/100)+","+String(ticks%100).padStart(2,"0");
  };
  let answers={}, mode="review", list=[], row, saving=false, ready=false, auto=false;
  const isReview=()=>["review","priority","twiceNo"].includes(mode);
  if (data.tracking) {
    $("legend").hidden=false;
    let enabled=true;
    const ctx=$("boxes").getContext("2d");
    function paint() {
      ctx.clearRect(0,0,1600,900);
      if (!enabled) return;
      Selection.boxes(row,video.currentTime).forEach((box,i)=>{
        if (!box) return;
        const [x,y,u,v]=box;
        ctx.strokeStyle=i?"#ff81c7":"#46ebe3";
        ctx.lineWidth=4;
        ctx.strokeRect(x,y,u-x,v-y);
      });
    }
    $("toggle").onclick=()=>{
      enabled=!enabled;
      $("toggle").setAttribute("aria-pressed",String(enabled));
      $("toggle").textContent=enabled?"Скрыть рамки":"Показать рамки";
      paint();
    };
    function tick() {
      paint();
      if (!video.paused) requestAnimationFrame(tick);
    }
    video.addEventListener("playing",tick);
    video.addEventListener("seeked",paint);
    video.addEventListener("pause",paint);
  }
  const left = () => Math.max(0,row.start-1.6);
  const right = () => row.end+1.6;
  function button(text, fn, active) {
    const b = document.createElement("button");
    b.textContent = text;
    b.onclick = fn;
    if (active !== undefined) b.setAttribute("aria-pressed",String(active));
    return b;
  }
  function autoplay(on) {
    auto=on;
    $("auto").setAttribute("aria-pressed",String(on));
  }
  function play() {
    video.play().catch(e => {
      if (e.name !== "AbortError") $("error").textContent="Не удалось запустить видео. Нажми ▶.";
    });
  }
  function seek(t, run=false) {
    video.pause();
    video.currentTime = Math.max(left(),Math.min(t,right()));
    $("seek").value=video.currentTime;
    $("clock").textContent=stamp(video.currentTime);
    if (run) play();
  }
  function draw() {
    const groups = Selection.groups(data.rows,answers);
    const review=groups.review;
    const pending=review.filter(r=>!answers[r.id]);
    const remaining=isReview()?list.filter(r=>!answers[r.id]):pending;
    $("progress").textContent = "Проверка участия · " + review.length + " из " + data.rows.length +
      "   ·   Осталось " + pending.length + "   ·   " +
      duration(Math.round(pending.reduce((t,r)=>t+r.end-r.start,0))) + " игры без пауз";
    if (mode==="priority" || mode==="twiceNo")
      $("progress").textContent+=" · В этом списке осталось "+remaining.length;
    $("filters").replaceChildren(...Object.entries(groups).map(([k,rs]) => {
      const b=button(names[k]+" · "+rs.length,()=>choose(k),mode===k);
      b.disabled=saving || !rs.length;
      return b;
    }));
    const i=list.indexOf(row);
    $("position").textContent=(i+1)+" / "+list.length;
    $("prev").disabled=saving || i===0;
    $("next").disabled=saving || i===list.length-1;
    $("pending").disabled=saving || !pending.length;
    $("list").replaceChildren(...list.map(r=>{
      const b=button((answers[r.id]?"✓ ":"")+r.id.slice(1),()=>open(r),r===row);
      b.className=answers[r.id]?"done":"";
      b.disabled=saving;
      return b;
    }));
    const box=$("list"), b=box.children[i];
    if (b.offsetTop < box.scrollTop || b.offsetTop+b.offsetHeight>box.scrollTop+box.clientHeight)
      box.scrollTop=Math.max(0,b.offsetTop-4);
    for (const key of ["yes","no","unsure","clear"]) {
      $(key).disabled=!ready || saving || (key==="clear" && !answers[row.id]);
      $(key).setAttribute("aria-pressed",String(key===answers[row.id]));
    }
    $("status").textContent=saving?"Сохраняю…":answers[row.id]?"Твой выбор · "+labels[answers[row.id]]:"";
  }

  function open(r,run=false) {
    if (!r || saving) return;
    if (!run) autoplay(false);
    row=r;
    $("rally").textContent="№"+r.id.slice(1)+" · Партия "+r.set;
    $("score").textContent=r.before.join("–")+" → "+r.after.join("–");
    $("reason").textContent=r.explanation || (r.partial?"Часть игры скрыта трансляцией. Если сомневаешься, оставь розыгрыш.":reasons[r.reason]);
    if (data.touch && Selection.doubleNo(r))
      $("reason").textContent="Оба новых просмотра ответили «нет». Раньше было подозрение на касание. Оставили на проверку.";
    $("gap").hidden=!(r.gap && r.gap.end>r.gap.start);
    if (!$("gap").hidden) $("gap").href=data.video+"#t="+r.gap.start+","+r.gap.end;
    $("more").href="index.html#"+r.id;
    $("notes").replaceChildren();
    $("views").replaceChildren();
    const times=[], shown=new Set();
    for (const reading of r.readings) {
      const p=document.createElement("p");
      p.textContent=reading.name+" · "+(reading.note || "Без комментария");
      $("notes").append(p);
      if (reading.verdict==="yes") {
        const t=reading.times[0];
        $("views").append(button(reading.name+" · "+stamp(t),()=>seek(t)));
        shown.add(stamp(t));
      } else if (reading.verdict) {
        const badge=document.createElement("span");
        badge.textContent=reading.name;
        $("views").append(badge);
      } else times.push(...reading.times);
    }
    const remaining=[...new Set(times)].filter(t=>!shown.has(stamp(t)));
    $("tips").replaceChildren(...remaining.sort((a,b)=>a-b).map(t=>
      button((r.alternatives?.includes(t)?"Новая версия · ":"")+stamp(t),()=>seek(t))));
    $("seek").min=left();
    $("seek").max=right();
    draw();
    seek(left(),run);
  }

  function choose(key,r) {
    if (saving) return;
    const groups=Selection.groups(data.rows,answers);
    mode=groups[key]?.length?key:groups.selected.length?"selected":"all";
    list=groups[mode];
    open(list.includes(r)?r:(isReview() && Selection.nextPending(list,answers)) || list[0]);
  }

  async function save(choice) {
    if (!ready || saving) return;
    const id=row.id;
    const previous=answers[id] || null;
    saving=true;
    video.pause();
    autoplay(false);
    draw();
    try {
      const response=await fetch("/api/selection",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({target:data.target,lock:data.lock,id,previous,choice})});
      if (!response.ok) throw Error("Не сохранилось. Проверь другую вкладку и обнови страницу.");
      const fresh=Selection.parse(data,await response.json());
      if ((fresh[id] || null)!==choice) throw Error("Не удалось проверить сохранение.");
      answers=fresh;
      $("error").textContent="";
      saving=false;
      const next=choice && isReview() && Selection.nextPending(list,answers,row);
      if (next) open(next);
      else if (mode==="selected" || mode==="kept") choose(mode,row);
      else draw();
      if (next) $("status").textContent="Сохранено · №"+id.slice(1);
    } catch (e) {
      saving=false;
      $("error").textContent=e.message;
      draw();
    }
  }

  $("title").textContent=data.title;
  document.title="Участие · "+data.title;
  const comparison=data.tracking || data.touch;
  const requested=comparison && data.rows.find(r=>"#"+r.id===location.hash);
  if (comparison) {
    $("title").textContent+=(data.touch?" · Только касание":"")+" · Эксперимент. На проверку "+comparison.before+" → "+
      data.report.review.rallies+" · Ответы общие с исходной подборкой";
  }
  for (const k of ["yes","no","unsure"]) $(k).onclick=()=>save(k);
  $("clear").onclick=()=>save(null);
  $("pending").onclick=()=>choose("review",Selection.nextPending(Selection.groups(data.rows,answers).review,answers,row));
  $("next").onclick=()=>open(list[list.indexOf(row)+1]);
  $("prev").onclick=()=>open(list[list.indexOf(row)-1]);
  $("play").onclick=()=>video.paused?(video.currentTime>=right()-.03?seek(left(),true):play()):video.pause();
  $("start").onclick=()=>seek(left(),true);
  $("auto").onclick=()=>{
    autoplay(!auto);
    if (auto) seek(left(),true);
    else video.pause();
  };
  $("slower").onclick=()=>{
    video.playbackRate=video.playbackRate===1 ? .5 : 1;
    $("slower").setAttribute("aria-pressed",String(video.playbackRate===.5));
  };
  $("seek").oninput=()=>seek(Number($("seek").value));
  video.onclick=$("play").onclick;
  video.onplay=()=>{ $("play").textContent="Ⅱ"; };
  video.onpause=()=>{ $("play").textContent="▶"; };
  video.onerror=()=>{ $("error").textContent="Не удалось открыть запись матча."; };
  video.ontimeupdate=()=>{
    if (!row) return;
    $("seek").value=video.currentTime;
    $("clock").textContent=stamp(video.currentTime);
    if (!video.paused && video.currentTime>=right()) {
      const next=list[list.indexOf(row)+1];
      if (auto && next) open(next,true);
      else {video.pause();autoplay(false);}
    }
  };
  document.onkeydown=e=>{
    if (e.target.matches("input,button,summary,a") || e.altKey || e.ctrlKey || e.metaKey) return;
    const key={" ":"play",ArrowRight:"next",ArrowLeft:"prev"}[e.key];
    if (key) { e.preventDefault(); $(key).click(); }
  };
  video.src=data.video;
  choose(requested?"all":"review",requested);
  fetch("selection.json",{cache:"no-store"}).then(async response=>{
    if (!response.ok && response.status!==404) throw Error("Не удалось загрузить решения.");
    answers=Selection.parse(data,response.ok?await response.json():null);
    ready=true;
    choose(mode,requested);
  }).catch(e=>{ $("error").textContent=e.message+" Доступен только просмотр."; });
}
