"use strict";

const assert = require("node:assert/strict");
const {test} = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const review = require("../../web/paired-review.js");
const scoring = require("../../web/scouting.js");

const a = {time_s:12, action:"reception", result:"positive", status:"likely", x:40, y:80};
const b = {...a, result:"perfect"};
const extra = {...a, time_s:15, action:"attack", result:"kill", status:"check"};
const data = {lock:"test", title:"Demo", target:"vision/runs/demo/answers.json", video:"/demo.mp4",
  summary:{journal:{}}, rows:[
    {id:"r1",set:1,start:10,end:16,flags:["contact","grade","check"], different:true,
      a:{before:[0,0],after:[1,0],scorer:"team",events:[a]},
      b:{before:[0,0],after:[1,0],scorer:"player",events:[b,extra]},
      journal:[a,extra], slots:[{id:"r1.1",a,b,h:a},{id:"r1.2",a:null,b:extra,h:extra}]},
    {id:"r2",set:1,start:40,end:43,flags:[],journal:[],
      a:{before:[1,0],after:[1,1],scorer:"opponent",events:[]},
      b:{before:[1,0],after:[1,1],scorer:"opponent",events:[]},
      slots:[{id:"r2.1",a:null,b:null}]}
  ]};
const saved = answers => ({kind:"volleytag.paired-decisions",schema_version:1,lock:data.lock,answers});

test("two attacks count even when only one grade is certain", () => {
  const first={...extra,status:"likely",grade_status:"check"};
  const s={id:"r1.1",a:first}, second={...extra,time_s:17,status:"likely"};
  const events=[review.chosen(s,{}),second];
  const stats=scoring.stats(events);
  assert.deepEqual([stats.attack.total,stats.attack.pending,stats.points],[2,1,1]);
  assert.equal(scoring.isPoint(events[0]),false);
  assert.equal(scoring.metrics(events)[2][1],"Уточнить исходы");
  assert.equal(scoring.stats([review.chosen(s,{"r1.1":"a"}),second]).points,2);
  assert.equal(scoring.stats([{...a,result:null,grade_status:"check"}]).reception.pending,1);
  assert.equal(scoring.stats([{...a,grade_status:"check"}]).reception.positive,0);
  assert.equal(scoring.stats([{...first,status:"check"}]).attack.total,0);
});

test("separate unmarked doubts from gaps discovered by opening the journal", () => {
  const [yes,no]=data.rows;
  const blind={...no,flags:["check"],journal:undefined};
  const {missing,extra,uncertain}=review.filters;
  assert.equal(uncertain[1](blind),true);
  assert.equal(uncertain[1](no),false);
  assert.equal(uncertain[1](yes),false);
  assert.equal(missing[1](blind),false);
  assert.equal(missing[1]({...blind,journal:[a]}),true);
  assert.equal(extra[1]({...yes,journal:undefined}),false);
  assert.equal(extra[1]({...yes,journal:[]}),true);
  assert.equal(extra[1](yes),false);
});

test("supplemental guesses require an explicit grade and leave the blind list intact", () => {
  const item={id:"r2.1",zoom:a}, row={...data.rows[1],slots:[item]};
  assert.equal(review.filters.zoom[1](row),true);
  assert.equal(review.filters.selected[1](row),false);
  assert.equal(review.chosen(item,{}),null);
  assert.equal(review.valid(item,"zoom"),false);
  assert.deepEqual(review.chosen(item,{"r2.1":"serve/ace"}),{action:"serve",result:"ace"});
});

test("multiple contacts remain separate, including missing events and uncertainty", () => {
  const [first,second] = data.rows[0].slots;
  const answers = {"r1.2":"b"};
  assert.equal(review.chosen(first,answers).result, "positive");
  assert.equal(review.chosen(second,answers).status,"likely");
  assert.equal(extra.status,"check");
  assert.equal(review.chosen(second,{}),null);
  assert.equal(review.chosen({...second,a:extra},{}),null);
  assert.equal(review.done(data.rows[0],answers),false);
  assert.equal(review.chosen(first,{"r1.1":"none"}),null);
  assert.equal(review.chosen(first,{"r1.1":"unsure"}),null);
  assert.equal(review.done(data.rows[1],{"r2.1":"none"}),true);
  assert.deepEqual(review.chosen(data.rows[1].slots[0],{"r2.1":"defense/positive"}),
    {action:"defense",result:"positive"});
  assert.equal(review.filters.selected[1](data.rows[1]),false);
  assert.equal(review.filters.contact[1](data.rows[0]),true);
  assert.equal(review.filters.grade[1](data.rows[0]),true);
});

test("reject stale versions, unknown IDs, unavailable choices and invalid grades", () => {
  const ok = {"r1.1":"a","r1.2":"attack/in_play","r2.1":"none"};
  assert.deepEqual(review.parse(data,saved(ok)),ok);
  for (const bad of [{...saved(ok),lock:"old"},saved({"r2.1":"b"}),saved({"r3":"a"}),
      saved({"r1.1":"attack/ace"}),saved({"r1.1":"attack/toString"}),saved([])]) {
    assert.throws(() => review.parse(data,bad));
  }
});

test("winner differences require their own decision and do not award a personal point", () => {
  const row = {...data.rows[1], flags:["winner"]};
  assert.equal(review.done(row,{"r2.1":"none"}),false);
  const values = {"r2.1":"none","r2.winner":"opponent"};
  assert.deepEqual(review.parse(data,saved(values)),values);
  assert.ok(review.done(row,values));
  assert.equal(review.chosen(row.slots[0],values),null);
  assert.throws(() => review.parse(data,saved({"r2.winner":"missing"})));
});

test("priority compares participation and points, including uncertainty and shared omissions", () => {
  const priority = review.filters.priority[1];
  assert.ok(priority(data.rows[0]));
  assert.equal(priority(data.rows[1]),false);
  assert.ok(priority({...data.rows[1],journal:[a]}));
  assert.equal(priority({a:{events:[a]},b:{events:[b]}}),false);
  assert.ok(priority({a:{events:[extra]},b:{events:[extra]}}));
});

function sandbox(page=data, hash="") {
  const root = path.join(__dirname, "../../web");
  const source = file => fs.readFileSync(path.join(root, file), "utf8");
  function node(tag) {
    return {tag, children:[], value:"", style:{}, offsetHeight:0, offsetTop:0, scrollTop:0,
      setAttribute(k,v) { this[k]=v; }, append(...items) { this.children.push(...items); },
      replaceChildren(...items) { this.children=items; }, add(item) { this.children.push(item); },
      querySelectorAll(t) { return this.children.flatMap(n => n.tag === t ? [n] : n.querySelectorAll(t)); },
      click() { if (!this.disabled) this.onclick(); }, pause() { this.paused=true; },
      play() { this.paused=false; return Promise.resolve(); }};
  }
  const dom = Object.fromEntries([...source("paired-review.html").matchAll(/\bid="([^"]+)"/g)]
    .map(([,id])=>[id,node(id)]));
  dom.data.textContent = JSON.stringify(page);
  const video = node("video");
  let store = null, posts = 0;
  const fetch = async (url,opt) => {
    if (url === "answers.json") return {status:store?200:404,ok:true,json:async()=>structuredClone(store)};
    assert.equal(url,"/api/save-dataset-audit");
    const {auditPath,...body} = JSON.parse(opt.body);
    assert.equal(auditPath,data.target);
    posts++;
    store = body;
    return {ok:true,json:async()=>({ok:true,path:auditPath})};
  };
  let now=0;
  const ctx=vm.createContext({document:{getElementById:id=>dom[id],querySelector:()=>video,createElement:node},
    performance:{now:()=>now},setInterval() {},clearInterval() {},
    history:{replaceState() {}}, navigator:{}, location:{hash},fetch,
    Option:function Option(label,value){return {...node("option"),label,value};}});
  vm.runInContext(source("scouting.js"),ctx);
  vm.runInContext(source("paired-review.js"),ctx);
  return {dom,video,ctx,advance:ms=>{now+=ms;},read:()=>store,posts:()=>posts,update:answers=>{store=saved(answers);}};
}

test("the optional timer pauses when hidden and is saved with a decision only", async () => {
  const {dom,ctx,read,advance}=sandbox();
  await new Promise(resolve=>setImmediate(resolve));
  dom.watch.click();
  advance(72000);
  ctx.document.hidden=true;
  ctx.document.onvisibilitychange();
  advance(30000);
  assert.equal(read(),null);
  assert.match(dom.watch.textContent,/1:12/);
  const input=dom.slots.querySelectorAll("select")[0];
  input.value="a";
  await input.onchange();
  assert.equal(read().review_seconds,72);
  ctx.location.hash="#r2";
  ctx.onhashchange();
  assert.match(dom.rally.textContent,/№2 /);
});

test("actual page saves only the selected contact, detects a stale tab and supports empty rallies", async () => {
  const {dom,video,read,posts,update}=sandbox();
  await new Promise(resolve=>setImmediate(resolve));
  const select = async (index,value) => {
    const input=dom.slots.querySelectorAll("select")[index];
    assert.equal(input.disabled,false);
    input.value=value;
    await input.onchange();
  };
  dom.slots.children[1].querySelectorAll("button")[1].click();
  assert.equal(video.currentTime,15);
  assert.equal(posts(),0);
  await select(1,"b");
  assert.deepEqual(read().answers,{"r1.2":"b"});
  await select(0,"reception/limited");
  assert.deepEqual(read().answers,{"r1.1":"reception/limited","r1.2":"b"});
  assert.equal(dom.numbers.children[1].children[1].textContent,"1");
  update({"r1.1":"a","r1.2":"b"});
  await select(0,"b");
  assert.match(dom.error.textContent,/другой вкладке/);
  assert.equal(posts(),2);
  dom.filters.children.find(b=>b.textContent.startsWith("Все ·")).click();
  dom.next.click();
  await select(0,"none");
  assert.equal(read().answers["r2.1"],"none");
  await select(0,"");
  assert.equal(read().answers["r2.1"],undefined);
  assert.equal(posts(),4);
});

test("score jumps show recovered rallies separately and link unresolved video", async () => {
  const page=structuredClone(data);
  const event={...extra,result:null,grade_status:"check"};
  const row=structuredClone(page.rows[1]);
  Object.assign(row,{id:"r1a",recovered:true,partial:true,flags:["check","grade"],
    slots:[{id:"r1a.1",a:event,b:event}]});
  Object.assign(page.rows[1],{flags:["gap"],score_gap:{start:18,end:40,status:"unconfirmed"}});
  page.rows.splice(1,0,row);
  const {dom,posts}=sandbox(page,"#gaps");
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(dom.position.textContent,"1 / 2");
  assert.match(dom.rally.textContent,/№1a /);
  assert.match(dom.reason.textContent,/Видна только часть/);
  assert.equal(review.chosen(row.slots[0],{}),null);
  assert.equal(review.valid(row.slots[0],"a"),false);
  dom.next.click();
  assert.match(dom.reason.textContent,/к следующему розыгрышу/);
  assert.equal(dom.reason.children.at(-1).href,"/demo.mp4#t=18,40");
  assert.equal(posts(),0);
});
