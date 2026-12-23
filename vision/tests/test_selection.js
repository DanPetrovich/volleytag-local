"use strict";

const assert = require("node:assert/strict");
const {test} = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const selection = require("../../web/selection.js");
const rows = ["review","review","keep","skip"].map((decision,i)=>({
  id:"r"+(i+1), decision, set:1, start:10*i+1, end:10*i+6, before:[i,0], after:[i+1,0],
  reason:"uncertain", readings:[{name:"View",note:"Contact",times:[10*i+3]}]
}));
const data = {lock:"test",video:"/game.mp4",title:"Example",target:"folder/selection.json",rows};
const ids = items => items.map(r=>r.id);

test("only explicit no excludes an undecided rally, including after reload",()=>{
  assert.deepEqual(ids(selection.groups(rows,{}).selected),["r1","r2","r3"]);
  const answers=selection.parse(data,{lock:"test",answers:{r1:"unsure",r2:"no",r4:"yes"}});
  const groups=selection.groups(rows,answers);
  assert.deepEqual(ids(groups.selected),["r1","r3","r4"]);
  assert.deepEqual(ids(groups.review),["r1","r2"]);
  assert.deepEqual(ids(groups.kept),["r3"]);
  assert.deepEqual(ids(selection.groups(rows,{r3:"no"}).kept),[]);
  assert.equal(selection.nextPending(groups.review,answers),undefined);
  assert.equal(selection.nextPending(groups.review,{r2:"no"},rows[1]),rows[0]);
});

test("reject decisions from a different movie or a different task",()=>{
  for (const bad of [{lock:"other",answers:{}},{lock:"test",answers:{r3:"attack/kill"}},
    {lock:"test",answers:{missing:"no"}},{lock:"test",answers:[]}]) {
    assert.throws(()=>selection.parse(data,bad));
  }
});

function screen(source,fetch,hash="") {
  const read = file => fs.readFileSync(path.join(__dirname,"../../web",file),"utf8");
  function node() {
    return {children:[],textContent:"",style:{},setAttribute(k,v){this[k]=v;},
      append(...items){this.children.push(...items);},replaceChildren(...items){this.children=items;},
      pause(){this.paused=true;},play(){this.paused=false;return Promise.resolve();},
      click(){if(!this.disabled)return this.onclick();}};
  }
  const dom=Object.fromEntries([...read("selection.html").matchAll(/\bid="([^"]+)"/g)].map(([,id])=>[id,node()]));
  dom.data.textContent=JSON.stringify(source);
  const video=node();
  vm.runInNewContext(read("selection.js"),{fetch,location:{hash},document:{
    getElementById:id=>dom[id],querySelector:()=>video,createElement:node}});
  return {dom,video};
}

test("the player saves one decision, advances, and keeps a stale choice out",async()=>{
  const saved={};
  let writes=0;
  async function fetch(url,options) {
    if (url==="selection.json") return {status:404,ok:false};
    assert.equal(url,"/api/selection");
    const {id,previous,choice,lock,target}=JSON.parse(options.body);
    assert.equal(target,data.target);
    writes++;
    if ((saved[id] || null)!==previous) return {ok:false};
    if (choice) saved[id]=choice;
    else delete saved[id];
    return {ok:true,json:async()=>({lock,answers:{...saved}})};
  }
  const {dom,video}=screen(data,fetch);
  await new Promise(resolve=>setImmediate(resolve));
  dom.tips.children[0].click();
  assert.equal(video.currentTime,3);
  assert.equal(writes,0);
  await dom.unsure.click();
  assert.deepEqual(saved,{r1:"unsure"});
  assert.match(dom.rally.textContent,/№2 /);
  await dom.no.click();
  assert.deepEqual(saved,{r1:"unsure",r2:"no"});
  assert.match(dom.progress.textContent,/Осталось 0/);
  assert.match(dom.filters.children[1].textContent,/· 2/);
  await dom.clear.click();
  assert.deepEqual(saved,{r1:"unsure"});
  saved.r2="yes";
  await dom.no.click();
  assert.equal(saved.r2,"yes");
  assert.match(dom.error.textContent,/другую вкладку/);
  assert.equal(writes,4);
});

test("two affirmative moments can be replayed independently without overwriting a saved no",async()=>{
  const first={...rows[0],decision:"keep",reason:"participation",readings:[
    {name:"First",times:[1.2,1.25,5.6]},
    {name:"Player",verdict:"yes",times:[1.2]}, {name:"Ball",verdict:"yes",times:[5.6]}
  ]};
  const second={...rows[1],readings:[{name:"Unsure",verdict:"unsure",times:[]}]};
  const source={...data,rows:[first,second,...rows.slice(2)],touch:{before:2},report:{review:{rallies:1}}};
  const saved={lock:data.lock,answers:{r1:"no"}};
  const {dom,video}=screen(source,async url=>{
    assert.equal(url,"selection.json");
    return {ok:true,json:async()=>saved};
  },"#r1");
  await new Promise(resolve=>setImmediate(resolve));
  const group=selection.groups(source.rows,saved.answers);
  assert.deepEqual(ids(group.touches),["r1"]);
  assert.deepEqual(ids(group.review),["r2"]);
  assert.deepEqual(ids(group.selected),["r2","r3"]);
  assert.match(dom.title.textContent,/2 → 1/);
  assert.equal(dom.views.children.length,2);
  assert.equal(dom.tips.children.length,1);
  assert.equal(dom.tips.children[0].textContent,"0:01,25");
  dom.views.children[1].click();
  assert.equal(video.currentTime,5.6);
  dom.views.children[0].click();
  assert.equal(video.currentTime,1.2);
  assert.match(dom.status.textContent,/Исключён/);
  dom.next.click();
  assert.equal(dom.views.children[0].textContent,"Unsure");
});

test("tracking suggestions keep the old answer keys and never extend across a gap", ()=>{
  const r={...rows[0], reason:"tracked",decision:"keep",
    tracking:[[1,[100,80,150,210],null],[1.24,null,[300,80,350,240]]]};
  const group=selection.groups([r,{...rows[1], alternatives:[13]},...rows.slice(2)],{r1:"no"});
  assert.deepEqual(ids(group.guided),["r1"]);
  assert.deepEqual(ids(group.alternatives),["r2"]);
  assert.deepEqual(ids(group.review),["r2"]);
  assert.deepEqual(ids(group.selected),["r2","r3"]);
  assert.deepEqual(selection.boxes(r,1.05),[[100,80,150,210],null]);
  assert.deepEqual(selection.boxes(r,1.25),[null,[300,80,350,240]]);
  assert.deepEqual(selection.boxes(r,2),[]);
  assert.deepEqual(selection.boxes(r,.40),[]);
  assert.deepEqual(selection.boxes(undefined,1),[]);
});

test("the two review filters partition the queue and keep every double no in reserve",()=>{
  const no={name:"No",verdict:"no",times:[]};
  const both={...rows[0],readings:[no,no]};
  const mixed={...rows[1],readings:[no,{...no,verdict:"unsure"}]};
  const full=[both,mixed,...rows.slice(2)];
  const group=selection.groups(full,{});
  assert.deepEqual(ids(group.priority),["r2"]);
  assert.deepEqual(ids(group.twiceNo),["r1"]);
  assert.deepEqual(ids(group.review),["r1","r2"]);
  assert.deepEqual(ids(group.selected),["r1","r2","r3"]);
  assert.deepEqual(ids(selection.groups(full,{r1:"no"}).selected),["r2","r3"]);
});
