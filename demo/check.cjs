// Run from DT with Node. Validate the self-contained file without loading a browser.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const page=fs.readFileSync('demo.html','utf8');
const code=page.split('<script>')[1].split('</script>')[0];
const elements={},handlers={};
function element(value=''){
 return {value,innerHTML:'',style:{setProperty(){}},dataset:{},setAttribute(k,v){this[k]=v},
  clientWidth:800,clientHeight:335,getBoundingClientRect(){return {left:0,top:0}}};
}
for(const match of page.matchAll(/ id="([^"]+)"/g))elements[match[1]]=element();
elements.recordings.textContent=page.split('id="recordings">')[1].split('</script>')[0];
for(const [k,v] of Object.entries({version:'old',algo:'PSO',func:'1',inst:'9',speed:1}))elements[k].value=v;
const buttons=Array.from({length:5},()=>element());
const document={getElementById:id=>elements[id],querySelectorAll:s=>s==='nav button'?buttons:[],
 addEventListener:(k,fn)=>handlers[k]=fn};
let tick;
const context=vm.createContext({document,assert,console,ResizeObserver:class{observe(){}},
 setInterval:fn=>{tick=fn;return 1},clearInterval:()=>{tick=null}});
Object.defineProperty(context,'frames',{value:context,configurable:false});
const checks=`
assert.equal(boot.hidden,true);
assert.equal(Object.keys(recordings).length,24);
let checked=0;
function validateFrame(){
 assert(!/NaN|undefined|Infinity/.test($('svg').innerHTML+$('panel').innerHTML+$('metrics').innerHTML));
 assert($('svg').innerHTML.includes('<line'));
 $('graph').onpointermove({clientX:240,clientY:120});
 checked++;
}
for(const d of Object.values(recordings)){
 $('algo').value=d.algo;$('inst').value=d.instance;$('func').value=d.fid;
 switchMode(1);
 for(const version of ['old','new']){
  $('version').value=version;$('version').onchange();
  assert.equal(!!old,version==='old');
  assert.equal(scene,d);
  for(const i of [0,1,2,3]){
   switchMode(i);
   for(const axis of ['line','error','xy']){
    $('axis').value=axis;$('axis').onchange();
    for(const n of [lower(),lower()+1,68,99,100]){
     seek(n);validateFrame();
     if(axis!=='xy'){$('focus').onclick();validateFrame();$('focus').onclick()}
    }
   }
  }
 }
 switchMode(4);
 let best=Infinity;
 for(let i=1;i<=50;i++){
  const f=frames[i-1];
  assert.equal(f.mem.length,50);
  assert.equal(new Set(f.mem).size,50);
  assert(f.mem.every((v,k)=>k===0||f.mem[k-1]<v));
  assert(f.top.every(j=>f.mem.includes(j)));
  assert.equal(f.best,cost(f.top[0]));
  assert.equal(cost(f.worst),Math.max(...f.mem.map(cost)));
  assert(f.after<=best);best=f.after;
  if(i<50)assert.equal(frames[i].mem.includes(i+49),f.accept);
  seek(i);validateFrame();
 }
 $('panel').onclick({target:{closest:()=>({dataset:{rank:'2'}})}});
 validateFrame();
 $('axis').value='progress';$('axis').onchange();seek(1);validateFrame();seek(50);validateFrame();
}
$('panel').onclick({target:{closest:()=>({id:'reject',dataset:{}})}});
assert.equal(turn,21);assert.equal(frames[20].accept,false);
assert(frames.slice(20).every(f=>!f.accept));
switchMode(2);assert.equal(old,false);
$('version').value='old';$('version').onchange();seek(60);
switchMode(1);assert.equal(gen,60);assert.equal(prefix(1),1);
switchMode(2);assert.equal(gen,60);
console.log(checked,'frames passed');
`;
vm.runInContext(code.replace('}catch(error){',checks+'}catch(error){'),context);
elements.start.onclick();elements.play.onclick();assert(tick);
tick();elements.play.onclick();assert(!tick);assert.equal(+elements.seek.value,2);
elements.end.onclick();assert.equal(+elements.seek.value,100);
console.log('Playback, bounds, rejection and mode changes passed');
