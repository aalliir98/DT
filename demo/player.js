'use strict';
const $=id=>document.getElementById(id);
const icons={
 report:'M4 20V4h16v16z M8 16v-3m4 3V8m4 8v-6',
 info:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 11v6M12 7v.2',
 full:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
 close:'M5 5l14 14M19 5 5 19',
 compare:'M3 4v16h18M6 15l4-6 4 3 6-7M6 10l4 4 4 2 6-5',
 star:'m12 2 3 6.5 7 1-5 5 1.2 7-6.2-3.4-6.2 3.4 1.2-7-5-5 7-1z',
 first:'M5 5v14m14 0L9 12l10-7z',last:'M19 5v14M5 5l10 7-10 7z',
 back:'m15 5-7 7 7 7',next:'m9 5 7 7-7 7',
 play:'M7 4v16l13-8z',pause:'M6 5h4v14H6zm8 0h4v14h-4z',
 check:'m4 12 5 5L20 6',repeat:'M4 10a8 8 0 1 1 1 7M4 4v6h6'
};
const icon=k=>'<svg width="20" height="20" aria-hidden="true" viewBox="0 0 24 24" fill="'+(['play','pause'].includes(k)?'currentColor':'none')+'" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[k]+'"/></svg>';
document.querySelectorAll('[data-icon]').forEach(e=>e.innerHTML=icon(e.dataset.icon));
const fa=x=>String(x).replace(/\d/g,d=>'۰۱۲۳۴۵۶۷۸۹'[d]).replace(/\./g,'٫');
const fmt=(x,n=4)=>x==null?'—':fa(x!==0&&(Math.abs(x)<.0001||Math.abs(x)>1e5)?x.toExponential(2):+x.toPrecision(n));
const ltr=s=>'<bdi dir="ltr">'+s+'</bdi>';
const colors=['#7bc9ff','#ffac6a','#c4aaff'],truth='#53dfbe',gold='#ffd76a',gray='#87a4b3';
const names=['مستقیم','بازگشتی','تاریخچهٔ واقعی'];
const nav=[...document.querySelectorAll('nav button')];
const key=(c,s,diamond=false)=>'<span class="key"><i class="dot '+(diamond?'diamond':'')+'" style="--color:'+c+'"></i>'+s+'</span>';
const metric=(name,value,c='#fff')=>'<div>'+name+'<b style="color:'+c+'">'+value+'</b></div>';
const note=(s,warn=false)=>'<div class="note '+(warn?'orange':'')+'">'+icon(warn?'repeat':'info')+'<span>'+s+'</span></div>';
const option=(id,name)=>'<option value="'+id+'">'+name+'</option>';
const range=(a,b)=>Array.from({length:Math.max(0,b-a+1)},(_,i)=>a+i);
const mean=arr=>arr.reduce((s,v)=>s+v,0)/arr.length;
const mse=(a,b)=>mean(b.slice(0,10).map((v,i)=>(a[i]-v)**2));
let mode=1, gen=60, turn=1, dim=0, focus=false, view='line', timer=null, selected=-1;
let scene,actual,paths,err,old,points,frames,chart;
const isElite=()=>mode===4, isCompare=()=>mode===3;
const prefix=i=>(old&&(i===1||i===2))?1:50;
const current=()=>isElite()?turn:gen;
const lower=()=>isElite()?1:prefix(mode);
const upper=()=>isElite()?50:100;
function loadScene(){
 scene=recordings[[$('algo').value,$('func').value,$('inst').value].join('-')];
 if(!isElite())old=$('version').value==='old';
 actual=[null,...scene.actual];
 paths=scene[old?'old':'new'].map((series,i)=>[...actual.slice(0,prefix(i)+1),...series]);
 err=paths.map((series,i)=>series.map((z,t)=>t>prefix(i)?mse(z,actual[t]):null));
 points=scene.actual.slice(0,50).concat(scene.elite.map(t=>t.point));
 let mem=range(0,49);
 frames=scene.elite.map((step,i)=>{
   const best=Math.min(...mem.map(j=>cost(j)));
   const accept=cost(50+i)<cost(step.worst);
   const record=cost(50+i)<best;
   const frame={...step,mem,best,record,accept,after:Math.min(cost(50+i),best)};
   if(accept)mem=mem.filter(j=>j!==step.worst).concat(50+i);
   return frame;
 });
 $('sample').textContent='اجرای '+fa(scene.run)+'  ·  ۱۰ بُعد';
}
const cost=j=>points[j][10];
const gap=j=>cost(j)-scene.optimum;
const tag=j=>j<50?'G'+(j+1):'P'+(j-49);
function describeTest(){
 const start=prefix(mode), t=gen, direct=mode===0, recursive=mode===1;
 const last=direct?50:Math.max(start,t-1), first=old?1:last-49;
 const nr=recursive?Math.max(0,Math.min(last,start)-first+1):last-first+1;
 const np=last-first+1-nr;
 const caption=direct?'۵۰ خروجی در یک فراخوانی':recursive?'پیش‌بینی، ورودی بعدی است':'هر بار یک نقطهٔ واقعی';
 const body=direct?'مدل ۵۰ نقطهٔ اول را می‌بیند و یک‌جا نقاط ۵۱ تا ۱۰۰ را می‌سازد. پخش، مقایسه با مسیر واقعی را جلو می‌برد.':
  recursive?'از '+fa(start)+' نقطهٔ واقعی شروع می‌کنیم. مدل با پیش‌بینی خودش ادامه می‌دهد و خطای هر گام می‌تواند روی گام بعد اثر بگذارد.':
  'مدل اول پیش‌بینی می‌کند. بعد نقطهٔ واقعی همان نسل را به تاریخچه می‌دهیم تا خطای پیش‌بینی وارد گام بعد نشود.';
 let tokens='';
 for(let i=1;i<=100;i++){
   const cls=i<first?'dropped':i<=last?(recursive&&i>start?'pred':'truth'):i===t&&t>start?'target':'';
   tokens+='<i class="'+cls+'" title="نسل '+fa(i)+'"></i>';
 }
 const msg=direct?'ورودی مدل ثابت است. هیچ‌کدام از خروجی‌ها دوباره وارد مدل نمی‌شوند.':
 t===start?'هنوز پیش‌بینی نکرده‌ایم. اولین خروجی برای نسل '+fa(start+1)+' است.':
 t===100?'مسیر تمام شد. برای مقایسهٔ هر سه روش روی نسل‌های ۵۱ تا ۱۰۰، کلید ۴ را بزن.':
 'برای پیش‌بینی نسل '+fa(t+1)+'، '+(recursive?'خروجی مدل':'نقطهٔ واقعی')+' در نسل '+fa(t)+' را وارد می‌کنیم.'+(!old?' نسل '+fa(first)+' از پنجره خارج می‌شود.':'');
 $('panel').innerHTML='<div class="eyebrow">تست '+fa(mode+1)+' · '+names[mode]+'</div><h2>'+caption+'</h2><p>'+body+'</p>'+
 '<div class="flow"><div class="between"><strong>ورودی مدل</strong><span class="small">نسل '+fa(first)+(first===last?'':' تا '+fa(last))+'</span></div>'+
 '<div class="tokens" aria-hidden="true">'+tokens+'</div><div class="tokensKey">'+key('#13a085',fa(nr)+' واقعی')+key('#eb883b',fa(np)+' پیش‌بینی')+(first>1?key('#bac8cb','خارج‌شده'):'')+'</div></div>'+note(msg,recursive&&t>start&&t<100);
 const nums=err[mode].slice(start+1,t+1);
 $('metrics').innerHTML=metric('فراخوانی مدل',fa(direct?1:t-start))+metric('خطای همین نسل',fmt(nums[nums.length-1]),colors[mode])+metric('میانگین خطا تا اینجا',fmt(nums.length?mean(nums):null));
 $('caption').textContent='خطای MSE روی ۱۰ مختصات اصلی همین اجرا محاسبه شده است. '+(old?'وزن دورهٔ '+fa(scene.checkpoint.split('_').pop())+' از بایگانی مقاله استفاده شده است.':'مدل جدید از پنجرهٔ متحرک ۵۰ نقطه‌ای استفاده می‌کند.');
}
function describeCompare(){
 const avg=err.map(v=>gen>50?mean(v.slice(51,gen+1)):null);
 const max=Math.max(...avg,1e-14);
 const bars=avg.map((v,i)=>'<button data-mode="'+i+'"><span>'+names[i]+'<b dir="ltr">'+fmt(v)+'</b></span><i style="--color:'+['#2687bf','#e88539','#9667d7'][i]+';width:'+100*v/max+'%"></i></button>').join('');
 $('panel').innerHTML='<div class="eyebrow">یک مسیر · سه روش</div><h2>کدام پیش‌بینی نزدیک‌تر است؟</h2><p>برای مقایسهٔ یکسان، خطا را فقط از نسل ۵۱ به بعد میانگین می‌گیریم.'+(old?' تست‌های ۲ و ۳ از نسل اول شروع شده‌اند.':' هر سه روش ۵۰ نقطهٔ اول را دیده‌اند.')+'</p>'+
 '<div class="flow"><strong>میانگین خطا تا نسل '+fa(gen)+'</strong><div class="comp">'+bars+'</div></div>'+
 note(gen===50?'یک گام جلو برو تا اولین خطا را ببینی.':'در این بازه، کمترین خطا برای '+avg.map((v,i)=>v===Math.min(...avg)?names[i]:'').filter(Boolean).join(' و ')+' است. با انتخاب هر سطر، ورودی همان تست را ببین.');
 $('metrics').innerHTML=names.map((name,i)=>metric(name+' · این نسل',fmt(gen>50?err[i][gen]:null),colors[i])).join('');
 $('caption').textContent='MSE در ۱۰ بُعد برای یک مسیر واقعی آزمون است. میانگین‌های کل مقاله در گزارش نتایج آمده‌اند.';
}
function describeElite(){
 const f=frames[turn-1],q=49+turn;
 const decision=f.record?'رکورد جدید':f.accept?'پذیرش بدون تغییر رکورد':'رد پیشنهاد';
 const info=f.accept?'پیشنهاد از '+ltr(tag(f.worst))+' بهتر است. آن نقطه حذف و '+ltr(tag(q))+' به انتهای حافظه اضافه می‌شود.':
 'پیشنهاد از بدترین نقطه بهتر نیست. حافظه ثابت می‌ماند و مدل قطعی دوباره همان نقطه را پیشنهاد می‌دهد.';
 const cells=f.top.map((id,i)=>'<button data-rank="'+i+'" aria-pressed="'+(selected===i)+'" title="رتبه '+fa(i+1)+' · فاصله از بهینه '+fmt(gap(id),6)+'">'+tag(id)+'<small>'+(f.weights[i]>=0?'+':'')+f.weights[i].toFixed(3)+'</small></button>').join('');
 const detail=selected<0?'برچسب G برای نسل و P برای پیشنهاد است. عدد زیر هر نقطه وزن آن است.':ltr(tag(f.top[selected]))+' · رتبهٔ '+fa(selected+1)+' · فاصله از بهینه '+ltr(fmt(gap(f.top[selected]),6));
 const memory=f.mem.map(j=>'<i class="'+(f.top.includes(j)?'truth':j===f.worst?'pred':'')+'" title="'+tag(j)+'"></i>').join('');
 $('panel').innerHTML='<div class="between"><div class="eyebrow">حافظهٔ ۵۰ نقطه‌ای</div><button class="small" id="reject" title="DE · F3 · نمونه ۹ · گام ۲۱">نمونهٔ رد پیشنهاد ↗</button></div><h2>'+decision+'</h2>'+
 '<p>مدل از بهترین نقطه شروع می‌کند و با جمع وزن‌دار اختلاف ۱۰ نقطهٔ برتر با آن، یک نقطه می‌سازد.</p>'+
 '<div><div class="between small"><b>پیش از تصمیم</b><span>از بالا چپ به پایین راست</span></div><div class="tokens" style="grid-template-columns:repeat(10,1fr)">'+memory+'</div>'+
 '<div class="between"><strong>۱۰ نقطهٔ برتر</strong><span class="small">به ترتیب کیفیت</span></div><div class="rank">'+cells+'</div><div class="small">'+detail+'</div></div>'+note(info,!f.accept);
 $('metrics').innerHTML=metric('بدترین حافظه',fmt(gap(f.worst),5),'#ff9695')+metric('پیشنهاد '+tag(q),fmt(gap(q),5),colors[1])+metric('بهترین پس از تصمیم',fmt(f.after-scene.optimum,5),gold);
 $('caption').textContent='فاصله از بهینه را نشان می‌دهیم. عدد کوچک‌تر بهتر است. هر پیشنهاد یک ارزیابی تابع هزینه دارد.';
}
function drawGraph(){
 const host=$('graph'),W=host.clientWidth,H=host.clientHeight;
 const L=57,R=W-20,T=18,B=H-31;
 const elite=isElite(),comp=isCompare(),xy=view==='xy',error=view==='error',progress=view==='progress';
 const t=current(),start=lower(),modes=comp?[0,1,2]:[mode];
 if(!elite&&!comp&&view==='line'){
   const label=(title,value)=>title+' '+ltr('<b>'+fmt(value,5)+'</b>');
   $('legend').innerHTML=(start===50?key(gray,'تاریخچه'):'')+
    key(truth,label('واقعی',actual[t][dim]))+
    key(colors[mode],label('پیش‌بینی',t>start?paths[mode][t][dim]:null),true);
 }
 const f=frames[turn-1],q=49+turn,d2=(dim+1)%10;
 let lo=progress?0:comp?50:focus?Math.max(1,start,t-16):1,hi=progress?50:focus?Math.min(100,Math.max(lo+16,t+4)):100;
 let coords=[],series=[],svg='',highlights=[],hits=[];
 const push=(list,col,width=2,dash='',opacity=1,mark=false)=>{coords.push(...list);series.push({list,col,width,dash,opacity,mark})};
 const pair=(z,i)=>xy?[z[dim],z[d2]]:[i,z[dim]];
 const marker=(p,c,kind,desc,r=5)=>{highlights.push({p,c,kind,desc,r});coords.push(p)};
 $('tip').hidden=true;
 if(elite){
   if(progress){
     const idx=range(1,t);
     const best=[[0,frames[0].best-scene.optimum],...idx.map(i=>[i,frames[i-1].after-scene.optimum])];
     const trials=idx.map(i=>[i,gap(49+i)]);
     coords.push(...frames.map((v,i)=>[i+1,gap(50+i)]),[50,frames[49].after-scene.optimum]);
     push(trials,colors[1],1.6,'4 4',.85,true);push(best,gold,2.7);
     marker(trials[trials.length-1],colors[1],'diamond','پیشنهاد');marker(best[best.length-1],gold,'dot','بهترین');
   }else{
     const z=j=>pair(points[j]);
     if(!focus)for(const j of f.mem)if(!f.top.includes(j)&&j!==f.worst)marker(z(j),gray,'plain',tag(j),3.7);
     if(!focus)marker(z(f.worst),'#ff9695','cross','بدترین · '+tag(f.worst),7);
     const from=z(f.top[0]);
     for(const [i,j] of f.top.entries()){
       if(i)push([from,z(j)],truth,selected===i?2.6:1,'',selected===i?.95:.28);
       marker(z(j),truth,'dot','رتبه '+fa(i+1)+' · '+tag(j),selected===i?8:4.7);
     }
     if(selected>0){
       const end=z(f.top[selected]),shift=from.map((v,i)=>v+(end[i]-v)*f.weights[selected]);
       push([from,shift],'#fff',3.3);marker(shift,'#fff','dot','اثر وزن',3.7);
     }
     push([from,z(q)],colors[1],2,'5 4');
     marker(from,gold,'star','بهترین حافظه · '+tag(f.top[0]),10);
     marker(z(q),colors[1],'diamond','پیشنهاد · '+tag(q),7);
   }
 }else{
   const i0=comp?50:prefix(mode);
   if(!error){
     const history=range(lo,Math.min(hi,i0)).map(i=>pair(actual[i],i));
     const real=range(Math.max(lo,i0),Math.min(hi,t)).map(i=>pair(actual[i],i));
     if(!xy)push(range(Math.max(lo,t),hi).map(i=>pair(actual[i],i)),truth,1.5,'3 6',.3);
     push(history,gray,1.8,'',.9,true);push(real,truth,2.4,'',1,true);
     marker(real[real.length-1]||history[history.length-1],truth,'dot','واقعی',5.7);
   }
   for(const i of modes){
     const begin=Math.max(lo,i0+(error||comp&&prefix(i)===1?1:0));
     const get=j=>error?[j,err[i][j]]:pair(paths[i][j],j);
     const list=range(begin,Math.min(t,hi)).map(get);
     if(!xy)coords.push(...range(begin,hi).map(get));
     if(i===0&&!comp&&!error)push(range(Math.max(lo,t),hi).map(get),colors[i],1.7,'4 4',.55);
     push(list,colors[i],comp?2:2.5,i===2?'5 3':'',1,true);
     if(list.length&&t>i0)marker(list[list.length-1],colors[i],'diamond',names[i],5.8);
   }
 }
 if(!coords.length)coords.push([0,0],[1,1]);
 const bounds=arr=>[Math.min(...arr),Math.max(...arr)];
 let [y0,y1]=bounds(coords.map(p=>p[1]));
 if(error||progress)y0=0;
 let dy=y1-y0||Math.max(Math.abs(y0)*.05,1e-7);
 if(xy){
   [lo,hi]=bounds(coords.map(p=>p[0]));
   const unit=Math.max((hi-lo)/(R-L),dy/(B-T))*1.18;
   const mid=(lo+hi)/2,cy=(y0+y1)/2;
   lo=mid-unit*(R-L)/2;hi=mid+unit*(R-L)/2;
   y0=cy-unit*(B-T)/2;y1=cy+unit*(B-T)/2;
 }else{
   y1+=dy*.1;if(!error&&!progress)y0-=dy*.1;
 }
 const X=x=>L+(x-lo)*(R-L)/(hi-lo),Y=y=>B-(y-y0)*(B-T)/(y1-y0);
 const line=(x,y,u,v,c,dash='',w=1)=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'"/>';
 const text=(x,y,s,c='#aec3cd',anchor='middle')=>'<text x="'+x+'" y="'+y+'" fill="'+c+'" text-anchor="'+anchor+'">'+s+'</text>';
 if(!xy&&!error&&!progress&&lo<start){
   svg+='<rect x="'+L+'" y="'+T+'" width="'+(X(start)-L)+'" height="'+(B-T)+'" fill="#87a4b3" opacity=".09"/>';
   svg+=line(X(start),T,X(start),B,'#87a4b3','4 4');
   if(X(start)-L>90)svg+=text((L+X(start))/2,T-4,'تاریخچهٔ واقعی');
 }
 const steps=W<550?4:6;
 const axisFmt=(v,span)=>span<.0001?fmt(v,5):fa(+v.toFixed(Math.min(7,Math.max(1,2-Math.floor(Math.log10(span))))));
 for(let k=0;k<=4;k++){
   const v=y0+(y1-y0)*k/4,b=Y(v);
   svg+=line(L,b,R,b,'#294554')+text(L-9,b+4,axisFmt(v,y1-y0),'#adc4ce','end');
 }
 for(let k=0;k<=steps;k++){
   let x=lo+(hi-lo)*k/steps;
   if(!xy)x=Math.round(x);
   svg+=line(X(x),T,X(x),B,'#254351','2 5')+text(X(x),B+20,xy?axisFmt(x,hi-lo):fa(x));
 }
 if(!xy){
   const cx=X(t);
   svg+=line(cx,T,cx,B,'#c7e4ea','4 4',1.2);
   if(!elite&&!comp&&!error&&t>start){
     svg+=line(cx,Y(actual[t][dim]),cx,Y(paths[mode][t][dim]),colors[mode],'3 3',2.4);
   }
   svg+='<rect x="'+(cx-17)+'" y="0" width="34" height="19" rx="5" fill="#cee4e6"/>'+text(cx,14,fa(t),'#102a38');
 }
 function dot(x,y,r,c,stroke='none'){
   return '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" stroke="'+stroke+'" stroke-width="1.5"/>';
 }
 for(const s of series){
   if(!s.list.length)continue;
   const list=s.list.map(([x,y])=>[X(x),Y(y)]);
   svg+='<g opacity="'+s.opacity+'"><polyline points="'+list.map(z=>z.join(',')).join(' ')+'" fill="none" stroke="'+s.col+'" stroke-dasharray="'+s.dash+'" stroke-width="'+s.width+'" stroke-linecap="round" stroke-linejoin="round"/>';
   if(s.mark)for(const [x,y] of list)svg+=dot(x,y,xy?2:1.55,s.col);
   svg+='</g>';
 }
 for(const {p,c,kind,desc,r} of highlights){
   const x=X(p[0]),y=Y(p[1]);
   hits.push({x,y,label:desc+' · '+ltr(fmt(p[0],6)+' , '+fmt(p[1],6))});
   if(kind==='diamond'||kind==='star'){
     const n=kind==='star'?10:4;
     const pts=range(0,n-1).map(i=>{
       const angle=2*Math.PI*i/n,rad=n===10&&i%2?r*.48:r;
       return [x+rad*Math.sin(angle),y-rad*Math.cos(angle)].join(',');
     });
     svg+='<polygon points="'+pts.join(' ')+'" fill="'+c+'" stroke="#0c2532" stroke-width="1.5"/>';
   }else if(kind==='cross'){
     svg+=line(x-r,y-r,x+r,y+r,c,'',2.8)+line(x+r,y-r,x-r,y+r,c,'',2.8);
   }else svg+=dot(x,y,r,c,'#102a38');
 }
 $('svg').innerHTML=svg;
 $('svg').setAttribute('aria-label',$('chartTitle').textContent);
 chart={hits,xy,lo,hi,L,R,W,H};
}
function setControls(){
 nav.forEach((b,i)=>b.setAttribute('aria-pressed',mode===i));
 $('version').disabled=isElite();
 if(isElite())$('version').value='new';
 else $('version').value=old?'old':'new';
 const opts=isElite()?[['xy','نقشهٔ نقاط'],['progress','روند بهترین جواب']]:
  [['line','مسیر در زمان'],['xy','مسیر دوبعدی'],['error','خطای هر نسل']];
 $('axis').innerHTML=opts.map(z=>option(...z)).join('');
 $('axis').value=view;
 $('coord').hidden=view==='error'||view==='progress';
 $('coord').innerHTML=range(1,10).map(i=>option(i-1,'X'+i+(view==='xy'?' × X'+(i%10+1):''))).join('');
 $('coord').value=dim;
 $('coord').dir='ltr';
 $('focus').hidden=isElite()?view!=='xy':view==='xy';
 $('focus').textContent=focus?'نمای کامل':isElite()?'بزرگ‌نمایی ۱۰ برتر':'بزرگ‌نمایی';
 $('focus').setAttribute('aria-pressed',focus);
 $('chartTitle').textContent=isElite()?(view==='xy'?'حافظه و نقطهٔ پیشنهادی':'فاصله از بهینه در هر ارزیابی'):
 view==='error'?'میانگین مربع خطای ۱۰ بُعد':view==='xy'?'مسیر در دو بُعد':'مختصات نقطه در هر نسل';
 $('legend').innerHTML=isElite()?(view==='xy'?
   (focus?'':key(gray,'حافظه')+key('#ff9695','بدترین ×'))+key(truth,'۱۰ برتر')+key(gold,'بهترین ★')+key(colors[1],'پیشنهاد',true):
   key(gold,'بهترین تا اینجا')+key(colors[1],'پیشنهاد',true)):
   (view==='error'?'':(isCompare()||lower()===1?'':key(gray,'تاریخچه'))+key(truth,'واقعی'))+
   (isCompare()?[0,1,2]:[mode]).map(i=>key(colors[i],isCompare()?names[i]:'پیش‌بینی مدل',true)).join('');
}
function draw(){
 if(isElite())describeElite();else if(isCompare())describeCompare();else describeTest();
 const val=current(),min=lower(),max=upper();
 $('clock').textContent=(isElite()?'پیشنهاد ':'نسل ')+fa(val)+' از '+fa(max);
 $('seek').min=min;$('seek').max=max;$('seek').value=val;
 $('seek').style.setProperty('--progress',100*(val-min)/(max-min)+'%');
 $('min').textContent=fa(min);$('max').textContent=fa(max);
 $('back').disabled=$('start').disabled=val===min;
 $('next').disabled=$('end').disabled=val===max;
 drawGraph();
}
function move(v){
 v=Math.max(lower(),Math.min(upper(),v));
 if(isElite()){turn=v;selected=-1}else gen=v;
 if(v===upper())stop();
 draw();
}
function switchMode(i){
 stop();
 const wasElite=isElite();
 mode=i;focus=false;selected=-1;
 if(isElite())view='xy';
 else if(wasElite||isCompare())view=isCompare()?'error':'line';
 setControls();move(current());playButton();
}
function playButton(){
 $('play').innerHTML=icon(timer?'pause':current()===upper()?'repeat':'play');
 $('play').title=timer?'مکث':current()===upper()?'پخش از ابتدا':'پخش';
 $('play').setAttribute('aria-label',$('play').title);
}
function stop(){clearInterval(timer);timer=null;playButton()}
function toggle(){
 if(timer){stop();return}
 if(current()===upper())move(lower());
 timer=setInterval(()=>move(current()+1),(isElite()?1100:410)/Number($('speed').value));playButton();
}
$('start').onclick=()=>seek(lower());$('end').onclick=()=>seek(upper());
$('back').onclick=()=>seek(current()-1);$('next').onclick=()=>seek(current()+1);
$('play').onclick=toggle;
function seek(n){stop();move(n);playButton()}
$('seek').oninput=e=>seek(+e.target.value);
$('speed').onchange=()=>{if(timer){stop();toggle()}};
nav.forEach((b,i)=>b.onclick=()=>switchMode(i));
for(const id of ['algo','version','func','inst'])$(id).onchange=()=>{
 stop();loadScene();
 focus=false;selected=-1;setControls();move(current());playButton();
};
$('coord').onchange=()=>{dim=+$('coord').value;drawGraph()};
$('axis').onchange=()=>{view=$('axis').value;focus=false;setControls();drawGraph()};
$('focus').onclick=()=>{focus=!focus;setControls();drawGraph()};
$('panel').onclick=e=>{
 const b=e.target.closest('button');if(!b)return;
 if(b.dataset.mode!==undefined)switchMode(+b.dataset.mode);
 if(b.dataset.rank!==undefined){
   stop();selected=selected===+b.dataset.rank?-1:+b.dataset.rank;
   view='xy';focus=true;setControls();draw();
 }
 if(b.id==='reject'){
   $('algo').value='DE';$('func').value=3;$('inst').value=9;$('algo').onchange();
   view='xy';setControls();seek(frames.findIndex(f=>!f.accept)+1);
 }
};
function pointer(e){
 const rect=$('graph').getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top;
 const {lo,hi,L,R}=chart;
 return {x,y,t:Math.round(Math.min(hi,Math.max(lo,lo+(x-L)/(R-L)*(hi-lo))))};
}
$('graph').onpointermove=e=>{
 const {x,y,t}=pointer(e);
 let s='';
 if(chart.xy){
   let best=17;
   for(const hit of chart.hits){
     const distance=Math.hypot(x-hit.x,y-hit.y);
     if(distance<=best){s=hit.label;best=distance}
   }
 }else if(isElite()){
   if(t<=turn)s='ارزیابی '+fa(t)+' · بهترین '+ltr(fmt((t?frames[t-1].after:frames[0].best)-scene.optimum,6))+(t?'<br>پیشنهاد '+ltr(fmt(gap(t+49),6)):'');
 }else{
   s='نسل '+fa(t);
   if(view!=='error')s+='<br>واقعی '+ltr(fmt(actual[t][dim],6));
   for(const i of isCompare()?[0,1,2]:[mode])if(t>prefix(i)&&(t<=gen||mode===0&&view!=='error'))
     s+='<br>'+names[i]+' '+ltr(fmt(view==='error'?err[i][t]:paths[i][t][dim],6));
 }
 const tip=$('tip');tip.hidden=!s;tip.innerHTML=s;
 tip.style.left=Math.max(0,Math.min(x+15,chart.W-tip.offsetWidth))+'px';
 tip.style.top=Math.max(0,Math.min(y+15,chart.H-tip.offsetHeight))+'px';
};
$('graph').onpointerleave=()=>$('tip').hidden=true;
$('graph').onclick=e=>{if(!chart.xy)seek(pointer(e).t)};
$('help').onclick=()=>{stop();$('guide').showModal()};
$('close').onclick=()=>$('guide').close();
$('full').onclick=async()=>{
 try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}
 catch{$('caption').textContent='برای تمام‌صفحه شدن مرورگر کلید F11 را بزن.'}
};
document.addEventListener('keydown',e=>{
 if(e.ctrlKey||e.altKey||e.metaKey||$('guide').open)return;
 if(e.target.tagName==='SELECT'&&['ArrowUp','ArrowDown','ArrowLeft','ArrowRight',' '].includes(e.key))return;
 if(e.code==='Space'){e.preventDefault();toggle()}
 if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();seek(current()+(e.key==='ArrowRight'?1:-1))}
 if(e.key==='Home'||e.key==='End'){e.preventDefault();seek(e.key==='Home'?lower():upper())}
 if(/^[1-5]$/.test(e.key))switchMode(+e.key-1);
 if(e.key.toLowerCase()==='f')$('full').click();
 if(e.key==='?')$('help').click();
});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
loadScene();setControls();draw();playButton();
if(typeof ResizeObserver==='function')new ResizeObserver(drawGraph).observe($('graph'));
else window.addEventListener('resize',drawGraph);
