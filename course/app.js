'use strict';
const $=id=>document.getElementById(id);
const db=JSON.parse($('data').textContent);
const pages=Object.keys(db.docs).sort();
const interact=[
  ['home','开始学习','⌂'],['replay','拆解动作块','▶'],...(db.forward?[['forward','算一次前向','Σ']]:[]),...(db.attention?[['attention','查询与遮挡','▧']]:[]),['results','40 个任务','▥'],
  ['train','训练与部署','↗'],['jepa','JEPA 对照','◈'],...(db.budget && db.motion?[['video','视频与关节历史','◫']]:[]),
  ...(db.closedDelay?[['timing','输入滞后实验','◷']]:[]),...(db.branches?[['branches','四种未来','⑷']]:[]),...(db.contact?[['contact','抓放与标定','◎']]:[]),...(db.roles?[['roles','两句换颜色','⇄']]:[]),['industry','工位测算','∑'],['papers','检索文献','⌕'],['quiz','逐章自测','?']
];
const e=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=(a,b,d=1)=>(100*a/b).toFixed(d)+'%';
const fmt=(v,d=0)=>Number(v).toLocaleString('zh-CN',{maximumFractionDigits:d});
const signed=(v,d=2)=>(v>0?'+':'')+v.toFixed(d);
const tags=['空间 · Spatial','对象 · Object','目标 · Goal','长程 · 10'];
const options=(list,selected)=>list.map(([x,y])=>`<option value="${e(x)}"${String(x)===String(selected)?' selected':''}>${e(y)}</option>`).join('');
const chapter=(id,text)=>db.docs[id]?`<a href="#read-${id}">${text||db.docs[id].title} ↗</a>`:'';
const header=(top,title,sub)=>`<section class="intro"><div class="overline">${top}</div><h1>${title}</h1><p class="lead">${sub}</p></section>`;
const controls=(label,id,values,selected)=>`<label>${label}<select id="${id}">${options(values,selected)}</select></label>`;
function get(key,defaultValue) {try{return JSON.parse(localStorage.getItem('micro-vla-lab.v1.'+key))??defaultValue;}catch{return defaultValue}}
function save(key,v){try{localStorage.setItem('micro-vla-lab.v1.'+key,JSON.stringify(v));}catch{}}
let read=new Set(get('chapters',[]).filter(k=>pages.includes(k)));
let current='';
function color(v){document.documentElement.dataset.mode=v;$('theme').textContent=v==='night'?'☼':'◐';$('theme').setAttribute('aria-pressed',v==='night');}
color(get('theme','light'));
$('theme').onclick=()=>{let x=document.documentElement.dataset.mode==='night'?'light':'night';color(x);save('theme',x)};
function toggleMenu(v){$('sidebar').classList.toggle('shown',v);$('veil').hidden=!v;$('menu').setAttribute('aria-expanded',v)}
$('menu').onclick=()=>toggleMenu(!$('sidebar').classList.contains('shown'));
$('veil').onclick=()=>toggleMenu(false);
document.addEventListener('keydown',ev=>{if(ev.key==='Escape')toggleMenu(false)});
$('sidebar').onclick=ev=>{if(ev.target.closest('a'))toggleMenu(false)};
function menu(){
  let nav=(id,title,icon,done=false)=>`<a href="#${id}" ${current===id?'aria-current="page"':''}><span>${icon}</span>${title}${done?'<b aria-label="已读">✓</b>':''}</a>`;
  let labels={'00':'入门与方法','04':'复现与研究','08':'硬件与部署','10':'预测与应用','13':'对照研究与扩展','19':'从录像到闭环'};
  $('sidebar').innerHTML=`<div class="navgroup">实验台</div>${interact.map(a=>nav(...a)).join('')}
   <div class="progress"><span>学习进度</span><strong>${read.size} / ${pages.length}</strong><progress max="${pages.length}" value="${read.size}" aria-label="已读章节"></progress></div>
   ${pages.map(k=>(labels[k]?`<div class="navgroup">${labels[k]}</div>`:'')+nav('read-'+k,db.docs[k].title,k,read.has(k))).join('')}
   <p class="small">进度仅保存在本浏览器<br>本地实验 · 2026.12</p>`;
  let now=$('sidebar').querySelector('a[aria-current]');
  if(now&&now.offsetTop+60>$('sidebar').clientHeight)$('sidebar').scrollTop=now.offsetTop-180;
}
function home(){
  const final8=db.results.models.find(m=>m.tag==='local40');
  const next=pages.find(k=>!read.has(k))||'00';
  const topics=[
    ['01 / 第一个小时','从桌上的黑碗学控制','对齐语言、两路图像和 7 个控制量。把第 42 步的指令与夹爪动作对起来。','replay','打开动作回放'],
    ['02 / 论文与复现','为什么 12.4M 能做抓取','沿着真实双摄输入，算一次视觉、语言和动作的前向过程。把同一帧交给不同训练步数的权重。',db.forward?'forward':'results',db.forward?'动手算图 2':'比较任务结果'],
    ['03 / 研究与实验','预测得准，动作会更好吗','看 5 个种子、8 组方法在真实机械臂示范上的误差，先尝试推翻自己的判断。','jepa','进入 JEPA 实验'],
    ['04 / 从仿真到桌面','把第一只小臂装起来','选择打印件、电机与相机，检查量规、供电和限位。动作头需要按真实关节重训。','read-08','查阅物料与装配']
  ];
  $('main').innerHTML=`<section class="hero">
   <div class="hello"><div class="overline">MICROVLA　/　入门实验课</div>
     <h1>机械臂怎样<br>听懂一句话<span>？</span></h1>
     <p>从 4 秒钟的黑碗抓取开始，看懂微型视觉语言动作模型，自己训练一个能在仿真里行动的策略。</p>
     <div class="row"><a class="btn prime" href="#read-${next}">${read.size&&read.size<pages.length?'继续学习 · '+next:'从第一小时开始'} →</a>
     <a class="btn" href="#replay">▶ 动作回放</a></div></div>
   <a class="photo" href="#replay" aria-label="进入双摄回放"><img alt="LIBERO 实测中第三次重规划时的外部与腕部画面" src="${db.clips[0].frames[2]}"><div class="camlabels"><span>桌面相机</span><span>腕部相机</span></div>
   <div class="film"><span>▶</span>　LIBERO / 仿真录像　<span>80 步 · 20 Hz</span></div></a></section>
   <div class="strip">
   ${[[pages.length,'章课程'],[db.papers.length,'项文献与资源'],[db.results.models.length*2000,'个回合 · 完整评测'],[fmt(db.train.at(-1)[0]),'步 · 本机训练记录']].map(([v,l])=>`<div><strong>${typeof v==='number'?fmt(v):v}</strong>${l}</div>`).join('')}
   </div>
   <div class="line"><h2>从哪里开始</h2>${chapter('02','八周路线与两周进阶')}</div>
   <div class="cards">${topics.filter(x=>!x[3].startsWith('read-')||db.docs[x[3].slice(5)]).map(([k,t,d,id,c])=>`<a class="card" href="#${id}"><span class="overline">${k}</span><h3>${t}</h3><p>${d}</p><b>${c} ↗</b></a>`).join('')}</div>
   <aside class="note"><strong>先认清数字的归属</strong><p>四页原文给出 90.2%。本机使用作者后续发布的 seqGRU，在外部机位裁剪下完成 1,880 / 2,000。独立的 8 查询训练沿用 400,000 步的学习率计划，${final8?`本轮按预算停在 40,000 步，完整评测 ${fmt(final8.total)} / 2,000（${pct(final8.total,2000,2)}）。`:`目前页面记录到 ${fmt(db.train.at(-1)[0])} 步。`}三个对象的权重、结构或协议有差异。</p>${chapter('03','核对原文')}　${chapter('05','查看实测口径')}　<a href="#train">看训练曲线 ↗</a>${db.subgoals?'　<a href="#replay-mug">拆解一次长程失败 ↗</a>':''}</aside>
   <div class="line"><h2>课程目录</h2><a href="#papers">按主题读论文 ↗</a></div>
   <div class="chapterlist">${pages.map(k=>`<a href="#read-${k}"><span>${k}</span>${db.docs[k].title}<b>${read.has(k)?'✓':'›'}</b></a>`).join('')}</div>`;
}
function lesson(id){
  const doc=db.docs[id],i=pages.indexOf(id);
  const prev=pages[i-1],next=pages[i+1];
  const lab=['replay','replay','papers','results','train','results','papers','jepa','industry','train','jepa','jepa','industry','jepa','branches','contact','video','roles','attention','video','video'][+id];
  $('main').innerHTML=`<div class="line meta"><span>课程　/　${id}　/　${doc.title}</span><div><a href="#${lab}">${interact.find(t=>t[0]===lab)[1]} ↗</a>　<a href="${doc.file}" target="_blank">Markdown ↗</a></div></div>
   <article class="article">${doc.content}</article>
   <div class="lessonNav row">${prev?`<a class="btn" href="#read-${prev}">← ${db.docs[prev].title}</a>`:'<a class="btn" href="#home">← 课程首页</a>'}
   <a class="btn" href="#quiz-${id}">本章自测 ↗</a><button id="complete"></button>${next?`<a class="btn prime" href="#read-${next}">${db.docs[next].title} →</a>`:'<a class="btn prime" href="#home">返回首页 →</a>'}</div>`;
  function mark(){let b=$('complete');b.textContent=read.has(id)?'已学完 ✓ · 撤销':'标记本章已学完';b.setAttribute('aria-pressed',read.has(id));}
  mark();$('complete').onclick=()=>{if(read.has(id))read.delete(id);else read.add(id);save('chapters',Array.from(read));mark();menu();};
  document.querySelectorAll('.copy').forEach(btn=>btn.onclick=async()=>{
    const text=btn.nextElementSibling.textContent;
    try{await navigator.clipboard.writeText(text);btn.textContent='已复制'}catch{
      const range=document.createRange();range.selectNodeContents(btn.nextElementSibling);
      window.getSelection().removeAllRanges();window.getSelection().addRange(range);btn.textContent='已选中，请复制';
    }
    setTimeout(()=>btn.textContent='复制',2000);
  });
  for(let a of document.querySelectorAll('article a[href^="http"],article a[href$=".mp4"],article a[href*=".pdf"]')){
    a.target='_blank';a.rel='noopener noreferrer';
  }
  const hs=Array.from(document.querySelectorAll('article h2'));
  if(hs.length>=3){
    const contents=document.createElement('details');contents.className='toc';
    contents.innerHTML=`<summary>本章小节 · ${hs.length}</summary>`;
    hs.forEach(h=>{let b=document.createElement('button');b.textContent=h.textContent;b.onclick=()=>h.scrollIntoView({block:'start'});contents.appendChild(b)});
    document.querySelector('article h1')?.after(contents);
  }
}

function replay(initial=0){
  $('main').innerHTML=header('实验 01　/　LIBERO 控制','拆解一个动作块','拖动时间轴，比较当前画面和最近一次策略观测。点击矩阵中已执行的行，可以回到动作发出前。')+
  `<div class="row toolbar">${controls('任务录像','clip',db.clips.map((c,i)=>[i,c.title]),0)}
  <div id="clipInfo"></div><button id="event">跳到 t = 42</button></div>
  <div class="row" id="clipMatch"></div><p id="prompt" lang="en"></p>
  <div class="twocol trace">
    <section>
      <div class="viewer">
        <video id="movie" playsinline muted preload="auto" aria-label="双摄仿真记录，使用下方按键播放"></video>
        <img id="fallback" alt="视频解码不可用，显示本动作块起点的原始双摄观测" hidden>
        <div class="camlabels"><span>桌面相机</span><span>腕部相机</span></div>
      </div>
      <div id="stamp" class="line small"></div>
      <label for="scrub" class="sr">仿真动作序号</label><input type="range" id="scrub" min="0" value="0">
      <div class="row play">
        <button id="play" class="prime">▶ 播放</button>
        <button id="prev" aria-label="上一个动作">−1</button>
        <button id="next" aria-label="下一个动作">+1</button>
        <button id="replan">下一块 ›</button>
        <select aria-label="播放速度" id="speed">${options([[.25,'¼ 倍'],[.5,'½ 倍'],[1,'原速'],[1.5,'1.5 倍']],.5)}</select>
      </div>
      <section id="goalsR" class="goalsR" hidden>
        <div class="line"><strong id="statusR"></strong><span class="small">固定动作重放 · LIBERO</span></div>
        <div id="flagsR" class="row"></div>
        <div class="small">跳到条件变化的帧，观察它能否一直保持到结束。</div>
        <div id="changesR" class="row"></div>
      </section>
      <div class="note compact" id="sent"></div>
      <details class="fold" id="lastpic"><summary>最近一次规划时看到的原图</summary>
      <img id="still" alt="当前动作块第一步的未裁剪原始图像">
      <div id="lag" class="small"></div></details>
      <div id="hint" class="small"></div>
    </section>
    <section>
       <div class="line" id="block"></div>
       <div id="matrix" aria-label="模型原始动作值"></div>
       <div class="scale"><span>−1 负向</span><i></i><span>0</span><i></i><span>+1 正向</span></div>
       <p class="small">前三列为平移，后三列为旋转，G 为夹爪。这里显示反标准化后的原值，颜色在 ±1 饱和。灰色斜线标记已经终止、没有送出的行。</p>
    </section>
  </div>
  <aside class="note"><strong>一次推理，一段动作</strong><p>相机每步都能提供画面。这里的策略每隔 16 步才使用一次新观测，控制频率为仿真 20 Hz。视频每帧对应动作发出前的场景，最后还保留了一帧结束状态。矩阵、指令和状态来自同目录的 NPZ，显示时做了舍入。</p><div id="sources"></div></aside>`;
  let idx=0,clip,frame=-1,chunk=-1,usingStill=false,callback;
  const vid=$('movie');
  const cellColor=n=>`color-mix(in srgb,var(--${n>=0?'positive':'negative'}) ${Math.round(6+Math.min(Math.abs(n),1)*55)}%,var(--panel))`;
  const labels=['X','Y','Z','Rx','Ry','Rz','G'];
  function render(t){
    t=Math.min(clip.n,Math.max(0,t));
    if(frame===t)return;
    frame=t;$('scrub').value=t;
    let end=t===clip.n, q=Math.floor(Math.min(t,clip.n-1)/16),r=t%16, start=q*16;
    $('stamp').innerHTML=`<b>t = ${t} / ${clip.n}</b><span>${(t/20).toFixed(2)} s · ${usingStill?'静态观测':end?'终帧':'仿真时间'}</span>`;
    $('prev').disabled=t===0;$('next').disabled=end;$('replan').disabled=end;
    const goals=db.subgoals?.[clip.name];
    if(goals){
      const point=goals.changes.filter(item=>item.t<=t).at(-1);
      $('statusR').textContent=`当前满足 ${point.flags.filter(Boolean).length} / ${point.flags.length} 项`;
      $('flagsR').innerHTML=goals.labels.map((label,i)=>`<span class="tag ${point.flags[i]?'':'warn'}">${point.flags[i]?'✓':'未满足 ·'} ${e(label)}</span>`).join('');
      for(const b of $('changesR').querySelectorAll('button'))b.setAttribute('aria-pressed',Number(b.dataset.at)===t);
    }
    if(chunk!==q){
      chunk=q;
      $('matrix').innerHTML=`<div class="heat head"><b>#</b>${labels.map(l=>'<b>'+l+'</b>').join('')}</div>`+
      clip.pred[q].map((row,i)=>{
        const off=start+i>=clip.n;
        return `<button class="heat${off?' unused':''}" ${off?'disabled':''} data-t="${start+i}" title="t = ${start+i}${off?' · 未执行':''}">
        <b>${String(i+1).padStart(2,0)}</b>${row.map((v,d)=>`<span style="background:${cellColor(v)}" title="${labels[d]} ${v.toFixed(6)}">${v.toFixed(2)}</span>`).join('')}</button>`;
      }).join('');
      $('still').src=clip.frames[q];$('fallback').src=clip.frames[q];
    }
    for(let button of $('matrix').querySelectorAll('button'))button.classList.toggle('selected',Number(button.dataset.t)===t&&!end);
    $('block').innerHTML=`<b>第 ${q+1} / ${clip.pred.length} 块</b><span class="tag">${end?'已终止':`执行第 ${r+1} 行`}</span>`;
    $('lag').textContent=`这两张图取自 t = ${start}，距当前 ${(t-start)*50} ms。送进模型前，左图中心保留 90% 边长，右图保留全幅。`;
    if(end){
      $('sent').innerHTML=`<strong>${clip.success?'环境判定成功':'已到动作上限，未达标'}</strong><p>最后一帧不再发送动作。末块未执行 ${clip.pred.length*16-clip.n} 行。</p>`;
    }else{
      const a=clip.sent[t],v=clip.pred[q][r][6],s=clip.state[t];
      $('sent').innerHTML=`<div class="line"><strong>发给仿真器 · ${a[6]>0?'闭合':'打开'}夹爪</strong><span class="small">G ${signed(v,4)} → ${signed(a[6],0)}</span></div>
       <div class="numbers">${a.map((v,i)=>`<div>${labels[i]}<b>${v.toFixed(3)}</b></div>`).join('')}</div>
       <div class="small">${r===0?'本步重新看图。':`沿用 ${r*50} ms 前的观测。`}${start+16<clip.n?`下一次重规划在 t = ${start+16}。`:'本回合内不会再重规划。'}</div>
       <div class="small">当前末端位置 (m)　${s.slice(0,3).map(v=>v.toFixed(3)).join('　')}</div>`;
    }
  }
  function pause(){vid.pause();$('play').textContent='▶ 播放'}
  function seek(t){pause();t=Math.min(clip.n,Math.max(0,t));render(t);if(!usingStill&&vid.readyState>=1)vid.currentTime=(t+.1)/20;}
  function begin(){
    const update=(_,meta)=>{
      if(!vid.isConnected||vid.paused||vid.ended)return;
      render(Math.floor((meta?.mediaTime??vid.currentTime)*20+1e-4));
      callback=vid.requestVideoFrameCallback?vid.requestVideoFrameCallback(update):requestAnimationFrame(update);
    };
    if(callback!==undefined){
      if(vid.cancelVideoFrameCallback)vid.cancelVideoFrameCallback(callback);else cancelAnimationFrame(callback);
    }
    $('play').textContent='Ⅱ 暂停';update();
  }
  function loadClip(value){
    pause();idx=Number(value);clip=db.clips[idx];frame=-1;chunk=-1;usingStill=false;
    $('clipInfo').innerHTML=`<span class="tag ${clip.success?'':'warn'}">${clip.success?'成功':'未完成'}</span>　${clip.n} 步 · ${clip.pred.length} 次规划`;
    $('prompt').textContent=clip.text;
    $('scrub').max=clip.n;
    $('hint').textContent=clip.hint;
    const goals=db.subgoals?.[clip.name];
    $('goalsR').hidden=!goals;
    $('changesR').innerHTML=goals?[...new Set([...goals.changes.map(p=>p.t),clip.n])].map(t=>`<button data-at="${t}">${t===clip.n?'末帧 · ':''}t = ${t}</button>`).join(''):'';
    const same=db.clips.map((c,i)=>({...c,i})).filter(x=>x.name.split('/').at(-1)===clip.name.split('/').at(-1));
    $('clipMatch').innerHTML=`<span class="small">${e(clip.source)}</span>`;
    if(same.length>1 && (idx<4||idx>=6)){
      $('clipMatch').innerHTML+=`<span class="small">同编号保留步数</span>`+same.filter(x=>x.i!==idx).map(x=>`<button data-clip="${x.i}">${x.i<4?'seqGRU':e(x.title.split(' · ')[0])} ↗</button>`).join('');
    }
    $('event').textContent=idx===0?'跳到 t = 42':[4,5].includes(idx)?'切换成功与失败':'第一次夹爪切换';
    $('event').disabled=![4,5].includes(idx)&&!clip.sent.some((v,i)=>i>0&&v[6]!==clip.sent[i-1][6]);
    $('sources').innerHTML=`<a href="${clip.video}">录像 ↗</a>　<a href="examples/${clip.name}.npz" download>数值 NPZ ↓</a>　${db.forward?'<a href="#forward">8 查询前向 ↗</a>　':''}${chapter('00','跟着算一次')}　${chapter('05','抽屉案例')}`;
    vid.hidden=false;$('fallback').hidden=true;$('play').disabled=false;
    vid.poster=clip.frames[0];vid.src=clip.video;vid.defaultPlaybackRate=Number($('speed').value);vid.load();render(0);
  }
  vid.onerror=()=>{if(!vid.isConnected)return;usingStill=true;vid.hidden=true;$('fallback').hidden=false;$('play').disabled=true;
    $('hint').textContent='本浏览器无法解码 H.264。当前画面仅在重规划时更新，逐行动作仍可阅读。 '+clip.hint;let t=frame;frame=-1;render(t);};
  vid.onloadedmetadata=()=>{if(!vid.isConnected)return;vid.playbackRate=Number($('speed').value);if(frame>0)vid.currentTime=(frame+.1)/20};
  vid.onplaying=begin;
  vid.onended=()=>{if(!vid.isConnected)return;pause();render(clip.n)};
  vid.onpause=()=>{if(vid.isConnected)$('play').textContent='▶ 播放'};
  $('play').onclick=()=>{if(!vid.paused)pause();else{if(frame===clip.n)seek(0);vid.play().catch(err=>{if(vid.isConnected&&err.name!=='AbortError')$('hint').textContent=err.message})}};
  vid.onclick=()=>$('play').click();
  $('prev').onclick=()=>seek(frame-1);$('next').onclick=()=>seek(frame+1);
  $('replan').onclick=()=>seek((chunk+1)*16);
  $('speed').onchange=()=>vid.playbackRate=Number($('speed').value);
  $('scrub').oninput=ev=>seek(Number(ev.target.value));
  $('clip').onchange=ev=>loadClip(ev.target.value);
  $('changesR').onclick=ev=>{const t=ev.target.closest('button')?.dataset.at;if(t!==undefined)seek(+t)};
  $('matrix').onclick=ev=>{const t=ev.target.closest('button')?.dataset.t;if(t)seek(+t)};
  $('clipMatch').onclick=ev=>{
    const b=ev.target.closest('[data-clip]');
    if(!b)return;
    const t=frame;
    $('clip').value=b.dataset.clip;
    loadClip(b.dataset.clip);
    seek(Math.min(clip.n,t));
  };
  $('event').onclick=()=>{
    if(![4,5].includes(idx))seek(clip.sent.findIndex((v,i)=>i>0&&v[6]!==clip.sent[i-1][6]));
    else{let t=frame;$('clip').value=idx===4?'5':'4';loadClip($('clip').value);seek(t);}
  };
  $('clip').value=String(initial);loadClip(initial);
}

function results(){
  let models=db.results.models,mopts=models.map((r,i)=>[i,r.title]);
  $('main').innerHTML=header('实验 02　/　闭环成功率','同一任务，换一种设置','每组 4 套件 × 10 任务 × 50 个初态。先比较同一个模型的外部相机裁剪与全图，再看长程任务。')+
  `<div class="row toolbar">${controls('参照 A','modelA',mopts,0)}${controls('比较 B','modelB',mopts,1)}${controls('按任务查看','suite',[['all','全部 40 项'],...tags.map((t,i)=>[i,t])],'all')}</div>
   <div class="strip" id="totals"></div><div class="line"><div class="key"><i></i>A　<i></i>B</div>
   <span class="small">条长为成功数，满格 50 次 · 差值 B − A</span></div>
   <div id="pairsPanel"></div>
   <div id="tasks"></div>
   <aside class="note">相同编号有助于比较，两个仿真过程仍可能因为重置或数值细节不同而分叉。切换不同权重时，模型规模、训练步数、融合结构等也会变化。不能把得分差额归因于某一个因素。<p>${chapter('05','检查配对差异和初始状态')}　${chapter('03','核对论文原表')}</p></aside>`;
  function update(){
    const a=models[+$('modelA').value],b=models[+$('modelB').value],s=$('suite').value;
    const ids=db.results.names.map((_,i)=>i).filter(i=>s==='all'||Math.floor(i/10)===Number(s));
    const sum=m=>ids.reduce((x,i)=>x+m.wins[i],0);
    const A=sum(a),B=sum(b),n=50*ids.length;
    $('totals').innerHTML=`<div><strong>${pct(A,n,2)}</strong>A · ${A} / ${n}</div><div><strong>${pct(B,n,2)}</strong>B · ${B} / ${n}</div><div><strong>${signed((B-A)*100/n)}</strong>相差百分点</div><div><strong>${ids.filter(i=>b.wins[i]>a.wins[i]).length} / ${ids.length}</strong>B 得分更高的任务</div>`;
    $('tasks').innerHTML=ids.map(i=>{
      const sa=a.wins[i],sb=b.wins[i],label=`${Math.floor(i/10)}-${i%10}`;
      const suite=i%10===0?`<h3>${tags[i/10]}</h3>`:'';
      return suite+`<div class="task"><span class="tnum">${String(i%10).padStart(2,0)}</span>
        <span lang="en">${e(db.results.names[i])}</span>
        <div class="paired" aria-label="任务 ${label}，A 成功 ${sa} 次，B 成功 ${sb} 次"><div style="--w:${sa*2}%"><b>${sa}</b></div><div style="--w:${sb*2}%"><b>${sb}</b></div></div>
        <strong class="${sb>sa?'good':sb<sa?'bad':''}">${signed(sb-sa,0)}</strong></div>`;
    }).join('');
  }
  ['modelA','modelB','suite'].forEach(k=>$(k).onchange=update);update();
  if(db.pairedBoard)pairedStarts();
}
function train(){
  let data=db.train;
  $('main').innerHTML=header('实验 03　/　训练与部署','快到能纠偏吗？','跟踪 8 查询策略的拟合和闭环成功率。再看压缩、换指令和提前重规划怎样影响动作，最后计算自己的时延预算。')+
  `<div class="panel"><div class="line"><h3>全主干训练 · 128 个锚点 / 步</h3>
  ${controls('纵轴','metric',[[1,'动作 L1'],[2,'时间对比 InfoNCE'],[3,'融合层学习率'],[4,'峰值显存 MiB'],[5,'平均锚点 / 秒']],1)}</div>
  <div id="curve"></div>
  <label for="cursor" class="sr">训练采样点</label>
  <input type="range" min="0" max="${data.length-1}" value="${data.length-1}" id="cursor">
  <div id="point" class="line"></div><p class="small">横轴是累计更新步数，滑块按实际日志点移动。重启后显存峰值和吞吐率按进程重新统计。这里使用全部示范，日志区间内的训练损失不能替代独立验证或任务成功率。</p>
  <a href="examples/atc_b128/metrics.jsonl">训练指标节选 ↗</a>　${chapter('04','训练方法')}</div>
  <div id="sizing"></div>
  <div class="line"><h2>训练多久才会做任务？</h2>${chapter('05','核对测量口径')}</div>
  <p>每个检查点固定 40 个任务，每个任务前 5 个起点。跳过策略读不到的中间画面。点步数可打开对应汇总。每套件分母 50，合计分母 200。</p>
  <div class="table-scroll"><table id="history"><thead><tr><th>训练步数</th><th>固定 L1 ↓</th><th>空间</th><th>对象</th><th>目标</th><th>长程</th><th>合计</th><th>成功率</th></tr></thead>
  <tbody>${db.checkpoints.map(d=>`<tr><td><a href="${d.url}">${fmt(d.step)}</a></td><td>${d.in_sample_l1.toFixed(5)}</td>${d.suites.map(w=>`<td>${w}</td>`).join('')}<td>${d.wins}</td><td><strong>${pct(d.wins,200)}</strong></td></tr>`).join('')}</tbody></table></div>
  <p class="small">固定 L1 在训练数据里重复检查同一批 512 个锚点。先找一个误差变低、成功次数也变少的相邻区间，再到下表检查覆盖更多起点后是否仍能观察到相同趋势。<a href="#results">看同一起点的变化 ↗</a></p>
  <div id="fullCurve"></div>
  <div id="deploymentLab"></div>
  <h2>作者后续的 seqGRU 量化后怎样？</h2>
  <p>同一个 seqGRU，先用 424 个观测检查动作符号，再让每个版本在仿真里独立走 200 局。图文件大小不含指令缓存和运行时。</p>
  <div class="table-scroll"><table><thead><tr><th>计算方式</th><th>ONNX · MB</th><th>相对 PyTorch 的夹爪翻转 / 6,784</th><th>成功 / 200</th></tr></thead>
  <tbody>${db.edge.map((d,i)=>`<tr><td>${['FP32','仅动作头 INT8','W8 存储，FP32 还原','全图动态 INT8¹'][i]}</td><td>${(d.size/1e6).toFixed(2)}</td><td>${d.flips}</td><td>${d.wins} · ${pct(d.wins,200)}</td></tr>`).join('')}</tbody></table></div>
  <p class="small">¹ 动态版处理适用的常量权重矩阵乘。其他算子仍可能使用浮点。各设置复用任务和起点，3 次成功差不构成稳定提升的证据。</p>
  <div class="panel"><h3>重规划的代价</h3>
    <div class="row toolbar">${controls('每块执行步数 K','k',[[1,'1'],[2,'2'],[4,'4'],[8,'8'],[16,'16']],16)}
    <label>控制频率 Hz<input id="hz" type="number" min="1" max="1000" value="20"></label>
    <label>假设全链路 p95 · ms<input id="lat" type="number" min="0" max="60000" value="85"></label></div>
    <div id="budget" class="note compact"></div>
    <p class="small">每 K 步一组的匀速消费预算，假设流水线能并发取图和执行命令。同步停等、队列里的旧动作和最坏延迟另算。此处只做算术估计。</p>
    ${chapter('09','端侧评测与时延边界')}　${chapter('05','改变 K 的闭环结果')}　${db.closedDelay?'<a href="#timing">晚 200 ms 会怎样？ ↗</a>':''}</div>`;
  if(db.deployment)deploymentLab();
  if(db.sizing)trainingBudget();
  const completed=db.results.models.filter(v=>v.tag.startsWith('local'));
  if(completed.length){
    $('fullCurve').innerHTML=`<h3>换成每任务 50 个起点、每一步都渲染</h3>
      <div class="table-scroll"><table><thead><tr><th>同一条训练轨迹</th><th>空间</th><th>对象</th><th>目标</th><th>长程</th><th>合计</th><th>成功率</th></tr></thead><tbody>
      ${completed.map(v=>`<tr><td><a href="examples/${v.tag}/summary.json">${v.title}</a></td>${tags.map((t,i)=>`<td>${v.wins.slice(10*i,10*i+10).reduce((x,y)=>x+y,0)}</td>`).join('')}<td>${v.total}</td><td><strong>${pct(v.total,2000,2)}</strong></td></tr>`).join('')}
      </tbody></table></div>
      <p class="small">每套件 500 回合。上方抽查的前五个起点也在这组编号内。两个表使用不同渲染策略，不能直接合并当作更多独立起点。<a href="#results">切换检查点逐任务比较 ↗</a>　<a href="#replay">同编号换模型回放 ↗</a></p>`;
  }
  function curve(){
    const j=+$('metric').value,i=+$('cursor').value,point=data[i],last=data.at(-1)[0];
    const max=Math.max(...data.map(r=>r[j]))*1.05||1,digits=[0,4,4,8,0,1][j];
    const x=a=>100+a[0]/last*635,y=a=>242-215*a[j]/max;
    const path=data.map(r=>x(r).toFixed(2)+','+y(r).toFixed(2)).join(' ');
    $('curve').innerHTML=`<svg viewBox="0 0 760 285" role="img" aria-label="训练日志曲线，横轴为更新步数">
     ${[0,.25,.5,.75,1].map(a=>`<line x1="100" x2="735" y1="${242-a*215}" y2="${242-a*215}" stroke="var(--rule)"/><text x="88" y="${247-a*215}" text-anchor="end">${(max*a).toFixed(j===3?6:Math.min(2,digits))}</text>
       <text x="${100+635*a}" y="270" text-anchor="middle">${fmt(last*a)}</text>`).join('')}
     <polyline points="${path}" fill="none" stroke="var(--teal)" stroke-width="2.6" stroke-linejoin="round"/>
     <line x1="${x(point)}" x2="${x(point)}" y1="27" y2="242" stroke="var(--orange)" stroke-dasharray="5 3"/>
     <circle cx="${x(point)}" cy="${y(point)}" r="6" fill="var(--orange)"/></svg>`;
    $('point').innerHTML=`<b>第 ${fmt(point[0])} 步</b><strong>${$('metric').selectedOptions[0].textContent}　${point[j].toFixed(digits)}</strong>`;
  }
  $('metric').onchange=curve;$('cursor').oninput=curve;curve();
  $('curve').onclick=ev=>{
    const box=$('curve').getBoundingClientRect(),a=((ev.clientX-box.left)*760/box.width-100)/635*data.at(-1)[0];
    let i=data.reduce((k,v,j)=>Math.abs(v[0]-a)<Math.abs(data[k][0]-a)?j:k,0);$('cursor').value=i;curve();
  };
  function budget(){
    if(!valid(['hz','lat'])){$('budget').textContent='请检查输入范围。';return}
    const k=+$('k').value,h=+$('hz').value,lag=+$('lat').value;
    const ms=k*1000/h;
    $('budget').innerHTML=`<strong>每 ${fmt(ms,2)} ms 需要一组动作 · 每秒 ${fmt(h/k,3)} 组</strong>
    <p>p95 ${ms>=lag?'剩余':'超出'} ${fmt(Math.abs(ms-lag),2)} ms。走满 80 步约需 ${Math.ceil(80/k)} 次推理。若在一次观察后立刻发生扰动，最多要等近 ${fmt(ms,2)} ms 才轮到新观察，随后还要计算。</p>`;
  }
  ['k','hz','lat'].forEach(k=>$(k).oninput=budget);budget();
}
function valid(ids){return ids.every(k=>$(k).value!==''&&$(k).checkValidity()&&Number.isFinite(+$(k).value))}

const methods={
  bc:'动作监督 BC', temporal:'时间对比', jepa:'预测未来', jepa_ac:'动作条件预测',static:'重建当前',
  shuffled:'打乱未来',jepa_res:'预测变化量',jepa_ac_res:'动作条件变化量'
};
function moreStarts(){
  const data=db.extended,first=data.first5.groups;
  const choices=Object.entries(data.all.pairs).map(([k,r])=>[k,methods[r.left]+' → '+methods[r.right]]);
  $('expandedJepa').innerHTML=`<section class="panel">
   <div class="overline">40 个任务　/　增加起点</div>
   <h3>只测前五个起点，结论会变吗？</h3>
   <p>冻结同一批 12,000 步模型，把 3 个主对照从每任务 5 个起点扩展到 50 个。先预测哪一组变化最大，再切换起点范围。</p>
   <div class="row toolbar">${controls('每个任务的起点','startsJ',[['first5','原来 5 个 · 0–4'],['added45','新增 45 个 · 5–49'],['all','全部 50 个 · 0–49']],'added45')}
   ${controls('成对比较','pairJ',choices,'jepa_minus_bc')}</div>
   <div class="table-scroll"><table><thead><tr><th>训练目标</th><th>种子 7</th><th>19</th><th>53</th><th>合计成功</th><th>成功率</th></tr></thead><tbody id="scoresJ"></tbody></table></div>
   <div id="contrastJ" class="note compact" aria-live="polite"></div>
   <p class="small">种子是训练初始化。各组都有三次训练，复用相同任务与起点。共 18,000 个记录，其中 1,800 来自上一节。按共同训练种子及套件内任务重抽。预测未来采用冻结的 Theia 特征目标，非官方 V-JEPA 编码器。</p>
   ${chapter('13','逐项复核起点差异')}　<a href="examples/analysis/extended.csv">逐回合表 ↓</a>　<a href="examples/analysis/extended.json">统计 JSON ↓</a></section>`;
  function update(){
    const cut=data[$('startsJ').value];
    $('scoresJ').innerHTML=Object.entries(cut.groups).map(([k,g])=>`<tr><th>${methods[k]}</th>${g.by_seed.map(v=>`<td>${v}</td>`).join('')}<td>${g.successes} / ${g.episodes}</td><td>${pct(g.rate,1,2)}</td></tr>`).join('');
    const r=cut.pairs[$('pairJ').value],a=r.by_id,b=r.matched;
    const gap=first[r.right].rate-first[r.left].rate;
    $('contrastJ').innerHTML=`<strong>${methods[r.right]}减${methods[r.left]}　${signed(100*a.delta)} 个百分点</strong>
    <p>原先五个起点为 ${signed(100*gap)} 个百分点。当前选择中，只有左组成功 ${a.a_only} 次，只有右组成功 ${a.b_only} 次。95% 描述区间 [${a.bootstrap95.map(v=>signed(100*v)).join(', ')}] 个百分点。</p>
    <p>进一步要求初始化状态、控制器和首帧指纹一致，剩 ${b.n} / ${a.n} 对，差值 ${signed(100*b.delta)} 个百分点。${a.bootstrap95[0]<=0&&a.bootstrap95[1]>=0?'按任务与种子考虑不确定性后，仍无法把微小差异解释为稳定提升。':'还需看不同任务和新训练种子的独立验证。'}</p>`;
  }
  $('startsJ').onchange=$('pairJ').onchange=update;
  update();
}
function jepa(){
  const metrics=[['vla','动作误差 · 按有效步'],['macro','动作误差 · 每集等权'],['first','块内首步'],['last','块内末步'],['banana','香蕉'],['apple','苹果'],['orange','橙子'],['wrong_text','换错文字'],['wrong_image','换错画面']];
  $('main').innerHTML=header('实验 04　/　表征学习','预测改善能传到动作吗？','先在 SO‑101 的双摄水果示范上，把 5 个种子并排放。再看 8 步后的视觉特征预测，是否优于复制当前帧。')+
   `<section class="panel"><div class="line"><h3>动作误差 ↓</h3>${controls('衡量方式','fruitMetric',metrics,'vla')}</div>
     <p class="small">每点代表一次训练，同色代表同一随机种子。选择一个种子可以跨行追踪。纵线标记当前指标下的 BC 均值。横轴局部放大。</p>
     <div class="row" id="seeds"></div>
     <div id="points"></div><p class="small" id="pointNote"></p>
     <p>数据为 160 条训练和 40 条验证轨迹。误差按关节训练集标准差归一化，越小越好。不能换算成真机抓取成功率。</p>
     ${chapter('11','统计方法与逐关节误差')}　<a href="examples/analysis/fruit.csv">下载明细 ↓</a></section>
   <section class="panel"><div class="line"><h3>未来视觉特征 L1 ↓</h3>${controls('对比视角','camera',[['average','双摄平均'],['front','正面相机'],['wrist','腕部相机']],'average')}</div>
     <div id="forecast"></div>
     <p>这里是预测目标的标准化误差。复制当前没有学过任何动力学。用专家动作评估的模型可以看到演示中真实发生的操作，换成策略动作后仍以演示结局评分，只能测试预测器对输入的敏感性。</p>
     ${chapter('10','为什么需要复制基线')}　<a href="examples/analysis/fruit_forecast.json">核对原始统计 ↗</a></section>
   <div id="liberoJepa"></div>
   <div id="expandedJepa"></div>
   ${db.motion && db.budget?`<aside class="note"><strong>视频教师能换成廉价的关节历史吗？</strong><p>换到相同的动作头，控制示范数、历史帧、视频分辨率与蒸馏目标。观察一条没有相机的基线为何值得保留。</p><a href="#video">比较 126 次离线训练 ↗</a></aside>`:''}
   ${db.branches?`<aside class="note"><strong>如果那一步改向呢？</strong><p>我们在同一个仿真起点实际执行了四种动作，再让预测器辨认各自的结果。你可以逐列检查它在哪里犯错。</p><a href="#branches">看四种未来 ↗</a></aside>`:''}`;
  let highlight=-1;
  const colors=['#11786e','#c06214','#6262bd','#af426d','#348fbb'];
  function draw(){
    $('seeds').innerHTML=[-1,0,1,2,3,4].map(j=>`<button data-j="${j}" aria-pressed="${j===highlight}">${j===-1?'全部':`<i style="background:${colors[j]}"></i>${db.seeds[j]}`}</button>`).join('');
    const m=$('fruitMetric').value,data=Object.entries(db.fruit).map(([id,v])=>[id,v[m]]);
    const x=data.flatMap(([,s])=>s.each);
    const pad=(Math.max(...x)-Math.min(...x))*.075||.01;
    const lo=Math.min(...x)-pad,hi=Math.max(...x)+pad;
    const pos=a=>(100*(a-lo)/(hi-lo)).toFixed(3)+'%';
    const bc=db.fruit.bc[m].mean;
    $('points').innerHTML=`<div class="scatter axis"><b>训练条件</b><div><span>${lo.toFixed(3)}</span><span>${hi.toFixed(3)}</span></div><b>${highlight===-1?'均值':'种子 '+db.seeds[highlight]}</b></div>`+data.map(([id,s])=>`<div class="scatter">
      <span title="${id}">${methods[id]}</span><div class="track" style="--bc:${pos(bc)}">${s.each.map((a,j)=>`<i class="dot" style="background:${colors[j]};left:${pos(a)};top:${20+j*15}%;opacity:${highlight===-1||j===highlight?1:.15}" title="种子 ${db.seeds[j]} · ${a.toFixed(6)}"></i>`).join('')}</div>
      <strong>${(highlight===-1?s.mean:s.each[highlight]).toFixed(5)}</strong></div>`).join('');
    $('pointNote').textContent='BC 五种子均值 '+bc.toFixed(5)+'。'+(m==='macro'?'每集等权会改变长轨迹的影响。':m.startsWith('wrong')?'换错一项后仍然和原示范动作比较。':'选中单个种子后右侧显示该次结果，纵线保持不动。');
  }
  $('seeds').onclick=ev=>{let b=ev.target.closest('button');if(b){highlight=+b.dataset.j;draw()}};
  $('fruitMetric').onchange=draw;draw();
  function forecast(){
    const a=db.forecast.jepa_ac.means,b=db.forecast.jepa_ac_res.means,c=$('camera').value;
    const list=[['复制当前',a.copy[c]],['直接预测 · 专家',a.expert[c]],['直接预测 · 策略',a.policy[c]],['变化量 · 专家',b.expert[c]],['变化量 · 策略',b.policy[c]],['变化量 · 跨集动作',b.other_episode[c]]];
    const hi=Math.max(...list.map(r=>r[1]))*1.03;
    $('forecast').innerHTML=list.map(([label,v],i)=>`<div class="scatter"><span>${label}</span><div class="meter"><i style="width:${100*v/hi}%;background:var(--${i===0?'orange':'teal'})"></i></div><strong>${v.toFixed(5)}</strong></div>`).join('');
  }
  $('camera').onchange=forecast;forecast();
  if(db.extended)moreStarts();
  if(db.frozen){
    $('liberoJepa').innerHTML=`<section class="panel"><h3>换成 LIBERO，直接测任务完成</h3><p>同一冻结主干，另训练 3 个种子，每种子 200 局。横轴从 0 到 100%。</p>
    ${Object.entries(db.frozen).map(([k,v])=>`<div class="scatter"><span>${methods[k]}</span><div class="meter"><i style="width:${v.rate*100}%"></i></div><strong>${pct(v.rate,1,2)}</strong></div>`).join('')}
    <p>不同本体、不同数据，不能和水果误差直接比较。分种子与配对区间见 ${chapter('13')}。</p></section>`;
  }
}
function industry(){
  const inputs=fields=>fields.map(([name,id,x,max=1e12])=>`<label>${name}<input type="number" id="${id}" min="0" max="${max}" value="${x}" step="any" required></label>`).join('');
  const roi=[['年处理件数','qty',100000],['改造前通过率 %','before',96,100],['改造后通过率 %','after',97,100],['每次返工成本 ¥','cost',18],['一次性投入 ¥','capex',36000],['新增年运维 ¥','op',9000]];
  const test=[['日检件数','count',10000],['真实缺陷率 %','prior',.2,100],['缺陷召回率 %','recall',95,100],['良品误报率 %','fpr',1,100]];
  $('main').innerHTML=header('实验 05　/　工业应用','一条产线值得改造吗？','所有初值都是教学假设。试着把通过率从 97% 降到 96.5%，再把良品误报率从 1% 降到 0.1%。')+
   `<form id="calc"><section class="panel"><h3>局部技能 · 节省返工</h3><div class="inputs">${inputs(roi)}</div>
    <div class="note compact" id="return" aria-live="polite"></div>
    <p class="small">年净节省 = 年件数 × 通过率差 × 返工成本 − 年运维。简单回收期 = 投入 ÷ 年净节省。尚未计入停线、资本成本、折旧、瓶颈、损耗和安全改造。</p></section>
    <section class="panel"><h3>自动复核 · 缺陷稀少时的误报</h3><div class="inputs">${inputs(test)}</div>
    <div class="note compact" id="screen" aria-live="polite"></div>
    <p class="small">按预期件数计算，小数只表示长期平均。召回率以缺陷件为分母，误报率以良品为分母。固定阈值下的查准率需要知道两者和现场缺陷率，单看 AUROC 不够。</p></section>
    <div class="row"><button type="reset">恢复初值</button>${chapter('12','核对工业实例与验收指标')}　${chapter('07','设计验证试验')}</div></form>`;
  const field=rows=>rows.map(r=>+$(r[1]).value);
  function update(){
    let [q,a,b,c,i,m]=field(roi),save=q*(b-a)/100*c-m;
    if(!valid(roi.map(r=>r[1])))$('return').textContent='请检查范围，百分数应介于 0 与 100 之间。';
    else $('return').innerHTML=`<div class="line"><strong>年净节省 ¥${fmt(save,2)}</strong><b>${save>0?'简单回收期约 '+fmt(i/save,2)+' 年':'无法靠返工节省回本'}</b></div>
    <p>每年减少返工 ${fmt(q*(b-a)/100,2)} 件。${q*c>0?'仅抵消每年新增运维就需要提升 '+fmt(m/(q*c)*100,3)+' 个百分点。':'请检查年产量和返工成本是否有意义。'}</p>`;
    let [n,p,r,f]=field(test),d=n*p/100,h=d*r/100,z=(n-d)*f/100;
    if(!valid(test.map(r=>r[1])))$('screen').textContent='请检查范围，百分数应介于 0 与 100 之间。';
    else $('screen').innerHTML=`<div class="line"><strong>预计拦下 ${fmt(h+z,2)} 件 / 日</strong><b>查准率 ${h+z?pct(h,h+z):'无拦截，未定义'}</b></div>
      <p>其中真缺陷 ${fmt(h,2)} 件，误拦良品 ${fmt(z,2)} 件。还会漏检约 ${fmt(d-h,2)} 件缺陷品。</p>`;
  }
  $('calc').onsubmit=ev=>ev.preventDefault();$('calc').oninput=update;$('calc').onreset=()=>setTimeout(update,0);update();
}

function papers(){
  const values=(key,title,desc=false)=>{
    let list=[...new Set(db.papers.map(r=>key==='year'?r.published.slice(0,4):r[key]))];
    if(desc)list.sort().reverse();
    return [['',title],...list.map(k=>[k,k])];
  };
  $('main').innerHTML=header('资料库　/　检索至 2026.12.24','带着问题读论文','从主文四页出发，向前找基础方法，向后看小模型、预测学习和工厂试验。年份按首次公开，网页链接需联网。')+
    `<div class="row exports">${chapter('06','第一次只读十二篇')}
     <a href="references/microvla.bib" download>BibTeX ↓</a>
     <a href="references/microvla.ris" download>RIS ↓</a>
     <a href="references/reading.csv" download>CSV ↓</a></div>
     <div class="row toolbar lookup"><label>检索<input type="search" id="search" placeholder="标题、作者、问题、编号"></label>
     ${controls('主题','topic',values('topic','所有主题'))}
     ${controls('层次','level',values('level','所有层次'))}
     ${controls('年份','year',values('year','所有年份',true))}</div>
     <div class="line small"><span id="counter" role="status"></span><button id="clear">清空筛选</button></div>
     <div id="entries"></div>`;
  function update(){
    let q=$('search').value.trim().toLowerCase().split(/\s+/),t=$('topic').value,v=$('level').value,y=$('year').value;
    let rows=db.papers.filter(r=>(!t||r.topic===t)&&(!v||r.level===v)&&(!y||r.published.startsWith(y))&&q.every(w=>[r.short,r.title,r.topic,r.guide,r.version,r.id,r.authors.join(' '),r.citation_id].join(' ').toLowerCase().includes(w)));
    $('counter').textContent=`${rows.length} / ${db.papers.length} 项`;
    $('entries').innerHTML=rows.map(r=>`<section class="entry">
      <div class="line small"><span>${e(r.topic)}　·　${e(r.level)}　·　${e(r.published)}</span><span>${e(r.version)}</span></div>
      <h3><a href="${e(r.url)}" target="_blank" rel="noopener noreferrer">${e(r.short)} ↗</a>${r.id==='MicroVLA'?'　<a class="small" href="https://openreview.net/forum?id=hpx4c5nDsy">论文条目 ↗</a>':''}</h3>
      <div lang="en">${e(r.title)}</div>
      <div class="small">${e(r.authors.slice(0,4).join(', '))}${r.authors.length>4?' 等':''}</div><p>${e(r.guide)}</p>
    </section>`).join('')||'<p>没有匹配结果，请减少关键词或清空筛选。</p>';
  }
  const ids=['search','topic','level','year'];ids.forEach(id=>$(id).oninput=update);
  $('clear').onclick=()=>{ids.forEach(k=>$(k).value='');update()};update();
}
function branches(){
  const {info,cases,costs}=db.branches;
  const methodsB={jepa_ac_res:'动作条件 · 预测变化量',jepa_ac:'动作条件 · 预测未来',jepa_res:'不看动作 · 预测变化量',jepa:'不看动作 · 预测未来',xyz_mean:'线性 · XYZ 均值',mean:'线性 · 七维均值',sequence:'线性 · 八步展开',copy:'复制当前'};
  const outcomes=['原动作','XY +90°','XY −90°','平移归零'];
  const views=['双摄平均','只计外部','只计腕部'];
  const images=(which,label)=>`<figure class="branchView"><figcaption>${label}</figcaption><img id="${which}" alt="${label}中的外部和腕部原图" width="512" height="256"></figure>`;
  $('main').innerHTML=header('模拟干预　/　JEPA','同一幅图，四种未来','先看 t = 16 的双摄画面。我们在相同起点实际运行了四种动作，每种 8 步。给预测器看起点和动作，能找出哪种动作导致了指定的结局吗？')+
   `<div class="row toolbar">
    ${controls('已对齐的起点','caseId',cases.map((v,i)=>[i,(i+1)+' · '+v.key]),0)}
    ${controls('训练目标','methodB',Object.entries(methodsB),'jepa_ac_res')}
    ${controls('训练种子','seedB',info.seeds.map((v,i)=>[i,v]),0)}</div>
    <div class="line"><strong id="branchPrompt"></strong><a id="rawB">本例动作与代价 ↗</a></div>
    <div class="twocol">${images('startB','同一起点　·　t = 16')}${images('endB','选定结局　·　t = 24')}</div>
    <p class="small">每对画面左边为桌面，右边为腕部。图像全部来自仿真。模型只预测特征向量。结局图只用于打分。</p>
    <div class="row toolbar">
    ${controls('要识别的结局','goalB',outcomes.map((v,i)=>[i,v]),0)}
    ${controls('比较哪些特征','viewB',views.map((v,i)=>[i,v]),0)}
    <button id="errorB">找一次误判</button><button id="nextB">下一个起点 →</button></div>
    <div id="matchB" aria-live="polite"></div>
    <div class="line"><h3>每列各选一次最小距离</h3><span class="small">行 = 动作预测　·　列 = 实际结局</span></div>
    <div id="tableB" class="table-scroll"></div>
    <p class="small">分数是标准化视觉特征的平均绝对差。✓ 标出该列的最低值，底色标出当前列。计算用未显示的完整精度。相差不超过 0.0000001 算并列，并列者均分 1 分。正确行位于对角线。</p>
    <details><summary>查看这 8 步实际送出的平移分量</summary><div class="table-scroll" id="cmdB"></div>
    <p class="small">保留旋转和夹爪输入。平移归零分支的 Z 也为零。这里是归一化指令，不能把它们当成米。</p></details>
    <div class="line"><h2>所有有效起点的识别得分</h2>${chapter('14','读实验方法')}</div>
    <div class="table-scroll" id="allB"></div>
    <p>从 ${info.cases} 组中排除 ${info.excluded} 组起点不完全相同的记录，留下 ${info.included} 组、${info.comparable_targets} 个目标。每个网络用同一组任务训练 3 次。神经网络报告三次均值，线性层直接拟合一次，复制当前无需训练。</p>
    <aside class="note"><strong>认出动作 ≠ 把任务做好</strong><p>给定真实终点照片和候选动作能减小问题难度。即便模型只关注机器人手臂，也可能得到高分。成功拿到指定物体、放对位置还要看闭环测试。</p><a href="#jepa">回到 JEPA 对照 ↗</a>　<a href="examples/analysis/branches.csv">逐个结局的距离 ↗</a></aside>`;
  const cost=(id)=>{
    const a=costs[$('methodB').value];
    const b=a[a.length===1?0:+$('seedB').value][id][+$('viewB').value];
    return b.length===1?Array(4).fill(b[0]):b;
  };
  function winners(matrix,j){
    const col=matrix.map(row=>row[j]);
    const min=Math.min(...col);
    return col.flatMap((x,i)=>x-min<=1.e-7?[i]:[]);
  }
  function refresh(){
    const i=+$('caseId').value,entry=cases[i],goal=+$('goalB').value,m=$('methodB').value;
    const root='docs/assets/branches/'+entry.key+'_';
    $('startB').src=root+'0.png';
    $('endB').src=root+(goal+1)+'.png';
    $('branchPrompt').textContent=entry.text;
    $('rawB').href='examples/branches/'+entry.key+'.json';
    $('seedB').disabled=costs[m].length===1;
    const mat=cost(i),best=outcomes.map((_,j)=>winners(mat,j)),win=best[goal];
    const credit=win.includes(goal)?1/win.length:0;
    const meaning=win.length>1?'并列 · '+win.length+' 个候选':(credit?'判对':'判错')+' · '+outcomes[win[0]];
    const alert=credit===1?'':' warn';
    $('matchB').innerHTML=`<p><span class="tag${alert}">${meaning}</span>　指定结局为 <strong>${outcomes[goal]}</strong>，本列得 ${+credit.toFixed(3)} 分。${win.length===4?'模型没有使用候选动作，因此四次预测完全一样。':''}</p>`;
    $('tableB').innerHTML=`<table class="branchTable"><thead><tr><th>预测 ↓</th>${outcomes.map((v,j)=>`<th class="${j===goal?'currentB':''}">${v}</th>`).join('')}</tr></thead>
    <tbody>${mat.map((row,k)=>`<tr><th scope="row">${outcomes[k]}</th>${row.map((x,j)=>`<td class="${j===goal?'currentB':''} ${k===j?'trueB':''}">${best[j].includes(k)?'✓ ':''}${x.toFixed(5)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
    $('cmdB').innerHTML=`<table><thead><tr><th>步</th>${outcomes.map(v=>`<th>${v} · XYZ</th>`).join('')}</tr></thead><tbody>${entry.translations[0].map((_,t)=>`<tr><th>${t+16}</th>${entry.translations.map(arm=>`<td>${arm[t].map(v=>signed(v,3)).join('　')}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
    $('errorB').disabled=['copy','jepa_res','jepa'].includes(m);
    $('allB').innerHTML=`<table><thead><tr><th>方法</th>${views.map(v=>`<th>${v}</th>`).join('')}<th>双摄正确配对 L1 ↓</th></tr></thead>
    <tbody>${Object.entries(methodsB).map(([key,title])=>`<tr><td>${m===key?'▸ ':''}${title}</td>${info.views.map(v=>`<td>${pct(info.groups[key][v].credit.mean,1,2)}</td>`).join('')}<td>${info.groups[key].both.correct.mean.toFixed(5)}</td></tr>`).join('')}</tbody></table>`;
  }
  for(const id of ['caseId','methodB','seedB','goalB','viewB'])$(id).onchange=refresh;
  $('nextB').onclick=()=>{$('caseId').value=(+$('caseId').value+1)%cases.length;refresh()};
  $('errorB').onclick=()=>{
    for(let n=1;n<=4*cases.length;n++){
      let pos=(+$('caseId').value*4+ +$('goalB').value+n)%(4*cases.length);
      let i=Math.floor(pos/4),goal=pos%4;
      if(!winners(cost(i),goal).includes(goal)){
        $('caseId').value=i;$('goalB').value=goal;refresh();return;
      }
    }
  };
  refresh();
}

function contact(){
  const {info,clips}=db.contact;
  const modeNames={teacher:'真值坐标教师',student:'学生 · 固定相机',shift:'相机右移 15 mm',registered:'移位后校正',yaw:'方块旋转 20°',open:'夹爪保持张开'};
  const clipNames={red:'选红色 · 原位',blue:'选蓝色 · 原位',shift:'选红色 · 移位',registered:'选红色 · 校正后',open:'选红色 · 不闭合'};
  const phase={approach:'移到上方',descend:'下降',grasp:'闭合',lift:'抬起',transport:'搬运',lower:'放下',release:'松开',withdraw:'撤离'};
  const names=Object.keys(clips);
  $('main').innerHTML=header('SO‑101　/　接触实验','相机挪了 15 毫米，会发生什么？','看同一个场景，换指令或移动相机。学生只看一次顶视图，预测三个关节姿态。录像取自侧方，供你观察物体有没有跟着手指走。')+
  `<div class="row toolbar">${controls('对照录像','pickClip',names.map(k=>[k,clipNames[k]||k]),'red')}<span class="tag" id="pickResult"></span></div>
   <div class="twocol pickGrid">
   <div><video id="pickMovie" controls playsinline muted preload="auto" aria-label="SO‑101 模拟抓放录像"></video>
   <div class="line" id="pickStatus"></div>
   <label for="pickFrame" class="sr">逐帧查看 SO‑101 运动</label>
   <input type="range" id="pickFrame" min="0" max="229" value="0">
   <div class="row play"><button id="pickBack">前一帧</button><button id="pickNext">后一帧</button><button id="pickLift">到抬起</button><button id="pickEnd">看结局</button></div>
   <p class="small">25 帧 / 秒。高度按方块中心相对初始静止位置的变化计算。仿真物块自由移动，接近和开合时序固定。</p></div>
   <section class="panel"><div class="overline">学生看到的输入</div>
   <div class="row pickObs"><img id="pickRGB" width="160" height="160" alt="策略看到的初始顶视图"><strong id="pickText"></strong></div>
   <div id="pickFeedback" aria-live="polite"></div></section></div>
   <div class="line"><h2>改变一个条件，做 100 次</h2>${chapter('15','看关键姿态训练')}</div>
   <p>50 个独立摆放，每个分别指定红、蓝。每一列都要求前面的环节已经完成。最后一列要求同一场景的两条指令都通过。</p>
   <div class="table-scroll"><table id="pickTable"><thead><tr><th>条件</th><th>双侧接触</th><th>上升 40 mm</th><th>搬运</th><th>放稳</th><th>未扰动并成功</th><th>两色 / 50</th></tr></thead>
   <tbody>${Object.entries(info.groups).map(([key,r])=>`<tr><td>${modeNames[key]}</td>${['grasp','lift','transport','place','success','paired_success'].map(v=>`<td>${r[v]}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
   <aside class="note"><strong>开环、固定工位、两条指令</strong><p>相机位置已知时，按物体顶面的投影把图移回约 6 个像素。实际相机还会出现姿态、光照和遮挡变化。这组结果属于 5,035 参数的仿真教学策略，不能移用到真机或 MicroVLA。</p>${chapter('08','低成本硬件')}　<a href="examples/contact/trials.json">查看分段记录 ↗</a></aside>`;
  const video=$('pickMovie'),bar=$('pickFrame');
  let clip;
  function display(n){
    if(!video.isConnected)return;
    const t=Math.max(0,Math.min(clip.frames-1,n));
    bar.value=t;
    const h=clip.z_mm[t]-clip.z_mm[0],s=clip.stages_by_frame[t];
    $('pickStatus').innerHTML=`<b>${phase[s]} · ${((t+1)/25).toFixed(2)} s</b><span>抬高 ${signed(h,1)} mm</span><span>钳口 ${clip.jaw[t].toFixed(3)} rad</span>`;
  }
  function seek(n){
    video.pause();display(n);
    if(video.readyState>=1)video.currentTime=(+bar.value+.1)/25;
  }
  function refresh(){
    const key=$('pickClip').value;
    clip=clips[key];
    video.pause();
    video.src='examples/contact/'+clip.file;
    $('pickRGB').src='examples/contact/'+clip.mode+'-frame.png';
    $('pickText').textContent=clip.text;
    $('pickResult').className='tag'+(clip.success?'':' warn');
    $('pickResult').textContent=clip.success?'完成放置':'未完成';
    const msg={student:'固定机位，同样的画面能执行两条指令。',shift:'工位没有动。目标在图中向左偏移，策略按旧标定去抓。',registered:'已知相机平移，先在图中向右平移约 6 个像素再推理。',open:'轨迹仍在执行，钳口保持张开。'}[clip.mode];
    $('pickFeedback').innerHTML=`<p>${msg||''}</p>
      <p>闭合时${clip.grasp?'两侧都接触':'没有形成双侧接触'}，抬起段末方块上升 <strong>${clip.stages.lift.rise_mm.toFixed(1)} mm</strong>。撤离后到目标中心的水平距离为 <strong>${clip.release_error_mm.toFixed(1)} mm</strong>。</p>
      <a href="examples/contact/${clip.file}">原录像 ↗</a>　<a href="examples/contact/${key}.npz">逐帧关节与物体记录 ↗</a>`;
    display(0);
  }
  video.ontimeupdate=()=>{if(video.isConnected)display(Math.floor(video.currentTime*25+1.e-6))};
  video.onloadedmetadata=()=>{if(video.isConnected&&+bar.value)seek(+bar.value)};
  let request=0;
  function tick(){
    display(Math.floor(video.currentTime*25+1.e-6));
    if(!video.paused&&video.isConnected)request=requestAnimationFrame(tick);
  }
  video.onplay=()=>{cancelAnimationFrame(request);tick()};
  video.onpause=()=>cancelAnimationFrame(request);
  $('pickClip').onchange=refresh;
  bar.oninput=()=>seek(+bar.value);
  $('pickBack').onclick=()=>seek(+bar.value-1);
  $('pickNext').onclick=()=>seek(+bar.value+1);
  $('pickLift').onclick=()=>seek(clip.stages_by_frame.lastIndexOf('lift'));
  $('pickEnd').onclick=()=>seek(clip.frames-1);
  refresh();
}

function route(){
  let id=location.hash.slice(1)||'home';
  const startClip=id==='replay-mug'?db.clips.findIndex(c=>c.name==='local40/ten_06_00'):0;
  if(startClip>0)id='replay';
  const quizId=id.startsWith('quiz-')?id.slice(5):'';
  if(pages.includes(quizId))id='quiz';
  const screens={home,replay:()=>replay(startClip),results,train,jepa,industry,papers,...(db.forward?{forward}:{}),...(db.closedDelay?{timing}:{}),quiz:()=>quiz(quizId),...(db.budget && db.motion?{video}:{}),...(db.branches?{branches}:{}),...(db.contact?{contact}:{}),...(db.roles?{roles}:{}),...(db.attention?{attention}:{})};
  let lessonId=id.startsWith('read-')?id.slice(5):'';
  if(!pages.includes(lessonId)&&!Object.hasOwn(screens,id)){id='home';lessonId=''}
  current=id;
  toggleMenu(false);menu();
  document.querySelectorAll('#main video').forEach(v=>v.pause());
  if(lessonId)lesson(lessonId);else screens[id]();
  document.title=(lessonId?db.docs[lessonId].title:interact.find(r=>r[0]===id)[1])+' · MicroVLA 实验课';
  $('main').focus({preventScroll:true});window.scrollTo(0,0);
}
window.addEventListener('hashchange',route);route();

function roles(){
  const {main,extra,physics}=db.roles;
  const sets=[['recombined','没见过的组合'],['familiar','原有组合'],['new_words','新措辞'],['extra','压力测试']];
  const configs=[['mean','词均值 + MLP'],['single','GRU · 单语序'],['both','GRU · 两种语序'],['first','首个颜色'],['red','总选红块'],['oracle','给出正确标签']];
  const label=['红块','蓝块'],files=['red','blue'];
  $('main').innerHTML=header('指令实验　/　受控词序','同样的词，拿哪一块？','固定桌面、抓取网络和动作模板。只调换 red 和 blue，要求两句话都做对。再让“留下”这个子句排到前面，看看模型能不能跟着变。')+
  `<section class="panel">
    <div class="row toolbar">
    ${controls('语言分支','readoutR',configs,'mean')}
    ${controls('训练种子','seedR',[7,19,53].map(x=>[x,x]),7)}
    ${controls('语料','setR',sets,'recombined')}
    ${controls('模板','templateR',[[0,'第 1 组']],0)}
    </div>
    <div class="line">
    <div class="row" id="orderR"><button value="0" aria-pressed="true">搬动在前</button><button value="1" aria-pressed="false">保留在前</button></div>
    <label for="sceneR">摆放 <span id="numR"></span> <input id="sceneR" type="range" min="0" max="63" value="0"></label>
    </div>
    <div id="outputR" class="roleViews" aria-live="polite"></div>
    <div class="note compact" id="explainR"></div>
    <details><summary>展开看两句话的 POTION 词元编号</summary><div id="idsR"></div></details>
  </section>
  <div class="line"><h2>固定这组语料，换一个语言头</h2>${chapter('17','方法和反例')}</div>
  <p id="denomR"></p><div id="summaryR" class="table-scroll"></div>
  <aside class="note"><strong>相同的轨迹只算一次</strong><p>64 个摆放，各有两条真实模拟的运动。每条都按两个目标分别重跑、评分。语言头只在这两条轨迹中做选择。多换几句英语并没有增加物理样本。这个任务总要求移动一块，模型还没有学会在含糊指令下拒绝。</p>
  <a href="examples/roles/study.json">语言结果 ↗</a>　<a href="examples/roles/physics.json">接触记录 ↗</a>　<a href="#contact">看完整抓放 ↗</a></aside>`;
  let order=0;
  const selectedId=key=>({mean:9,single:6,both:12,first:0,red:1,oracle:2})[key]+(['mean','single','both'].includes(key)?[7,19,53].indexOf(+$('seedR').value):0);
  const ink=s=>e(s).replace(/\b(red|blue)\b/g,'<b class="word-$1">$1</b>');
  function update(){
    const group=$('setR').value, hard=group==='extra', idx=+$('templateR').value;
    const scene=+$('sceneR').value;
    const data=hard?extra:main;
    const pool=data.phrases.filter(r=>r.group===group&&(!hard?r.order===order:true));
    const pair=pool.slice(2*idx,2*idx+2);
    const who=$('readoutR').value,model=data.models[selectedId(who)];
    const photo=(f,alt)=>`<img width="160" height="160" src="docs/assets/roles/${String(scene).padStart(2,'0')}_${f}.png" alt="${alt}">`;
    $('numR').textContent=(scene+1)+' / 64';
    $('seedR').disabled=model.condition==='rule';
    $('orderR').hidden=hard;
    $('orderR').querySelectorAll('button').forEach(btn=>{btn.disabled=hard;btn.setAttribute('aria-pressed',+btn.value===order)});
    const outcome=pair.map(r=>model.selected[r.id]);
    let passed=0;
    $('outputR').innerHTML=`<div><h3>开始 · 同一视角</h3>${photo('start','模拟器俯拍的两块积木和目标点')}<p class="small">深色圆点是目标。另一块需保持原位。</p></div>`+pair.map((r,i)=>{
      const a=outcome[i],ok=hard?a===r.label:physics[scene][a][r.label];
      passed+=Number(ok);
      return `<div><h3>指令 ${i+1} · 要${label[r.label]}</h3>${photo(files[a],label[a]+'执行后的画面')}<p class="sentenceR" lang="en">${ink(r.text)}</p>
      <span class="tag ${ok?'':'warn'}">选${label[a]} · ${ok?'正确':'错误'}</span></div>`
    }).join('');
    const hint=hard?'这一组在常规模板测试后补写，只给语言选择计分。所示结局复用已有轨迹。':who==='mean'?'词元编号的集合相同，先按编号排序再做均值，向量相同。换语言分支试试。':who==='single'||who==='first'?'两个颜色都出现在句子里。试着把保留条件放在前面，检查它是否只取第一个颜色。':who==='both'?'这个模型看过两种语序。切到压力测试第 2 组，观察否定词能不能改变它的选择。':'观察每条指令的目标与结果能否对上。';
    $('explainR').innerHTML=`<strong id="countR">这两句做对了 ${passed} / 2</strong>　${hint}`;
    $('idsR').innerHTML=pair.map((r,i)=>`<p>第 ${i+1} 句　<code>${r.ids.join(' ')}</code></p>`).join('')+`<p>按编号排序后完全相同。编号表示分词项，并非重要程度。实际按原顺序做浮点均值的最大坐标差约 ${(hard?extra.poolmax:main.raw_max).toExponential(2)}。</p>`;
    $('denomR').textContent=hard?'压力测试共 8 对命令。每句话只考查一次颜色选择。':'下表覆盖本组两种语序和全部 64 个摆放。第 1 列只看文字分类，后面两列按同一桌面两句或四句全部完成来计数。';
    $('summaryR').innerHTML=`<table><thead><tr><th>语言分支</th><th>选色</th><th>成对成功</th>${hard?'':'<th>四句全对</th>'}</tr></thead><tbody>`+configs.map(([k,name])=>{
       const id=selectedId(k),r=hard?extra.models[id]:main.scores.find(z=>z.model_id===id&&z.group===group&&z.order===-1);
       return `<tr class="${k===who?'activeR':''}"><td>${name}</td><td>${r.correct} / ${hard?16:r.commands}</td><td>${hard?r.paired:r.both_ok} / ${hard?8:r.pairs}</td>${hard?'':`<td>${r.four_ok} / ${r.fours}</td>`}</tr>`;
    }).join('')+'</tbody></table>';
  }
  function changeSet(){
    const g=$('setR').value,n=g==='familiar'?12:g==='extra'?8:4;
    $('templateR').innerHTML=options(Array.from({length:n},(_,j)=>[j,'第 '+(j+1)+' 组']),0);
    order=0;update();
  }
  $('setR').onchange=changeSet;
  $('orderR').onclick=ev=>{if(ev.target.closest('button')){order=+ev.target.closest('button').value;update()}};
  for(const k of ['templateR','seedR','readoutR'])$(k).onchange=update;
  $('sceneR').oninput=update;changeSet();
}

function attention(){
  const {items,report,step}=db.attention;
  const names=items.map((s,i)=>[i,i<40?tags[Math.floor(i/10)].split(' · ')[0]+' '+(1+i%10):'黑碗 t = '+s.at]);
  const directions=['平移 X','平移 Y','平移 Z','旋转 X','旋转 Y','旋转 Z','夹爪'];
  const cams=['桌面','腕部'];
  const figures=['权重','动作变化'];
  const picks=[['all','8 个查询取平均'],...Array.from({length:8},(_,j)=>[j,'查询 '+(j+1)])];
  const chart=(type,cam)=>`<figure><figcaption>${cams[cam]} · ${figures[type]}</figcaption>
     <canvas class="patchPlot" id="plot${type}${cam}" tabindex="0" width="448" height="448"
     aria-label="${cams[cam]}相机，${figures[type]}，可用方向键换图块"></canvas></figure>`;
  $('main').innerHTML=header('网络内部　/　图 2','哪里会改变动作？','同一对输入，用两个问题看。模型把注意力分给了哪些图块？如果只改变一个图块，16 步动作会变多少？选中图中任意一格，两张图会同步定位。')+
   `<div class="row toolbar">
    ${controls('实测输入','frameA',names,42)}
    ${controls('读取位置','layerA',[[0,'首次池化'],[1,'最后交叉注意力']],0)}
    ${controls('查询','queryA',picks,'all')}
    ${controls('输出对照','maskA',[[0,'遮住输入像素'],[1,'清零编码后向量']],0)}
    </div>
    <div class="line"><strong id="instructionA" lang="en"></strong><a id="sourceA">图块数据节选 ↗</a></div>
    <section class="panel inspectA">
      <div class="fourViews">${chart(0,0)}${chart(1,0)}${chart(0,1)}${chart(1,1)}</div>
      <div class="line"><div class="row">
       <button id="peakA">找最大权重</button><button id="moveA">找最大动作变化</button>
       </div><label for="opacityA">叠加浓度<input type="range" min="0" max="100" value="86" id="opacityA"></label>
      </div><p class="small">越亮数值越大。权重用青绿，动作变化用橙色。每种颜色在两路相机共 392 格内按最大值缩放，开平方增强较暗部分。滑到最左可查看原始模型输入。</p>
      <div class="note compact" id="numbersA" aria-live="polite"></div>
      <div class="line"><span id="classA"></span><a href="#read-18">算一次注意力 ↗</a></div>
      <details><summary>看这一对画面上全部查询最偏好的区域</summary><div id="allA" class="table-scroll"></div></details>
    </section>
    <div class="line"><h2>从一个画面到 40 个任务</h2>${chapter('18','看实验设计')}</div>
    <div class="twocol" id="aggregateA"></div>
    <p id="summaryA"></p>
    <aside class="note"><strong>注意力还不是动作解释</strong><p>模型输出经过两轮细化和五个残差块。单个权重只描述其中一次读入。图块变灰是人为异常输入，也不代表真实物体消失。这些记录只用于比较网络输出，未把受扰动作送给仿真器。</p>
    <p>使用本机第 ${fmt(step)} 步 8 查询模型。前 40 项是每任务一个录像起点。最后 5 项对应黑碗演示的重规划时刻，单独展示。画面记录与本页打分模型来源不同。</p>
    <a href="examples/attention/scores.csv">每帧排名数据 ↗</a>　<a href="#replay">对照黑碗动作回放 ↗</a></aside>`;
  let data,weight,delta,selected=0,inputs=[],serial=0,lists;
  const percent=x=>pct(x,1,3);
  function top(arr,n=1){
    return arr.map((v,i)=>[i,v]).sort((a,b)=>b[1]-a[1]).slice(0,n).map(p=>p[0]);
  }
  function point(j){
    return cams[Math.floor(j/196)]+' 第 '+(1+Math.floor((j%196)/14))+' 行 '+(1+j%14)+' 列';
  }
  function pixels(a){
    return [...a.slice(1,197),...a.slice(198)];
  }
  function draw(){
    if(!data||!weight||inputs.length!==2)return;
    const overlay=+$('opacityA').value/100;
    [weight,delta].forEach((a,i)=>{
      const max=Math.max(...a)||1;
      for(const j of [0,1]){
        const t=$('plot'+i+j),c=t.getContext('2d');
        c.drawImage(inputs[j],0,0,448,448);
        for(let k=0;k<196;k++){
          const x=k%14*32,y=Math.floor(k/14)*32;
          const value=Math.sqrt(a[j*196+k]/max);
          c.fillStyle=`rgba(8,22,27,${overlay*.48})`;c.fillRect(x,y,32,32);
          c.fillStyle=i?`rgba(255,153,48,${value*overlay})`:`rgba(22,249,195,${value*overlay})`;
          c.fillRect(x,y,32,32);
          c.strokeStyle=`rgba(255,255,255,${overlay*.13})`;c.lineWidth=1;c.strokeRect(x+.5,y+.5,31,31);
        }
        if(Math.floor(selected/196)===j){
          const x=selected%14*32,y=Math.floor(selected%196/14)*32;
          c.strokeStyle='#102825';c.lineWidth=6;c.strokeRect(x+3,y+3,26,26);
          c.strokeStyle='white';c.lineWidth=3;c.strokeRect(x+3,y+3,26,26);
        }
      }
    });
    const m=+$('maskA').value,coord=data.axis[m][selected];
    const x=data.base[coord],y=data.intervened[m][selected];
    const rank=a=>1+a.filter(t=>t>a[selected]).length;
    $('numbersA').innerHTML=`<strong>${point(selected)}</strong>　权重 ${percent(weight[selected])}，排第 ${rank(weight)}。遮挡效应 ${delta[selected].toFixed(5)}，排第 ${rank(delta)}。<br>
       变化最大的是第 ${Math.floor(coord/7)+1} 步的${directions[coord%7]}，标准化值 ${x.toFixed(4)} → ${y.toFixed(4)}。反标准化后有 ${data.flips[m][selected]} / 16 个夹爪决策变号。`;
  }
  function recompute(){
    const l=+$('layerA').value,m=+$('maskA').value,q=$('queryA').value;
    lists=data.attention[l];
    const a=q==='all'?lists[0].map((_,j)=>lists.reduce((s,v)=>s+v[j],0)/8):lists[+q];
    weight=pixels(a);
    delta=data.delta[m];
    const left=top(weight,10),right=top(delta,10),match=left.filter(k=>right.includes(k)).length;
    const leftMass=a.slice(0,197).reduce((u,v)=>u+v,0);
    $('classA').textContent=`含 CLS，桌面 ${pct(leftMass,1)}，腕部 ${pct(1-leftMass,1)}。两个 CLS 合计 ${pct(a[0]+a[197],1)}。两种前十名单有 ${match} 个图块相同。`;
    $('allA').innerHTML=`<table><thead><tr><th>查询</th><th>最大图块权重</th><th>所在位置</th><th>该处动作变化</th></tr></thead><tbody>${lists.map((r,j)=>{
      const v=pixels(r),k=top(v)[0];return `<tr><td>${j+1}</td><td>${percent(v[k])}</td><td>${point(k)}</td><td>${delta[k].toFixed(5)}</td></tr>`
    }).join('')}</tbody></table>`;
    const summary=report[l?'last':'pool'][m?'token':'pixels'];
    $('aggregateA').innerHTML=`<div class="panel"><h3>平均秩相关</h3><span class="scoreA">${signed(summary.both.spearman.mean,3)}</span><p>桌面 ${signed(summary.scene.spearman.mean,3)}　腕部 ${signed(summary.wrist.spearman.mean,3)}</p></div>
       <div class="panel"><h3>前十图块的平均交集</h3><span class="scoreA">${summary.both.shared_top10.mean.toFixed(2)} / 10</span><p>两台相机合并排序，排除 CLS</p></div>`;
    $('summaryA').textContent=`本段固定对 8 个查询取平均，再逐帧比较 392 个位置。当前选择${l?'最后交叉注意力':'首次池化'}，${m?'编码后向量清零':'输入像素替换为训练预处理均值'}。若两个排序完全相同，秩相关为 1。`;
    draw();
  }
  function observe(){
    const version=++serial;
    inputs=[];
    data=items[+$('frameA').value];
    $('instructionA').textContent=data.text;
    $('sourceA').href='examples/attention/'+data.name+'.json';
    recompute();selected=top(weight)[0];
    const raw=[0,1].map(i=>{
      const img=new Image();
      img.src='docs/assets/attention/'+data.name+'_'+i+'.png';return img;
    });
    Promise.all(raw.map(t=>t.decode())).then(()=>{if(version===serial&&$('plot00')){inputs=raw;draw()}})
      .catch(()=>{if(version===serial&&$('numbersA'))$('numbersA').textContent='图像未能解码，请检查 docs/assets/attention 文件。'});
  }
  for(const i of [0,1])for(const j of [0,1]){
    const el=$('plot'+i+j);
    function focusPoint(ev){
      const r=el.getBoundingClientRect(), index=u=>Math.max(0,Math.min(13,Math.floor(14*u)));
      selected=196*j+14*index((ev.clientY-r.top)/r.height)+index((ev.clientX-r.left)/r.width);
      draw();
    }
    el.onclick=focusPoint;
    el.onkeydown=ev=>{
      const v={ArrowLeft:-1,ArrowRight:1,ArrowUp:-14,ArrowDown:14}[ev.key];
      if(v){ev.preventDefault();selected=j*196+Math.max(0,Math.min(195,selected%196+v));draw()}
    };
  }
  $('frameA').onchange=observe;
  for(const key of ['layerA','queryA','maskA'])$(key).onchange=recompute;
  $('peakA').onclick=()=>{selected=top(weight)[0];draw()};
  $('moveA').onclick=()=>{selected=top(delta)[0];draw()};
  $('opacityA').oninput=draw;
  observe();
}

function video(){
  const b=db.budget,h=db.motion;
  const keys={blind:'不看图像',theia:'Theia 单帧',history:'Theia 历史',image224:'单图 224',clip224:'视频 224',repeat224:'重复帧 224',image384:'单图 384',clip384:'视频 384',distill:'蒸馏学生',shuffle:'教师错配'};
  const pairLabels=[
    ['clip224_vs_repeat224','真实四帧与重复当前帧'],['clip224_vs_image224','四帧与单图 · 224'],
    ['clip384_vs_clip224','四帧 · 384 与 224'],['distill_vs_theia','蒸馏学生与单帧 Theia'],
    ['distill_vs_shuffle','正确教师与错配教师'],['history_vs_theia','Theia 历史与当前帧'],
    ['clip224_vs_history','V-JEPA 与 Theia 的四帧']];
  const modes=['blind','theia','image224','clip224'];
  const metricLabels=[['correct','所有有效动作'],['episode','每条轨迹等权'],['first','动作块第 1 行'],['last','动作块第 16 行'],
   ['steps_1_4','第 1–4 行'],['steps_5_8','第 5–8 行'],['steps_9_16','第 9–16 行'],['gripper.pos','仅夹爪'],
   ['banana','香蕉'],['apple','苹果'],['orange','橙子'],['wrong_image','错图'],['wrong_text','错指令']];
  const solution=(x,part)=>x[part].mean.toFixed(5);
  const digit=x=>x.toFixed(5);
  const meter=(x,high,warm=false)=>`<div class="meter"><i style="width:${100*x/high}%;background:var(--${warm?'orange':'teal'})"></i></div>`;
  $('main').innerHTML=header('SO‑101　/　真实示范离线实验','一张照片够用吗？','把同一次运动交给视频编码器，再试试只增加关节历史。切换示范数量，看哪一种变化值得继续做闭环验证。')
    +`<div class="row toolbar">${controls('训练示范', 'budgetV', [['16','16 条 · 少量'],['40','40 条 · 中等'],['160','160 条 · 完整']], '160')}
      ${controls('对照问题','pairV',pairLabels,pairLabels[0][0])}</div>
    <section class="panel"><div class="overline">01　/　同一把尺子</div><h3 id="titleV"></h3>
      <p class="small" id="whoV"></p><div id="deltaV" aria-live="polite"></div><div id="barV"></div>
      <p class="small">条形从 0 起，越短越好。每条动作等权，统一按 160 条训练示范的各关节标准差计分。绿色标示选中的方案，橙色是对照。视频指 V-JEPA 2.1 的四帧输入，Theia 历史也有四帧，但每帧做全局平均。</p>
      ${chapter('16','实验设计与小数据讨论')}　<a href="examples/analysis/video_budget.csv">90 次读数 ↓</a></section>
    <section class="panel"><div class="overline">02　/　18 个差值</div>
      <div class="line"><h3>把最近 0.4 秒的关节变化也给它</h3>${controls('评分条件','metricV',metricLabels,'correct')}</div>
      <p id="headV"></p><div class="table-scroll"><table><thead><tr><th>视觉</th><th>只有当前关节</th><th>再给历史</th><th>误差减少</th></tr></thead><tbody id="rowsV"></tbody></table></div>
      <div id="lessonV" class="note compact"></div>
      <div class="line"><h3>试着把运动历史错开</h3>${controls('固定模型','modeV',modes.map(k=>[k,keys[k]]),'blind')}</div>
      <div id="brokenV"></div>
      <p class="small">这里只改变验证输入，固定用全部有效动作。错开运动在同一验证轨迹中循环平移约半程，可能引用后面的时刻，禁止用作实际部署。打乱图像改变的是整对相机记录。</p>
      ${chapter('19','复算历史与干预')}　<a href="examples/analysis/motion.csv">36 次新增训练及对照 ↓</a></section>
    <section class="panel"><div class="overline">03　/　时间约束</div>
      <div class="line"><h3>留给动作头和通信的时间</h3>
       <div class="row">${controls('本机实测','encoderV',[['cpu','CPU'],['gpu','共享显卡']],'cpu')}
       ${controls('重规划间隔','gapV',[1,4,8,16].map(x=>[x,x+' 步']),'4')}</div></div>
      <p class="small">示范记录为 30 Hz。以此作假设，扣掉双摄编码的 p95。尚未扣除视频读取、预处理、跨设备传输、动作头和执行通信。</p>
      <div class="table-scroll"><table><thead><tr><th>表征</th><th>编码 p95 / ms</th><th>剩余 / ms</th><th>够编码吗</th></tr></thead><tbody id="timesV"></tbody></table></div>
      <p id="clockV" class="small"></p>${chapter('09','部署前还需要测什么')}　<a href="#train">看策略计时 ↗</a></section>
      <p class="small">同一批 40 条验证轨迹多次用于探索，包含三类目标。离线误差、特征预测与真正完成抓放是不同指标。</p>${db.closedDelay?'<a class="btn" href="#timing">打乱输入时间后，闭环会怎样？ ↗</a>':''}<div id="delayV"></div><div id="historyV"></div>`;
  function tableV(){
    const n=$('budgetV').value,q=b.groups[n],stats=q.methods;
    const [a,c]=$('pairV').value.split('_vs_'),compare=b.contrasts[n][$('pairV').value].action;
    const [low,high]=compare.bootstrap95;
    $('titleV').textContent='用 '+n+' 条示范训练，'+keys[a]+' 相比 '+keys[c]+' 怎样？';
    $('whoV').textContent=fmt(q.anchors)+' 个训练锚点 · '+fmt(q.valid_steps)+' 个有效动作时刻 · 每组 3 个种子 · 3,000 次更新';
    $('deltaV').innerHTML=`<div class="note compact"><strong>误差减少量　${signed(compare.gain.mean,5)}</strong>　${compare.better_seeds} / 3 个种子受益<p>配对 95% 区间 [${signed(low,5)}, ${signed(high,5)}]。${low>0?'在这个比较中，所选方案的平均误差较低。':high<0?'这一档下，对照组平均误差较低。':'区间含零，现有结果难以判断哪组更好。'} 种子 7、19、53 的差值依次为 ${compare.gain.each.map(x=>signed(x,5)).join('　')}。</p></div>`;
    const selected=[a,c,...Object.keys(keys).filter(k=>k!==a&&k!==c)];
    $('barV').innerHTML=selected.map((k,i)=>`<div class="scatter ${i<2?'pickedV':''}"><span>${i===0?'① ':i===1?'② ':''}${keys[k]}</span>${meter(stats[k].fixed_z_mae.mean,.65,i===1)}<strong>${solution(stats[k],'fixed_z_mae')}</strong></div>`).join('');
  }
  function motionV(){
    const n=$('budgetV').value,data=h.groups[n],metric=$('metricV').value;
    $('headV').textContent='仍使用 '+n+' 条训练示范。两边都有三类任务编号、当前关节和相同的主动作头。读数越低越好。';
    $('rowsV').innerHTML=modes.map(k=>{
      const x=data[k][metric].mean,y=data[k+'_q'][metric].mean;
      return `<tr><th>${keys[k]}</th><td>${digit(x)}</td><td>${digit(y)}</td><td>${signed(x-y,5)}</td></tr>`
    }).join('');
    const last=metric==='last'?'第 16 行只对尾部仍有完整动作块的锚点评分。':'';
    $('lessonV').textContent=last+' 不看图像的策略也知道任务类别。示范者已经带着机械臂运动，短期预测可以靠惯性。工件位置与抓空都要另测，不能把这一列当成产线成功率。';
    const r=data[$('modeV').value+'_q'];
    const controls=[['correct','正常'],['no_change','假装没有位移'],['wrong_motion','错开运动'],['wrong_image','打乱图像'],['wrong_text','换错指令']];
    const high=1.03*Math.max(...controls.map(([k])=>r[k].mean));
    $('brokenV').innerHTML=controls.map(([k,title])=>`<div class="scatter"><span>${title}</span>${meter(r[k].mean,high,k==='wrong_motion')}<strong>${solution(r,k)}</strong></div>`).join('');
  }
  function clockV(){
    const device=$('encoderV').value,deadline=1000*+$('gapV').value/30;
    const data=device==='cpu'?db.video_cpu:db.video_gpu;
    $('timesV').innerHTML=['image224','clip224','repeat224','image384','clip384'].map(k=>{
      const p=data[k].p95_ms,gap=deadline-p;
      return `<tr><th>${keys[k]}</th><td>${p.toFixed(2)}</td><td>${signed(gap,2)}</td><td>${gap<0?'已超时':'有余量'}</td></tr>`;
    }).join('');
    $('clockV').textContent='每次请求间隔约 '+deadline.toFixed(2)+' ms。比较受当时并行任务影响。即使有余量，也要测完整链路、高分位抖动和故障处理。';
  }
  $('budgetV').onchange=()=>{tableV();motionV()};
  $('pairV').onchange=tableV;
  $('modeV').onchange=$('metricV').onchange=motionV;
  $('encoderV').onchange=$('gapV').onchange=clockV;
  tableV();motionV();clockV();
  if(db.delay)delayLab();
  if(db.history)historyLab();
}

function historyLab(){
  const data=db.history;
  const titles={blind:'无图',blind_q:'无图＋历史',theia:'双摄',theia_q:'双摄＋历史'};
  const choices=[['all','全部任务'],...tags.map((v,i)=>['s'+i,v+' · 全部']),...data.tasks.map((v,i)=>[i,tags[Math.floor(i/10)].split(' ')[0]+' '+(i%10)+' · '+v.slice(0,9)+'…'])];
  const comparisons=Object.entries(data.pairs).map(([k,v])=>[k,titles[v.left]+' → '+titles[v.right]]);
  $('historyV').innerHTML=`<section class="panel">
    <div class="overline">04　/　换到 LIBERO 模拟器</div><h3>动作猜得更准，结果也一定更好吗？</h3>
    <p>另训练 12 个任务编号控制器。每次在自己的实际轨迹上计算历史，40 个任务各取 5 个起点。试试长程 2 号任务，再切换到目标 6 号。</p>
    <div class="row toolbar">${controls('训练种子','histSeedV',[['all','全部 3 次'],...data.seeds.map(x=>[x,x])],'all')}
    ${controls('闭环任务','histTaskV',choices,'all')}</div>
    <p id="histTextV" class="small"></p>
    <div class="table-scroll"><table><thead><tr><th>输入</th><th>留出误差 ↓</th><th>执行成功 ↑</th><th>成功率 ↑</th></tr></thead><tbody id="outcomesV"></tbody></table></div>
    <p class="small">误差始终使用选中种子的全体验证轨迹。任务选择只改变闭环计数。使用 8 维状态与 24 个差值，各条件都已知任务编号。</p>
    <div class="line"><h3>合并全部任务和种子</h3>${controls('对照方向','histPairV',comparisons,'theia_q_minus_theia')}</div>
    <div class="note compact" id="matchedV" aria-live="polite"></div>
    <p class="small">按共同训练种子和套件内任务重抽。区间覆盖零时，避免据此判定普遍优劣。这里的两个分数都不能替代对实体机械臂的检查。</p>
    ${chapter('20','2,400 次模拟的设计与复算')}　<a href="examples/analysis/history.csv">下载逐回合计数 ↓</a>
  </section>`;
  function review(){
    const seed=$('histSeedV').value,t=$('histTaskV').value;
    const seeds=seed==='all'?[0,1,2]:[data.seeds.indexOf(+seed)];
    const tasks=data.tasks.map((_,i)=>i).filter(i=>t==='all'||t==='s'+Math.floor(i/10)||t===String(i));
    $('histTextV').textContent=tasks.length===1?data.tasks[tasks[0]]:'统计 '+tasks.length+' 个任务，每个种子各 '+tasks.length*5+' 回合。';
    const n=seeds.length*tasks.length*5;
    $('outcomesV').innerHTML=Object.entries(titles).map(([key,label])=>{
      const group=data.groups[key];
      const loss=seeds.reduce((a,s)=>a+group.offline[s].z_mae,0)/seeds.length;
      const wins=seeds.reduce((a,s)=>a+tasks.reduce((v,i)=>v+group.count[s][i],0),0);
      return `<tr><th>${label}</th><td>${loss.toFixed(5)}</td><td>${wins} / ${n}</td><td>${pct(wins,n,2)}</td></tr>`;
    }).join('');
    const q=data.pairs[$('histPairV').value],r=q.matched;
    $('matchedV').innerHTML=`<strong>从${titles[q.left]}到${titles[q.right]}，成功率变化 ${signed(r.delta*100)} 个百分点</strong>
     <p>${r.n} 对初始条件匹配。${r.both_win} 对都成功，${r.both_fail} 对都失败，${r.a_only} 对失去成功，${r.b_only} 对变为成功。95% 描述区间为 [${r.bootstrap95.map(x=>signed(x*100)).join(', ')}] 个百分点。</p>`;
  }
  $('histSeedV').onchange=$('histTaskV').onchange=$('histPairV').onchange=review;
  review();
}

function quiz(start){
  const rows=db.quiz,keys=rows.map(v=>v.unit);
  let answers=get('quiz',{});
  if(!answers||typeof answers!=='object'||Array.isArray(answers))answers={};
  answers=Object.fromEntries(keys.filter(k=>Number.isInteger(answers[k])&&answers[k]>=0&&answers[k]<3).map(k=>[k,answers[k]]));
  const tried=q=>Object.hasOwn(answers,q.unit);
  const right=q=>answers[q.unit]===q.correct;
  const wrong=q=>tried(q)&&!right(q);
  const label=q=>tried(q)?(right(q)?'已答对':'待复习'):'未做';
  const first=rows.find(q=>!tried(q))||rows.find(wrong)||rows[0];
  let i=keys.includes(start)?keys.indexOf(start):rows.indexOf(first);
  $('main').innerHTML=header('学习反馈　/　每章一题','能用自己的话解释吗？','先作答，再读解析。随时回到本章核对证据。每章仅在此浏览器记住最后一次选择。')+`
    <div class="twocol quizLayout">
      <section class="panel" id="unitQ" aria-labelledby="titleQ">
        <p id="tagQ" class="overline"></p>
        <h2 id="titleQ" tabindex="-1"></h2>
        <div id="choicesQ" role="group" aria-labelledby="titleQ"></div>
        <div id="feedbackQ" aria-live="polite" aria-atomic="true"></div>
        <div class="row"><button id="nextQ" class="prime">下一题 →</button><span id="reviewQ"></span></div>
      </section>
      <section class="panel indexQ" aria-labelledby="totalsQ">
        <h3 id="totalsQ"></h3><progress id="progressQ" value="0" max="${rows.length}" aria-label="已答对章节"></progress>
        <p id="legendQ" class="small"></p><div id="gridQ"></div>
        <div class="row"><button id="weakQ">重做错题</button><button id="clearQ">清空记录</button></div>
        <div class="note compact" hidden id="confirmQ">清除本套题的选择？阅读进度会保留。
          <div class="row"><button id="cancelQ">保留</button><button id="yesQ">确认清空</button></div>
        </div>
      </section>
    </div>`;
  const abc='ABC';
  function mark(){
    const q=rows[i],value=answers[q.unit],ok=rows.filter(right).length;
    $('totalsQ').textContent=`答对 ${ok} / ${rows.length} 题`;
    $('progressQ').value=ok;
    $('legendQ').textContent=`✓ 已答对　·　! 待复习 ${rows.filter(wrong).length}　·　未做 ${rows.filter(q=>!tried(q)).length}`;
    $('gridQ').innerHTML=rows.map((item,j)=>`<button data-index="${j}" class="${right(item)?'correct':wrong(item)?'incorrect':''}" ${i===j?'aria-current="step"':''}
      aria-label="${item.unit} ${e(db.docs[item.unit].title)}，${label(item)}" title="${e(db.docs[item.unit].title)}">${item.unit}<span aria-hidden="true">${right(item)?'✓':wrong(item)?'!':''}</span></button>`).join('');
    $('weakQ').disabled=!rows.some(wrong);
    $('clearQ').disabled=!rows.some(tried);
    $('nextQ').textContent=ok===rows.length?'完成自测，返回首页 →':!rows.some(q=>!tried(q))?'复习错题 →':'下一题 →';
    $('choicesQ').querySelectorAll('button').forEach((b,j)=>{
      b.setAttribute('aria-pressed',value===j);
      b.className=value===j?(right(q)?'correct':'incorrect'):'';
      b.querySelector('span').textContent=value===j?(right(q)?'✓':'×'):abc[j];
    });
    $('feedbackQ').innerHTML=tried(q)?`<div class="note compact ${right(q)?'':'reviewQ'}"><strong>${right(q)?'答对了':`再想一步，选项 ${abc[q.correct]} 更合适`}</strong><p>${e(q.explain)}</p></div>`:'';
  }
  function show(focus=false,hide=false){
    const q=rows[i];
    $('tagQ').textContent=`${q.unit}　/　${db.docs[q.unit].title}`;
    $('titleQ').textContent=q.question;
    $('reviewQ').innerHTML=chapter(q.unit,'重读本章');
    $('choicesQ').innerHTML=q.options.map((a,j)=>`<button data-answer="${j}"><span aria-hidden="true">${abc[j]}</span>${e(a)}</button>`).join('');
    $('confirmQ').hidden=true;
    mark();
    if(hide){
      $('feedbackQ').innerHTML='';
      $('choicesQ').querySelectorAll('button').forEach((b,j)=>{
        b.className='';b.setAttribute('aria-pressed','false');b.querySelector('span').textContent=abc[j];
      });
    }
    if(focus)$('titleQ').focus();
  }
  function change(j,hide=false){
    i=j;
    try{history.replaceState(null,'','#quiz-'+rows[i].unit)}catch{}
    show(true,hide);
  }
  $('gridQ').onclick=ev=>{
    const b=ev.target.closest('button[data-index]');
    if(b)change(+b.dataset.index);
  };
  $('choicesQ').onclick=ev=>{
    const b=ev.target.closest('button[data-answer]');
    if(!b)return;
    answers[rows[i].unit]=+b.dataset.answer;
    save('quiz',answers);mark();
  };
  const after=condition=>rows.slice(i+1).concat(rows.slice(0,i+1)).find(condition);
  $('weakQ').onclick=()=>change(rows.indexOf(after(wrong)),true);
  $('nextQ').onclick=()=>{
    const next=after(q=>!tried(q))||after(wrong);
    if(!next){location.hash='home';return}
    change(rows.indexOf(next),wrong(next));
  };
  $('clearQ').onclick=()=>{$('confirmQ').hidden=false;$('cancelQ').focus()};
  $('cancelQ').onclick=()=>{$('confirmQ').hidden=true;$('clearQ').focus()};
  $('yesQ').onclick=()=>{answers={};save('quiz',answers);change(0)};
  show();
}

function delayLab(){
  const data=db.delay;
  const kinds=[['blind','无图'],['theia','Theia'],['image224','V-JEPA 单图'],['clip224','V-JEPA 四帧']];
  const choices=kinds.flatMap(([key,title])=>[[key,title],[key+'_q',title+'＋关节历史']]);
  const labels=[['fresh','输入新鲜'],['front','只延迟前置'],['wrist','只延迟腕部'],['both','延迟双摄'],['state','只延迟关节'],['all','全部延迟'],['skip','全延迟，跳行']];
  $('delayV').innerHTML=`<section class="panel"><div class="overline">03 B　/　让一路观测滞后</div>
    <h3>哪一路输入不能慢？</h3>
    <p>在 40 条 SO‑101 示范里用旧读数替换当前观测。试试将腕部画面换旧，再看无图策略会不会变化。固定 160 条训练示范，三次训练，${fmt(data.eligible)} 个相同的验证锚点。只看前 4 行命令。</p>
    <div class="row toolbar">${controls('表征与状态','sensorV',choices,'clip224_q')}
      ${controls('滞后帧数','lateV',data.delays.map(k=>[k,k+' 帧']),8)}</div>
    <div class="table-scroll"><table><thead><tr><th>输入</th><th>z-MAE ↓</th><th>相对新鲜值的差</th><th>差的 95% 区间</th></tr></thead><tbody id="delayedV"></tbody></table></div>
    <p class="small">正值表示误差增加。区间按训练种子和同一水果的整条示范配对重抽。滞后关节还会改变相对位移的起算点。</p>
    <div class="note compact" id="skipV" aria-live="polite"></div>
    ${chapter('19','复查如何截取动作')}　<a href="examples/analysis/sensor_delay.csv">逐种子数据 ↓</a></section>`;
  const interval=ci=>'['+ci.map(v=>signed(v,5)).join(', ')+']';
  function change(){
    const d=+$('lateV').value,group=data.groups[$('sensorV').value];
    $('delayedV').innerHTML=labels.map(([key,title])=>{
      const v=group[key==='fresh'?key:key+'_'+d];
      return `<tr><th>${title}</th><td>${v.mean.toFixed(5)}</td><td>${key==='fresh'?'参照':signed(v.vs_fresh.change,5)}</td><td>${key==='fresh'?'—':interval(v.vs_fresh.ci)}</td></tr>`;
    }).join('');
    const old=group['skip_'+d].vs_old;
    $('skipV').innerHTML=`<strong>${d} 帧约为 ${(1000*d/data.fps).toFixed(1)} ms</strong>
    <p>假设第 60 帧收到第 ${60-d} 帧观察生成的动作。仍用当时的关节位置。跳过前 ${d} 行后，取编号 ${d} 至 ${d+3} 对照当前 4 行真实命令，误差较从头读变化 ${signed(old.change,5)}，区间 ${interval(old.ci)}。</p>
    <p>这是对录像人为加的滞后。实物跳行可能略过关键接触或退出动作。本项不验证可执行性。</p>`;
  }
  change();
  $('sensorV').onchange=$('lateV').onchange=change;
}

function deploymentLab(){
  const m=db.deployment;
  const graphs=[['fp32','FP32'],['head','仅动作头 INT8'],['w8','W8 存储'],['dynamic','全图动态 INT8']];
  const tests=[['reference','原指令，K=16'],['next','换成下一任务'],['reverse','将单词倒序'],['k8','原指令，K=8'],['k4','原指令，K=4']];
  const timing=(name,q)=>m.latency[name].pixels_to_chunk[q+'_ms'].toFixed(2);
  const ci=interval=>'['+interval.map(x=>signed(100*x,2)).join(', ')+']';
  const score=Object.fromEntries([...graphs,...tests].map(([k])=>[k,m.commands[k]||m.graphs[k]]));
  $('deploymentLab').innerHTML=`<section class="panel">
    <div class="overline">本机 8 查询　/　40,000 步</div>
    <h3>同一份权重，导出 ONNX 后还能做完吗？</h3>
    <p>转换时固定 424 组双摄输入，检查全部 6,784 个夹爪符号。闭环时每个 ONNX 版本重跑 200 回合，使用桌面 CPU 与软件渲染。计时使用另一批单独的请求。</p>
    <div class="table-scroll"><table><thead><tr><th>CPU 图</th><th>MB</th><th>夹爪翻号</th><th>闭环成功</th><th>p50 · ms</th><th>p95 · ms</th></tr></thead>
      <tbody id="ortD">${graphs.map(([k,title])=>{
        const r=m.versions['40000'].methods[k];
        return `<tr><th>${title}</th><td>${(r.bytes/1e6).toFixed(2)}</td><td>${r.grip_flips}</td><td>${score[k].wins} / 200</td><td>${timing(k,'p50')}</td><td>${timing(k,'p95')}</td></tr>`
      }).join('')}</tbody></table></div>
    <p class="small">均为从双摄像素与缓存指令表征到动作块。PyTorch 同口径 CPU 8 线程 p95 为 ${timing('paper_cpu','p95')} ms，显卡为 ${timing('paper_cuda','p95')} ms。未计相机采集和执行机构响应。W8 仅压缩存储。</p>
    <div class="line">${controls('检查夹爪翻转','flipD',graphs,'w8')}
    <span class="small">参考输出离零越近，夹爪越容易翻号</span></div>
    <div id="marginsD" class="table-scroll"></div>
    <h3>换任务词、换语序、换重规划间隔</h3>
    <p>下表使用原生 CUDA 策略，取每个任务前 5 个起点。成功时记下第一次完成的时刻，否则走满 600 步。K 越小，通常越频繁看图。</p>
    <div class="table-scroll"><table><thead><tr><th>条件</th><th>空间</th><th>对象</th><th>目标</th><th>长程</th><th>成功</th><th>调用数</th></tr></thead>
      <tbody id="commandsD">${tests.map(([k,title])=>`<tr><th>${title}</th>${score[k].suites.map(v=>`<td>${v}</td>`).join('')}<td>${score[k].wins} / 200</td><td>${fmt(score[k].queries)}</td></tr>`).join('')}</tbody></table></div>
    <div class="row toolbar">${controls('看配对分歧','effectD',[...graphs.slice(1),...tests.slice(1)],'next')}
      ${controls('起点标准','strictD',[['by_id','相同起点编号'],['identical_initial','三类初始指纹一致']],'by_id')}</div>
    <div class="note compact" id="detailD" aria-live="polite"></div>
    ${chapter('05','语言与间隔')}　${chapter('09','部署与计时')}　<a href="examples/analysis/deployment_040000.csv">逐次结果 ↓</a></section>`;
  function effect(){
    const k=$('effectD').value;
    const base=m.graphs[k]?'CPU FP32 图':'原指令，K=16';
    const x=score[k].paired[$('strictD').value];
    $('detailD').innerHTML=`<strong>对照组为${base}，共 ${x.n} 对</strong><p>只有对照组成功 ${x.a_only} 次，只有所选组成功 ${x.b_only} 次。净变化 ${signed(x.delta_b_minus_a*100,2)} 个百分点。套件内配对重抽任务的 95% 描述区间为 ${ci(x.descriptive_task_bootstrap95)} 个百分点。</p>`;
  }
  function flips(){
    const g=$('flipD').value;
    $('marginsD').innerHTML=`<table><thead><tr><th>训练步数</th><th>|输出| &lt; 0.05</th><th>0.05 至 &lt; 0.25</th><th>≥ 0.25</th></tr></thead>
    <tbody>${[10000,35000,40000].map(n=>`<tr><th>${fmt(n)}</th>${m.versions[n].methods[g].margin.map(x=>`<td>${x.flips} / ${fmt(x.n)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
  }
  $('flipD').onchange=flips;
  $('strictD').onchange=$('effectD').onchange=effect;
  effect();flips();
}

function trainingBudget(){
  const d=db.sizing;
  $('sizing').innerHTML=`<details id="trainingBudget"><summary>小显卡能跑多大的批量？用实测日志估算时间</summary>
    <p>本机主训练始终用 ${d.batch} 对样本算一次对比损失。分片重算或重算前 4 个视觉块，能在不缩小对比批次的情况下节省激活显存。填入可以分给 PyTorch 活动张量的空间，先扣掉其他进程、CUDA 上下文和预留。</p>
    <div class="row toolbar"><label>可用于张量的空间 · MiB<input id="memoryS" type="number" step="1" min="1" max="1000000" value="12000"></label>
      ${controls('计划更新次数','stepsS',[[500,'500 步'],[2000,'2,000 步'],[10000,'10,000 步'],[40000,'40,000 步'],[400000,'400,000 步']],'2000')}</div>
    <div class="table-scroll"><table><thead><tr><th>日志范围</th><th>重算方式</th><th>峰值 MiB</th><th>锚点 / 秒</th><th>推算小时</th><th>超过输入吗</th></tr></thead><tbody id="trainingTable"></tbody></table></div>
    <div class="note compact" id="answerS" aria-live="polite"></div>
    <p class="small">基于本机前 ${fmt(d.steps)} 步各段实际分配峰值和平均吞吐。第一段只有 20 步，冷启动影响大。段间的数据进程数、缓存与并行负载不同。只是按原速外推，未含准备、评测和停机时间。其他显卡速度与所需余量请另行测量。</p>
    ${chapter('04','比较两类重算的代码')}　${chapter('13','算力更少时冻结视觉训练')}</details>`;
  function calculate(){
    if(!valid(['memoryS'])){
      $('answerS').textContent='请检查可用张量空间，填写正整数 MiB。';
      $('trainingTable').innerHTML='';
      return;
    }
    const room=+$('memoryS').value,N=+$('stepsS').value;
    let count=0;
    $('trainingTable').innerHTML=d.segments.map(r=>{
      const hours=N*d.batch/r.anchors_per_second/3600, fits=r.peak_mib<=room;
      count+=Number(fits);
      return `<tr><th>${fmt(r.start)}–${fmt(r.stop)}</th><td>${r.slice?'分片 '+r.slice:'视觉前 '+r.blocks+' 块'}</td><td>${fmt(r.peak_mib,1)}</td><td>${r.anchors_per_second.toFixed(2)}</td><td>${hours.toFixed(2)}</td><td>${fits?'不超':'超出'}</td></tr>`;
    }).join('');
    $('answerS').innerHTML=`<strong>按批量 ${d.batch}，共 ${fmt(N*d.batch)} 个训练锚点</strong><p>${count?`有 ${count} 段记录的张量峰值没有超出输入。先用少量更新实测峰值、显存预留和吞吐。`:'所有记录的峰值都超出输入。先在 CPU 或用缓存特征跑动作头。'}同一帧可能重复抽到。耗时按训练步数乘批量，再除以每秒处理的锚点数。</p>`;
  }
  $('memoryS').oninput=$('stepsS').onchange=calculate;
  calculate();
}

function timing(){
  const d=db.closedDelay;
  const titles={fresh:'新鲜输入',front:'固定相机旧',wrist:'腕部相机旧',both:'两路图像旧',state:'机器人状态旧',all:'全部旧',skip:'全部旧，跳行'};
  const inputs={fresh:[],front:[0],wrist:[1],both:[0,1],state:[2],all:[0,1,2],skip:[0,1,2]};
  const choices=Object.entries(titles);
  $('main').innerHTML=header('时间对齐　/　1,400 次仿真','看的是哪一刻，执行的是哪一行？','每 12 步问一次模型。假设有一路观测晚 4 步，20 Hz 下就是 200 ms。试试把全部输入换旧，再看跳过动作块开头的 4 行能挽回多少。')+
    `<section class="panel">
       <div class="row toolbar">${controls('选择输入条件','shiftMode',choices,'all')}
         ${controls('观察一次规划','shiftTime',[[0,'t = 0 · 起步'],[12,'t = 12 · 第二块'],[24,'t = 24 · 第三块'],[36,'t = 36 · 第四块']],12)}</div>
       <div id="clockT" class="strip"></div>
       <p class="small">每一格是预测的一个动作。绿色带勾的 12 行会依次使用，其他行丢弃。序号从 0 开始。</p>
       <div id="actionCells"></div>
       <div class="note compact" id="sliceT" aria-live="polite"></div>
       <p class="small">这个时间示意表示尚未完成任务时的规划规则。每个条件都自己运行策略。首块都从当前输入起步，后续在每次请求前 4 步保存一份旧输入。</p>
    </section>
    <section class="panel"><div class="line"><h3>换成真实的仿真计数</h3>
      ${controls('任务组','shiftSuite',[['all','40 个任务'],...tags.map((v,i)=>[i,v])],'all')}</div>
      <p>使用课程独立实现第 25,000 步权重。7 组分别从每个任务的前 5 个编号开始。PyTorch CPU 推理，Mesa 软件渲染。没有增加训练。</p>
      <div class="table-scroll"><table><thead><tr><th>条件</th><th>完成次数</th><th>成功率</th><th>相对新鲜输入</th></tr></thead><tbody id="delayRows"></tbody></table></div>
      <div class="line"><h3>全部 40 个任务的成败配对</h3>
      ${controls('比较范围','shiftView',[['by_id','所有相同编号'],['identical_initial','三类初值一致'],['same_inputs_before_intervention','干预前进一步核对']],'by_id')}</div>
      <div id="pairT" aria-live="polite"></div>
      <p class="small">区间在四套件内配对重抽任务 10,000 次，使用同一份模型，起点重复利用。模拟时间和计算实际耗时不同。跳行只在模拟器中研究，在实物上跳过夹紧或退出动作可能造成危险。</p>
      <a href="examples/analysis/closed_delay.csv">逐回合 CSV ↓</a>　${chapter('09','看分析和复查命令')}　${chapter('19','比较 SO‑101 录像的误差')}</section>`;
  function update(){
    const mode=$('shiftMode').value,t=+$('shiftTime').value;
    const row=t>0&&mode==='skip'?4:0;
    const age=j=>t&&inputs[mode].includes(j)?4:0;
    $('clockT').innerHTML=['固定相机','腕部相机','状态'].map((k,j)=>`<div><strong>t = ${t-age(j)}</strong>${k} · ${age(j)?'旧':'当前'}</div>`).join('')+`<div><strong>${t}–${t+11}</strong>执行步号</div>`;
    $('actionCells').innerHTML=Array.from({length:16},(_,j)=>{
      const used=j>=row&&j<row+12;
      return `<span class="${used?'used':''}">${j}<small>${used?'✓':'—'}</small></span>`;
    }).join('');
    $('sliceT').innerHTML=`<strong>使用动作块内编号 ${row} 至 ${row+11}</strong>
      <p>${!t?'所有条件都先发出相同规则下的第一块。此时没有旧输入。':mode==='skip'?`用 t = ${t-4} 的观测规划，从第 5 个动作开始读。按时间算，第一行恰好对应 t = ${t}。模型预测的后半段仍可能不准。`:mode==='all'?`在 t = ${t} 仍按 t = ${t-4} 的观测执行这块的第一个动作。改成“全部旧，跳行”试试。`:mode==='fresh'?'这次查询的两幅图像与状态全部来自当前时刻。':'模型仍将新旧输入合在一次前向计算中，不额外提供哪一路过期的标签。'}</p>`;
    const suite=$('shiftSuite').value,total=suite==='all'?200:50;
    const count=k=>suite==='all'?d.groups[k].wins:d.groups[k].by_suite[+suite];
    $('delayRows').innerHTML=choices.map(([k,title])=>`<tr ${k===mode?'class="selectedRow"':''}><th>${title}</th><td>${count(k)} / ${total}</td><td>${pct(count(k),total,1)}</td><td>${signed(100*(count(k)-count('fresh'))/total,1)} 个百分点</td></tr>`).join('');
    const view=$('shiftView').value;
    const note={by_id:'只按任务和起点编号对应。',identical_initial:'同时要求三类初值指纹一致。',same_inputs_before_intervention:'三类初值、首个预测块以及第一次干预前的双摄与状态都须一致。'}[view];
    const effect=k=>{
      const [b,a]=k.split('_minus_'),x=d.pairs[k][view];
      if(!x)return '<p>该口径没有可比较的回合。</p>';
      return `<div class="note compact"><strong>${titles[b]} 减 ${titles[a]}　${signed(100*x.delta_b_minus_a,2)} 个百分点</strong>
        <p>${x.n} 对中，只有“${titles[b]}”成功 ${x.b_only} 次，只有“${titles[a]}”成功 ${x.a_only} 次。95% 描述区间 [${x.descriptive_task_bootstrap95.map(v=>signed(v*100,2)).join(', ')}] 个百分点。</p></div>`;
    };
    $('pairT').innerHTML=`<p class="small">${note}</p>`+effect((mode==='fresh'?'all':mode)+'_minus_fresh')+effect('skip_minus_all');
  }
  ['shiftMode','shiftTime','shiftSuite','shiftView'].forEach(k=>$(k).onchange=update);
  update();
}

function pairedStarts(){
  const d=db.pairedBoard, ids=Array.from({length:2000},(_,i)=>i);
  const stages=d.pairs.map(({early,late},i)=>[i,fmt(early)+' → '+fmt(late)+' 步']);
  const newest=d.pairs.findIndex(v=>v.early===25000&&v.late===40000);
  const optionsT=db.results.names.map((t,i)=>[i,tags[Math.floor(i/10)].split(' ')[0]+' '+String(i%10).padStart(2,'0')+' · '+t.slice(0,10)+'…']);
  $('pairsPanel').innerHTML=`<details id="pairedPanel"><summary>拆开 2,000 个起点 · 总成功率会掩盖哪些变化？</summary>
    <p>这里单独比较本机 8 查询模型的两个训练时刻。先在黑碗任务的第 00 个起点对齐两段录像，再找一对成败改变的起点。此处的选择独立于上方柱形图。</p>
    <div class="row toolbar">${controls('早期 A → 后期 B','stagesP',stages,newest<0?0:newest)}
    ${controls('保留哪些回合','matchP',[[0,'全部相同编号'],[1,'三项初值指纹都相同']],0)}</div>
    <div class="strip" id="diffP"></div><p id="intervalP"></p>
    <div class="line"><h3>每个格子是一个起点</h3>${controls('查看一个任务','oneP',optionsT,0)}</div>
    <p lang="en" id="taskP"></p>
    <p class="small">✓ 两次都成功　+ 只有后期成功　− 只有早期成功　× 都失败　· 不计入</p>
    <div id="casesP"></div>
    <p id="localP"></p>
    <div class="note compact" aria-live="polite" id="detailP"></div>
    <div id="moviesP"></div>
    <p class="small">点击编号查看结束步。最多 600 步。指纹分别来自原始初态、控制器初始关节和静置后的状态与双路图像。相同也不保证之后每一步完全确定。两次评测复用了相同任务与起点，不能当成两个训练种子。</p>
    ${chapter('05','总表与失败案例')}</details>`;
  const text=['都未完成','仅早期完成','仅后期完成','都完成'],mark=['×','−','+','✓'];
  let chosen=0;
  function draw(reset=true){
    const p=d.pairs[+$('stagesP').value], strict=+$('matchP').value, task=+$('oneP').value;
    const left=d.steps[p.early],right=d.steps[p.late];
    const state=i=>Number(left[i]>0)+2*Number(right[i]>0), ok=i=>!strict||p.same[i]==='1';
    const chosenIds=ids.filter(ok);
    const count=arr=>[0,1,2,3].map(x=>arr.filter(i=>state(i)===x).length);
    const totals=count(chosenIds),n=chosenIds.length;
    $('diffP').innerHTML=[3,2,1,0].map(j=>`<div><strong>${fmt(totals[j])}</strong>${text[j]}</div>`).join('');
    $('intervalP').textContent=`共 ${fmt(n)} 对，${fmt(totals[1]+totals[2])} 对改变成败，净变化 ${signed(100*(totals[2]-totals[1])/n,2)} 个百分点。按任务配对重抽的 95% 描述区间 [${p.ci[strict].map(v=>signed(v*100,2)).join(', ')}] 个百分点。`;
    const base=task*50,part=ids.slice(base,base+50),active=part.filter(ok),c=count(active);
    const hasVideo=t=>d.replays[p.early][t]&&d.replays[p.late][t];
    if(reset)chosen=hasVideo(task)&&ok(base)?0:(active.find(i=>state(i)===1||state(i)===2)??active[0]??base)-base;
    $('moviesP').replaceChildren();
    $('taskP').textContent=db.results.names[task];
    $('casesP').innerHTML=part.map((i,j)=>`<button class="pairBox c${ok(i)?state(i):4}" data-case="${j}" aria-label="起点 ${j}，${ok(i)?text[state(i)]:'不计入'}" aria-pressed="${j===chosen}" ${ok(i)?'':'disabled'}>${String(j).padStart(2,'0')}<span>${ok(i)?mark[state(i)]:'·'}</span></button>`).join('');
    $('localP').textContent=`本任务共 ${active.length} 对，A 成功 ${c[1]+c[3]} 次，B 成功 ${c[2]+c[3]} 次。只在 B 中成功的有 ${c[2]} 个，只在 A 中成功的有 ${c[1]} 个。`;
    if(!active.length){$('detailP').textContent='本任务没有同时满足选择条件的起点。';return}
    const i=base+chosen;
    if(chosen===0&&hasVideo(task)){
      pairedMovies([p.early,p.late].map(k=>({...d.replays[k][task],step:k,n:Math.abs(d.steps[k][i])})));
    }else{
      const alternatives=ids.slice(0,40).filter(t=>hasVideo(t)&&ok(t*50));
      const next=alternatives.includes(task)?task:alternatives[0];
      if(next!==undefined){
        $('moviesP').innerHTML=`<button id="jumpP">查看${next===task?'本任务':'有录像的任务'}的 00 号起点 ↗</button>`;
        $('jumpP').onclick=()=>{$('oneP').value=String(next);draw();$('watchP').open=true;$('watchP').scrollIntoView()};
      }
    }
    const result=v=>v>0?'第 '+v+' 步成功':Math.abs(v)+' 步未达标';
    $('detailP').innerHTML=`<strong>起点 ${String(chosen).padStart(2,'0')} · ${text[state(i)]}</strong>
      <p>A · ${fmt(p.early)} 步权重，${result(left[i])}。B · ${fmt(p.late)} 步权重，${result(right[i])}。</p>
      <p>${p.same[i]==='1'?'三类初始指纹均相同。':'三类初始指纹有差异，不能把结果变化全部归因于权重。'}</p>`;
  }
  $('casesP').onclick=ev=>{
    const b=ev.target.closest('button[data-case]');
    if(!b||b.disabled)return;
    chosen=+b.dataset.case;draw(false);
    $('casesP').querySelector('[aria-pressed=true]').focus({preventScroll:true});
  };
  ['oneP','matchP','stagesP'].forEach(k=>$(k).onchange=()=>draw());
  draw();
}

function pairedMovies(tracks){
  const max=Math.max(...tracks.map(t=>t.n));
  const host=$('moviesP');
  host.innerHTML=`<details id="watchP"><summary>逐帧并排看 · 同一任务的 00 号起点</summary>
    <p class="small">每幅画面的左半是外部相机，右半是腕部。拖动时间，或选一次夹爪切换。相同时间不代表相同动作阶段。较早结束的一侧停在末帧。</p>
    <div class="framesP">${tracks.map((r,i)=>`<section>
      <div class="line"><strong>${i?'B':'A'} · ${fmt(r.step)} 步</strong>
        <a class="small" href="examples/${r.name}.mp4">单看录像 ↗</a></div>
      <video muted playsinline preload="none" id="sideP${i}" aria-label="${fmt(r.step)} 步仿真回放"></video>
      <div id="sideNoteP${i}" class="small"></div></section>`).join('')}</div>
    <label class="line" for="scrubP"><strong id="whenP"></strong><span class="small">每步 50 毫秒</span></label>
    <input id="scrubP" type="range" min="0" max="${max}" step="1" value="0" aria-label="两段录像的共同时间">
    <div class="row">
      <button id="backP">前一帧</button><button id="forwardP">后一帧</button>
      ${tracks.map((r,i)=>`<button data-flip="${r.flips[0]??0}" ${r.flips.length?'':'disabled'}>${i?'B':'A'} · ${r.flips.length?'首次切换 t='+r.flips[0]:'全程未切换'}</button>`).join('')}
    </div>
    <p class="small" id="compareGripP"></p>
    <p class="small">符号描述发送到模拟器的指令。闭合指令无法证明物体已被夹稳。画面取自实际运行，末帧只显示结果。每段独立录像可另行打开。</p></details>`;
  const videos=tracks.map((_,i)=>$('sideP'+i)),bar=$('scrubP');
  function go(t){
    t=Math.max(0,Math.min(max,t));
    bar.value=String(t);
    $('whenP').textContent=`t = ${t}　${(t/20).toFixed(2)} 秒`;
    $('backP').disabled=!t;
    $('forwardP').disabled=t===max;
    const grip=tracks.map((r,i)=>{
      const q=Math.min(t,r.n),v=videos[i],g=r.g*(-1)**r.flips.filter(k=>k<=q).length;
      if(v.readyState>=1)v.currentTime=(q+.1)/20;
      $('sideNoteP'+i).textContent=t>=r.n?`末帧 t=${r.n} · 无新动作`:
        `第 ${Math.floor(q/16)+1} 块 · 第 ${q%16+1} 行 · ${g>0?'闭合 +1':'张开 −1'}`;
      return q===r.n?0:g;
    });
    $('compareGripP').textContent=grip.includes(0)?'至少一侧任务已结束，停止比较指令。':grip[0]===grip[1]?'两侧开合指令同号。继续看物体与夹爪的相对位置。':'开合指令不同。回到上一次重规划，比较两侧手腕的位置。';
  }
  $('watchP').ontoggle=ev=>{
    if(!ev.target.isConnected||!ev.target.open||videos[0].getAttribute('src'))return;
    videos.forEach((v,i)=>{
      v.onloadedmetadata=()=>{if(!v.isConnected)return;v.currentTime=(Math.min(+bar.value,tracks[i].n)+.1)/20};
      v.onerror=()=>{if(v.isConnected&&host.contains(v))$('sideNoteP'+i).textContent='浏览器未能解码，请另行打开录像。'};
      v.preload='auto';v.src='examples/'+tracks[i].name+'.mp4';
    });
    go(0);
  };
  bar.oninput=()=>go(+bar.value);
  $('backP').onclick=()=>go(+bar.value-1);
  $('forwardP').onclick=()=>go(+bar.value+1);
  host.querySelectorAll('[data-flip]').forEach(b=>b.onclick=()=>go(+b.dataset.flip));
  go(0);
}

function forward(){
  const d=db.forward, labels=['双摄图像','文字与调制','八个查询','动作输出','交换输入'];
  const marks=d.steps.map(n=>[n,fmt(n)+' 步']);
  const f=(v,n=4)=>Number(v).toFixed(n),vec=(x,n=4)=>'['+x.map(v=>f(v,n)).join(', ')+']';
  const token=d.language,axes=['X','Y','Z','Rx','Ry','Rz','夹爪'];
  let unit=0,view=0,col=0,dim=6,query=0;
  $('main').innerHTML=header('图 2　/　实测张量','一句话怎样变成夹爪指令？','同一个黑碗任务，取独立训练的 8 查询模型在 t=32 看到的画面。先跟着算出 t=37 的指令，再把相同画面和状态交给另一份权重。')+
    `<div class="row toolbar">${controls('A　观测来自哪次运行','sourceF',marks,25000)}
      ${controls('B　由哪份权重读图','modelF',marks,25000)}
      <button id="resetF">从头看</button></div>
    <div class="forwardCard"><div><img id="frameF" alt="规划时的外部与腕部原始画面">
        <div class="line small"><span>外部 · 256 × 256</span><span>腕部 · 256 × 256</span></div></div>
      <div><div class="overline">t = 32　/　1.60 秒</div><p lang="en">${e(token.text)}</p><p class="small">把盘子和小烤盅之间的黑碗放到盘子上。</p><strong id="typeF"></strong></div></div>
    <div id="stepsF">${labels.map((v,i)=>`<button data-unit="${i}"><small>0${i+1}　</small>${v}</button>`).join('')}</div>
    <section class="panel" id="showF"></section>
    <div class="line"><button id="prevF">← 上一步</button><button class="prime" id="nextF"></button></div>
    <details><summary>这些数怎样核对？训练时还学什么？</summary>
      <p>从 NPZ 读两张原始 RGB、英文和 8 维状态，在 CPU 逐次执行每一组组合。读数已存入网页，切换时浏览器只查表。对角线可以和 GPU 原始动作比较。其余格子是在已发生的观测上重新提问，没有让模拟器执行。</p>
      <p>动作监督把标准化的 16×7 与示范对齐。ATC 从 1,600 维条件向量另接投影头，训练时拉近同一示范的两帧。课程的 JEPA 式实验用预测器拟合未来的表征。辅助目标各自需要自己的训练过程，部署这里的动作头不需要预测未来帧。</p>
      <p>${chapter('03','论文精读')}　${chapter('10','理解 JEPA')}　<a href="#attention">遮挡与注意力 ↗</a>　<a href="scripts/forward_demo.py">复算脚本 ↗</a>　<a href="examples/analysis/forward_0${d.steps.at(-1)}.json">计算记录 ↗</a></p></details>`;
  function draw(){
    const a=+$('sourceF').value,b=+$('modelF').value,row=d.observations.find(v=>v.step===a);
    const c=row.outputs[b],img=db.clips.find(v=>v.name===row.name),k=+$('timeF')?.value;
    if(Number.isFinite(k))draw.tick=k;
    const i=draw.tick??5,t=32+i;
    $('frameF').src=img.frames[2];
    $('typeF').textContent=a===b?'对角线 · 同一策略采集和重算':'交叉对照 · 仅在固定输入上重算';
    $('stepsF').querySelectorAll('button').forEach((btn,j)=>btn.setAttribute('aria-pressed',String(j===unit)));
    const title=['把像素放到同一尺度','让文字改变视觉通道','把 394 个向量读成 8 个','从第 '+(i+1)+' 行读出控制量','只变一个条件，看看符号'][unit];
    let body='';
    const cameras=controls('选一个视角','viewF',[[0,'外部相机'],[1,'腕部相机']],view);
    if(unit===0){
      const v=c.center[view],x=c.normalized[view];
      body=`<p>桌面图中心保留 90% 边长，取 230×230。腕部图保留全幅。两张图各自缩放为 224×224，使用同一套视觉权重。</p>
        <div class="row toolbar">${cameras}${controls('第 112 行、112 列，编号从 0 开始','rgbF',[[0,'红 R'],[1,'绿 G'],[2,'蓝 B']],col)}</div>
        <div class="mathF">(${v[col]} / 255 − ${d.pixel_mean[col]}) / ${d.pixel_std[col]} ≈ <b>${f(x[col],5)}</b></div>
        <p>该像素的三个通道从 ${vec(v,0)} 变成 ${vec(x)}。每 16×16 个像素组成一个图块。每张图有 14×14 = 196 块，再加一个汇总整图的 CLS 位置，共 197 个向量。</p>
        <p class="small">代码入口　resize → transform → images。张量形状 [1, 2, 197, 192] 分别指一个样本、两台相机、每台 197 个位置、每个位置 192 个通道。双摄共享权重，仍需要编码两张图。</p>`;
    }else if(unit===1){
      body=`<p>分词器产生 ${token.ids.length} 个词元。ram、##eki、##n 一起表示 ramekin。每个编号查出 64 个数，重复词也计入均值。</p>
        <div class="wordF">${token.tokens.map((v,j)=>`<span>${e(v)}<small>${token.ids[j]}</small></span>`).join('')}</div>
        <p>均值向量的前三项为 ${vec(token.first)}，除以整条向量的长度 ${f(token.norm)} 后为 ${vec(token.unit)}。保留同一批词元并调换次序，均值在数学上不变。</p>
        <div class="line">${cameras}<span class="small">位置 ${c.token}，通道 0</span></div>
        <div class="mathF">${f(c.gamma)} × (${f(c.marked[view])}) + (${f(c.beta)}) ≈ <b>${f(c.film[view])}</b></div>
        <p>这就是一次 FiLM。第 112 行、112 列所在图块编号是 7×14+7=105。前面有一个 CLS，所以读取位置 106。输入的是经过视觉网络、加过相机标记的特征。文字产生的缩放 γ 和偏置 β 对这个通道的所有位置共享。</p>`;
    }else if(unit===2){
      const m=c.attention[query];
      body=`<p>学习到的查询向量受文字调制。每个查询和 394 个视觉向量做点积、除以 √192，再经过 softmax 得到总和为 1 的权重。下图是初次汇聚时每类位置的权重和。</p>
        <div class="row toolbar">${controls('选一个查询','queryF',c.attention.map((_,j)=>[j,'查询 '+(j+1)]),query)}</div>
        <div class="massF" aria-hidden="true">${m.map(v=>`<i style="width:${100*v}%"></i>`).join('')}</div>
        <div class="keyF">${['桌面图块','腕部图块','两枚 CLS'].map((v,j)=>`<span><i></i>${v}　<b>${pct(m[j],1,2)}</b></span>`).join('')}</div>
        <p>汇聚之后还有两层细化。8 组输出共 8 × 192 = 1,536 个数。前 3 个是 ${vec(c.queries)}。权重高表示本次读入占比高，对动作的实际影响要靠<a href="#attention">遮挡实验</a>另测。</p>
        <div class="mathF">1,536 + 64 = <b>1,600</b></div>
        <p>最后 64 个来自本体感觉。原始 8 维是 ${vec(c.state,3)}，两层网络输出的前 3 个数是 ${vec(c.state_features)}。这里是拼接，两路向量无需一样长。</p>`;
    }else{
      const z=c.standardized[i][dim],u=c.prediction[i][dim],sent=c.controls[i][dim];
      body=`<label for="timeF" class="line">选择动作块中的一行<strong id="tickF">第 ${i+1} 行 · t=${t} · ${f(t/20,2)} 秒</strong></label>
        <input id="timeF" type="range" min="0" max="15" step="1" value="${i}">
        <div class="ticksF"><span>t=32，观察</span><button id="pick37">回到 t=37</button><span>t=47</span></div>`;
      if(unit===3)body+=`<p>1,600 个数进入宽度为 512 的动作头。经过五个残差块，最后一层同时产生 112 个标准化数值，按 16 行、7 列排好。拖动上方滑块不会读到之后的新图。</p>
        <div class="row toolbar">${controls('查看哪一列','axisF',axes.map((s,j)=>[j,(j+1)+' · '+s]),dim)}</div>
        <div class="mathF">${f(z,6)} × ${f(d.std[dim],6)} + (${f(d.mean[dim],6)}) ≈ <b>${f(u,6)}</b></div>
        <p>标准化预测乘训练动作标准差，再加均值。${dim===6?'夹爪列看符号，大于等于零发送 +1 闭合，小于零发送 −1 张开。':'这列限幅到 [−1, +1]，由仿真控制器解释，不能直接读成米或弧度。'}</p>
        <p id="decisionF"><strong>${axes[dim]}　${signed(sent,dim===6?0:5)} ${dim===6?(sent>0?'闭合':'张开'):''}</strong> · ${a===b?'同策略原记录 '+signed(row.actual[i][dim],dim===6?0:5):'交叉组合，没有实际执行'}</p>
        <p class="small">重算的完整指令　${vec(c.controls[i],4)}</p>`;
      else body+=`<p>下表只看夹爪的反标准化数值。每一行固定一份双摄与机器人状态，每一列固定一份权重。25k 表示训练了 25,000 步。先横着看，再竖着看。点击数值可以切换上方的 A 和 B。</p>
        <div class="crossF" style="--cols:${d.steps.length}"><span>A＼B</span>${d.steps.map(n=>`<b>${n/1000}k</b>`).join('')}
        ${d.observations.map(r=>`<b>${r.step/1000}k</b>`+d.steps.map(n=>{const val=r.outputs[n].prediction[i][6];return `<button data-src="${r.step}" data-net="${n}" aria-pressed="${r.step===a&&n===b}">${signed(val,3)}<small>${val>=0?'闭合':'张开'}${r.step===n?' · 原':''}</small></button>`}).join('')).join('')}</div>
        <p>“原”表示本来由同一份权重采集，表中均为 CPU 重算值。这一行在原始 16×7 预测块上，CPU 和 GPU 最大绝对差为 ${row.max_difference.toExponential(2)}。${row.same_as_first?'这一轨迹与 25k 轨迹的初始指纹一致。':'这一轨迹与 25k 轨迹的初始指纹有差异。'}</p>
        <p>即使最初场景一致，前 32 个动作也能让两份观测产生差异。一条指令的正负不能代表整段任务是否成功。到<a href="#results">起点配对</a>看实际执行。</p>`;
    }
    const bar=$('timeF'),focus=bar&&bar===document.activeElement;
    $('showF').innerHTML=`<h2>${title}</h2>`+body;
    $('prevF').disabled=unit===0;
    $('nextF').textContent=unit===4?'重新看双摄 ↺':'下一步 · '+labels[unit+1]+' →';
    for(const id of ['viewF','rgbF','axisF','queryF'])if($(id))$(id).onchange=ev=>{
      const v=+ev.target.value;
      if(id==='viewF')view=v;if(id==='rgbF')col=v;if(id==='queryF')query=v;if(id==='axisF')dim=v;
      draw();$(id).focus({preventScroll:true});
    };
    if($('timeF')){
      $('timeF').oninput=ev=>{const j=+ev.target.value;$('tickF').textContent=`第 ${j+1} 行 · t=${32+j} · ${f((32+j)/20,2)} 秒`};
      $('timeF').onchange=()=>draw();
      if(focus)$('timeF').focus({preventScroll:true});
      $('pick37').onclick=()=>{$('timeF').value='5';draw()};
    }
    $('showF').querySelectorAll('[data-net]').forEach(btn=>btn.onclick=()=>{
      $('sourceF').value=btn.dataset.src;$('modelF').value=btn.dataset.net;draw();
      $('showF').querySelector('[data-net][aria-pressed=true]').focus({preventScroll:true});
    });
  }
  $('stepsF').onclick=ev=>{const b=ev.target.closest('[data-unit]');if(b){unit=+b.dataset.unit;draw()}};
  $('prevF').onclick=()=>{unit=Math.max(0,unit-1);draw()};
  $('nextF').onclick=()=>{unit=(unit+1)%5;draw()};
  $('resetF').onclick=()=>{unit=view=col=query=0;dim=6;draw.tick=5;if($('timeF'))$('timeF').value='5';$('sourceF').value=$('modelF').value='25000';draw()};
  $('sourceF').onchange=$('modelF').onchange=draw;draw();
}
