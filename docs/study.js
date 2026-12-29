/* One read-only explorer for the static release and the optional loopback journal.
   All model strings go through textContent. Board data comes from the Python referee. */
"use strict";
const el = id => document.getElementById(id);
const put = (id, value) => { el(id).textContent = value; };
const make = (tag, text, cls) => {
  const x = document.createElement(tag);
  if (text !== undefined) x.textContent = text;
  if (cls) x.className = cls;
  return x;
};
const cols = "ABCDEFGHJ";
const point = (a,n) => a === n*n ? "pass" : cols[a%n] + (1+Math.floor(a/n));
const num = (x,k=2) => Number.isFinite(x) ? x.toFixed(k) : "—";
const sign = (x,k=2) => Number.isFinite(x) ? (x>0?"+":"") + num(x,k) : "Pending";
const privateView = ["localhost","127.0.0.1"].includes(location.hostname) &&
  new URLSearchParams(location.search).get("view")!=="published";
let data, index = 0, mode = "visits", heat = false, timer, live, following = false;
let currentFrame, lastMoveTime, lastStamp, localState="Snapshot";

/* The board uses SVG coordinates in display order, while point zero is A1 at bottom left. */
function draw(frame,target="board",showHeat=heat) {
  const n = frame.board.length, step = 400/(n-1);
  const x = i => 49+step*i, y = j => 44+step*j;
  const svg = [`<svg viewBox="0 0 495 495" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${n} by ${n} Go board">
  <defs>
   <linearGradient id="wood" x2="0.85" y2="1"><stop stop-color="#f6d69d"/><stop offset="1" stop-color="#dfa769"/></linearGradient>
   <radialGradient id="black" cx=".35" cy=".2" r=".8"><stop stop-color="#495554"/><stop offset=".52" stop-color="#202928"/><stop offset="1" stop-color="#0b1415"/></radialGradient>
   <radialGradient id="white" cx=".3" cy=".24" r=".85"><stop stop-color="white"/><stop offset=".72" stop-color="#fffcf1"/><stop offset="1" stop-color="#d5cdba"/></radialGradient>
   <pattern id="grain" width="73" height="27" patternUnits="userSpaceOnUse"><path d="M0 5 Q15 2 45 4 T73 5 M0 17 Q30 21 73 17" stroke="#99622b" opacity=".12" fill="none"/></pattern>
  </defs><rect x="1" y="6" width="493" height="488" rx="14" fill="#94602d"/><rect x="1" y="1" width="493" height="487" rx="14" fill="url(#wood)"/>
  <rect x="1" y="1" width="493" height="487" rx="14" fill="url(#grain)"/>`];
  for(let i=0;i<n;i++) {
    svg.push(`<path d="M${x(i)} 44v400M49 ${y(i)}h400" stroke="#795429" stroke-width="1.5"/>
      <g text-anchor="middle" fill="#603d1c" font-family="Arial" font-size="16"><text x="18" y="${y(i)+6}">${n-i}</text><text x="${x(i)}" y="480">${cols[i]}</text></g>`);
  }
  for(const [a,b] of [[2,2],[2,n-3],[n-3,2],[n-3,n-3],[(n-1)/2,(n-1)/2]])
    svg.push(`<circle cx="${x(a)}" cy="${y(b)}" r="4.3" fill="#553916"/>`);
  const counts = frame.visits || [], max = Math.max(...counts,1);
  frame.board.forEach((row,j)=>[...row].forEach((stone,i)=>{
    const a = i+(n-j-1)*n, cx=x(i), cy=y(j), r=step*.444;
    if(stone!==".") {
      svg.push(`<circle cx="${cx+1}" cy="${cy+2.7}" r="${r}" fill="#573713" opacity=".45"/>
        <circle cx="${cx}" cy="${cy}" r="${r}" fill="url(#${stone==="X"?"black":"white"})"><title>${point(a,n)} · ${stone==="X"?"Black":"White"}</title></circle>`);
    } else if(showHeat && counts[a]) {
      svg.push(`<circle cx="${cx}" cy="${cy}" r="${r*.9}" fill="#075a45" fill-opacity="${.55+.45*counts[a]/max}"/>
        <text x="${cx}" y="${cy+6}" fill="white" font-size="17" font-weight="bold" text-anchor="middle">${Number(counts[a])}</text>`);
    }
    if(a===frame.move) svg.push(`<circle cx="${cx}" cy="${cy}" r="${r*.88}" fill="${showHeat?"none":"#62edb9"}" stroke="#053e32" stroke-width="4"/>`);
  }));
  // Distinct paint servers keep the live board and the saved example independent.
  el(target).innerHTML=(svg.join("")+"</svg>").replace(/(id="|url\(#)(wood|black|white|grain)/g,"$1"+target+"-$2");
}

function describe() {
  const f=currentFrame, box=el("detail"), n=f.board.length;
  box.replaceChildren();
  if(mode==="input"){
    box.append(make("pre",f.prompt || (f.action==="End"?"Terminal board. No prompt.":f.board.join("\n"))));
    return;
  }
  const numbers = f[mode];
  const total = numbers?.reduce((a,b)=>a+b,0) || 0;
  if(!total){
    box.append(make("p",f.action==="End"?"The last two actions were passes. No search runs on a finished board.":
        mode==="visits"?"No tree visits at this decision.":"No policy output at this decision."));
    return;
  }
  // All bars show a share of the entire distribution, including pass.
  const sorted = numbers.map((v,i)=>[i,v]).filter(d=>d[1]>0).sort((a,b)=>b[1]-a[1]);
  for(const [a,v] of sorted) {
    const row=make("div",undefined,"row"+(f.move===a?" chosen":""));
    const track=make("span",undefined,"track"), fill=make("span",undefined,"fill");
    fill.style.width = (100*v/total)+"%";
    track.append(fill);
    row.append(make("span",point(a,n)),track,make("span",mode==="visits"?v+"/"+total:num(v*100,1)+"%"));
    row.title=(a===f.move?"Played · ":"")+point(a,n)+" · "+v;
    box.append(row);
  }
  box.scrollTop=0;
}

function render(){
  const ex=data.example;
  const moving=following && live?.move;
  const f=moving ? {...live.move, move:live.move.last, prompt:live.move.prompt} : ex.states[index];
  currentFrame=f;
  const end=f.action==="End";
  const scripted=!moving && ex.kind==="scripted";
  put("label",moving?localState+" · "+live.run_id:ex.label);
  const match=f.mode && f.checkpoint;
  const phase=match ? [f.mode==="direct"?"Direct":"Search",f.checkpoint,f.role==="player"?"model":f.role].join(" · ") : "Self-play";
  put("context",moving ? phase+" · Move "+f.ply : end?"Two passes · final score":f.board.length+"×"+f.board.length+" Go · Move "+(index+1));
  put("move",end ? ex.margin===0?"Draw":(ex.margin>0?"Black":"White")+" wins by "+Math.abs(ex.margin) :
      (f.turn===1?"Black":"White")+(f.action==="pass"?" passes":" plays "+f.action));
  put("description",end ? "The referee counts stones and surrounded points, then adds komi for White." :
      f.action==="pass"?"Pass is a legal action. A second consecutive pass ends the game." :
      match && f.role!=="player"?"The ring marks the opponent’s move. This is a fixed evaluation game.":
      f.mode==="direct"?"The ring marks a direct model move. The player chose from legal moves without search.":
      "The ring marks the next move. Compare the search visits with the policy before search.");
  const text=f.text;
  el("liveReason").hidden=!text;
  if(text){
    const reason=text.reason.trim()+(text.stop==="limit"?" … [old run, cut off]":"");
    const result=text.wdl?" · Win / draw / loss "+text.wdl.map(x=>num(100*x,1)+"%").join(" / "):
      text.digits?" · Outcome digit "+text.digits.at(-1)+" · Selected move rating "+text.digits[f.move]:"";
    put("liveReason","Qwen before search · “"+reason+"”"+result+" · Search chose "+text.move.trim()+" ("+f.action+").");
  }
  const simulations=f.visits?.reduce((a,b)=>a+b,0);
  put("budget",simulations??"—");
  put("value",Number.isFinite(f.value)?sign(f.value,3):"—");
  put("reward",Number.isFinite(f.reward)?sign(f.reward,0):"—");
  put("source",moving?"Position before the action in game "+f.game+". A sample of the active batch is shown.":
      scripted?"Scripted check only. No Qwen weights were used. The reward is shown after replay.":"From a saved game. Rewards are shown retrospectively. The player received no future outcome.");
  put("number",moving?localState:index+" / "+(ex.states.length-1));
  el("turn").value=index;
  for(const id of ["back","next","play","turn"]) el(id).disabled=!!moving;
  el("back").disabled=!!moving||index===0;
  el("next").disabled=!!moving||index>=ex.states.length-1;
  el("heat").disabled=!simulations;
  el("follow").hidden=!live?.move;
  put("follow",moving?"Saved game":localState==="Live"?"Show live":"Last board");
  draw(f);describe();
}

function pause(){
  clearInterval(timer);timer=null;
  put("play","▶");el("play").setAttribute("aria-label","Play replay");
}
function seek(i){
  pause(); index=Math.max(0,Math.min(i,data.example.states.length-1));render();
}
function controls(){
  el("turn").max=data.example.states.length-1;
  el("turn").oninput=e=>seek(Number(e.target.value));
  el("back").onclick=()=>seek(index-1);
  el("next").onclick=()=>seek(index+1);
  el("play").onclick=()=>{
    if(timer){pause();return;}
    if(index===data.example.states.length-1)seek(0);
    put("play","Ⅱ");el("play").setAttribute("aria-label","Pause replay");
    timer=setInterval(()=>{index++;render();if(index===data.example.states.length-1)pause();},850);
  };
  el("heat").onclick=()=>{heat=!heat;el("heat").setAttribute("aria-pressed",String(heat));draw(currentFrame);};
  el("follow").onclick=()=>{pause();following=!following;render();};
  for(const view of document.querySelectorAll(".view")) view.onclick=()=>{
    mode=view.dataset.mode;
    for(const v of document.querySelectorAll(".view")) v.setAttribute("aria-pressed",String(v===view));
    describe();
  };
  el("filter").onchange=table;
  el("run").onchange=plot;
  el("metric").onchange=plot;
}

function table(){
  const choice=el("filter").value;
  const rows=el("matrix");rows.replaceChildren();
  for(const a of data.arms.filter(a=>!choice||a.start===choice)){
    const tr=make("tr");
    for(const v of [a.start==="post"?"Post-trained":a.start==="base"?"Base":"Random",a.arm,a.label,a.evaluated+" / "+a.jobs])
      tr.append(make("td",v));
    for(const x of [a.puct,a.direct])
      tr.append(make("td",x==null?"Pending":sign(x)+" pp",x>0?"gain":x<0?"loss":""));
    rows.append(tr);
  }
}

function plot(){
  const k=el("metric").value, box=el("plot"), value=el("run").value;
  const active=value==="live";
  const record=active ? live : data.runs.find(x=>x.id===value);
  const check=record?.audit?.replay, changes=record?.audit?.changes?.final?.adapters;
  el("audit").hidden=!check;
  if(check)put("audit","Replayed "+check.examples.toLocaleString("en")+" positions across "+check.steps+
    " optimizer updates. Maximum absolute loss error "+Math.max(...Object.values(check.maximum_error)).toExponential(2)+"."+
    (changes?" Effective LoRA updates changed "+changes.changed+" of "+changes.modules+" adapted matrices.":""));
  const byBlock=["mean_reward","mean_length","mean_visited"].includes(k);
  const observations=record?.[byBlock?"blocks":active?"curve":"metrics"] || [];
  const pairs=observations.filter(r=>Number.isFinite(r[k])).map(r=>[byBlock?r.block:r.step,r[k]]);
  box.replaceChildren();
  if(!pairs.length){
    const empty=make("div",undefined,"empty");
    empty.append(make("b",active?"Awaiting the first measurement":"No observations yet"),
      make("span",active?"This metric will appear after a completed step or block.":
        record?"No corresponding measurement for this run.":"The scripted rehearsal has no learned parameters."));
    box.append(empty);put("readout","");return;
  }
  const ys=pairs.map(p=>p[1]), lo=k==="mean_reward"?-1:Math.min(0,...ys),hi=k==="mean_reward"||k==="top1"?1:Math.max(...ys,0.01);
  const x=i=>84+865*(i-pairs[0][0])/Math.max(1,pairs.at(-1)[0]-pairs[0][0]);
  const y=v=>234-207*(v-lo)/(hi-lo);
  const lines=[`<svg viewBox="0 0 1000 280" role="img" aria-label="${k} by ${byBlock?"block":"update"}">`];
  for(let i=0;i<=4;i++){
    const v=lo+(hi-lo)*i/4;
    lines.push(`<path d="M84 ${y(v)}h865" stroke="#d4ded2"/><text x="74" y="${y(v)+5}" text-anchor="end" fill="#445f59">${num(v)}</text>`);
  }
  lines.push(`<polyline fill="none" stroke="#006c56" stroke-width="3" points="${pairs.map(([i,v])=>x(i)+","+y(v)).join(" ")}"/>`);
  for(const [i,v] of pairs)
    lines.push(`<circle cx="${x(i)}" cy="${y(v)}" r="${pairs.length<100?4:1.6}" fill="#006c56"><title>${i} · ${num(v,5)}</title></circle>`);
  for(const i of new Set([pairs[0][0],pairs.at(-1)[0]]))
    lines.push(`<text x="${x(i)}" y="262" text-anchor="middle" fill="#445f59">${i}</text>`);
  box.innerHTML=lines.join("")+"</svg>";
  put("readout",(byBlock?"Block ":"Update ")+pairs.at(-1)[0]+" · Latest "+num(ys.at(-1),4)+
    (k==="top1"?" · Training agreement uses the first highest-scoring move in each vector. Other tied moves count as disagreements.":
      k==="mean_reward"?" · Signed outcomes across selected positions, which include both sides.":" · Training diagnostics alone cannot establish stronger play."));
}

/* This uses frozen development predictions only. Selecting a block never touches the live trainer. */
function searchReplay(){
  const runs=data.runs.filter(r=>r.search_diagnostics?.early).reverse();
  if(!runs.length)return;
  const selector=el("searchRun"),block=el("searchBlock"),bars=el("searchBars");
  for(const r of runs)selector.add(new Option(r.id,r.id));
  const current=()=>runs.find(r=>r.id===selector.value).search_diagnostics;
  block.onchange=()=>{
    const d=current(),i=block.selectedIndex,e=d.early.blocks[i],n=e.decisions;
    put("searchSample",n+" decisions with alternatives in the first "+d.opening_plies+
        " moves per game. Minimum legal choices across openings · "+e.minimum_legal+".");
    bars.replaceChildren();
    for(const [label,k,tone] of [["Second visit repeats",e.repeat,"observed"],
      ["Repeats without value",e.neutral,"neutral"],
      ["All "+d.trials+" visits on one move",d.blocks[i].opening.same_target,"whole"]]){
      const row=make("div","","searchRow "+tone),meter=make("progress");
      meter.setAttribute("aria-label",label);
      meter.max=n;meter.value=k;
      row.append(make("span",label),meter,make("strong",k+" / "+n+" · "+num(100*k/n,1)+"%"));
      bars.append(row);
    }
    put("searchEffect","Removing the value term prevented "+e.changed+" repeats and introduced "+
        e.reverse+". The positions, initial move probabilities and random draws stayed the same.");
    el("searchDetails").href="https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/"+
        encodeURIComponent(d.run_id)+"/search.md";
  };
  selector.onchange=()=>{
    block.replaceChildren();
    for(const r of current().blocks)block.add(new Option(String(r.block),String(r.block)));
    block.selectedIndex=block.options.length-1;
    block.onchange();
  };
  selector.onchange();
  el("searchReplay").hidden=false;
}

/* Development-only replay. Counts never enter the match tables or the active worker's progress bar. */
function moveTrace(){
  if(!data.decisions)return;
  const picker=el("tracePick"), body=el("traceRows");
  const show=()=>{
    const r=data.decisions.rows[Number(picker.value)];
    const signed=x=>(x>=0?"+":"")+x.toFixed(3);
    put("traceCaption",r.id+" · Move "+r.ply+" · Qwen value "+signed(r.value));
    draw(r,"traceBoard",false);
    put("traceWhy",r.why);
    put("tracePrompt",r.prompt);
    put("tracePlay","Recorded continuation · "+r.continuation.join(" "));
    body.replaceChildren();
    for(const c of r.table){
      const tr=make("tr");
      if(c.name===r.played)tr.className="played";
      for(const value of [c.name,(100*c.prior).toFixed(2)+"%",(100*c.mixed).toFixed(2)+"%",
                          c.visits,c.q===null?"—":signed(c.q)])tr.append(make("td",value));
      body.append(tr);
    }
  };
  picker.onchange=show;
  show();
  el("moveTrace").hidden=false;
}

function valueReplay(){
  const d=data.values;
  if(!d)return;
  const selector=el("valueBlock");
  for(const b of d.blocks)selector.add(new Option(String(b.block),String(b.block)));
  selector.onchange=()=>{
    const b=d.blocks[selector.selectedIndex],p=b.passes,w=p.win,f=p.first,e=p.example;
    put("valueError","Mean squared error over "+b.games+" games with "+b.draws+" draws. Qwen "+
      num(b.all.network,4)+", search "+num(b.all.search,4)+", always zero "+num(b.zero,4)+
      ", color in hindsight "+num(b.color,4)+". Over the first "+d.opening_plies+
      " moves or until the game ended, Qwen scored "+num(b.opening.network,4)+
      " and search "+num(b.opening.search,4)+". Lower is better. Each game counts equally.");
    put("passTotals","Pass would win in "+w.opportunities+" positions. Search tried it in "+w.visited+
      " and the player took it in "+w.played+". Ending at the first such opportunity for either color "+
      "would have changed "+(f.draw+f.loss)+" game results.");
    const score=data.draws?.blocks[selector.selectedIndex];
    if(score){
      put("drawCounts","Block "+score.block+". In "+score.neither+" of "+score.draws+
        " draws, neither side lost stones or scored any empty points. Draws supplied "+
        score.selected_draws.toLocaleString("en")+" of "+score.selected.toLocaleString("en")+
        " selected positions. The two counts differ because games have different lengths and positions are sampled.");
    }
    el("passCase").hidden=!e;
    if(!e)return;
    const board=e.prompt.trim().split("\n").slice(1,-1).map(row=>row.replaceAll(" ",""));
    const move=cols.indexOf(e.actual[0])+(Number(e.actual.slice(1))-1)*board.length;
    draw({board,move},"valueBoard",false);
    put("valuePrompt",e.prompt);
    put("valueChoice",e.id+" · Move "+e.ply+". "+(e.turn===1?"Black":"White")+" chose "+e.actual+" ("+
      e.actual_visits+" of "+d.trials+" visits). Pass had "+e.pass_visits+" visits and "+
      num(100*e.pass_prior,2)+"% of the network probability. Black minus White after komi would have been "+
      sign(e.pass_margin,0)+" with a pass. The actual final margin was "+sign(e.margin,0)+".");
  };
  selector.selectedIndex=d.blocks.length-1;
  selector.onchange();
  el("valueGraph").src="assets/values.png";
  if(data.draws){
    el("drawGraph").src="assets/draws.png";
    el("drawReplay").hidden=false;
    // Keep the illustrated game fixed when the block selector changes. Load media only on demand.
    // https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/video
    const game=data.draws.blocks.find(b=>b.examples?.both)?.examples.both;
    if(game){
      const [black,white]=game.placed;
      // No removals or awarded empty points. In this draw the difference is exactly komi.
      put("drawScore",`Draw · ${black} = ${white} + ${black-white}. White's ${black-white} points of komi `+
        `offset Black’s extra stones. All ${game.unclaimed} empty points were neutral. Both sides received zero reward.`);
      const movie=el("drawMovie").querySelector("video");
      movie.poster="assets/draw-cover.png";
      movie.src="assets/draw.webm";
      el("drawMovie").hidden=false;
    }
  }
  el("valueDetails").href="https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/"+
    encodeURIComponent(d.run_id)+"/values.md";
  el("valueReplay").hidden=false;
}

function restartReplay(){
  const d=data.recovery;
  if(!d)return;
  const slider=el("retryStep");
  put("retryTotals","A save failed during the post-trained pilot. Repeating "+d.updates+
    " updates from the last checkpoint used the same boards in the same order. The top legal choice changed on "+
    d.changed_moves.toLocaleString("en")+" of "+d.examples.toLocaleString("en")+" positions ("+
    num(100*d.changed_moves/d.examples,3)+"%). Only the recovered attempt continued.");
  slider.min=d.steps[0].step;
  slider.max=d.steps.at(-1).step;
  slider.value=slider.min;
  slider.oninput=()=>{
    const r=d.steps[Number(slider.value)-Number(slider.min)];
    put("retryMeasure","Update "+r.step+" · "+r.changed_moves+" different legal choices in "+
      data.batch_size+" positions. Largest absolute differences in logits "+num(r.logit,5)+
      " and value "+num(r.value,5)+". Batch loss difference "+num(r.loss,5)+
      ". Gradient norm difference "+Number(r.grad_norm.toPrecision(4))+".");
  };
  slider.oninput();
  el("restart").hidden=false;
}

function fixedBatch(){
  const d=data.fit;
  if(!d)return;
  const s=d.summary, select=el("fitBoard");
  put("fitNote","After "+s.updates+" updates, the player "+(s.pass?"met":"did not meet")+
      " the criteria. Maximum error limits per board were "+s.kl_limit+" nats for policy KL and "+
      s.value_limit+" for outcome prediction. This tests memorization on training examples.");
  for(const [i,p] of d.positions.entries())select.add(new Option("Board "+(i+1),i));
  select.onchange=()=>{
    const i=Number(select.value), p=d.positions[i];
    put("fitPrompt",p.prompt);
    put("fitOutput","Search target "+p.target+". Initial move "+p.initial_move+" with value "+
      sign(p.initial_value,3)+". Final move "+p.final_move+" with value "+sign(p.final_value,3)+
      ". Observed outcome "+sign(p.outcome,0)+". Final KL "+s.final.position_kl[i].toPrecision(4)+" nats.");
  };
  select.onchange();
  el("fitGraph").src="assets/fit.png";
  el("fit").hidden=false;
}

/* Use a common recorded Black opening and keep the live self-play board independent. */
function matchReplay(records){
  const runs=records.filter(r=>r.paired && r.evaluation).slice().reverse();
  if(!runs.length)return;
  const selector=el("matchRun"),stage=el("matchStage");
  selector.replaceChildren();
  for(const r of runs)selector.add(new Option(r.id+" · "+r.kind,r.id));
  const current=()=>runs[selector.selectedIndex];
  stage.onchange=()=>{
    const r=current(),p=r.paired,m=p.moves[stage.selectedIndex];
    draw({board:p.board,move:m.move},"matchBoard",false);
    put("matchPrompt",p.prompt);
    put("matchOutput","Black played "+m.action+(m.visits===null?"":" with "+m.visits+" visits")+
      " against the tactical bot. Qwen assigned the move "+num(m.probability*100,2)+
      "% probability and predicted a signed outcome of "+sign(m.value,3)+
      ". The final margin was "+sign(m.margin,0)+" for Black after komi ("+m.actual_points+
      (m.actual_points===1?" point).":" points)."));
  };
  selector.onchange=()=>{
    const r=current(),id=encodeURIComponent(r.id);
    stage.replaceChildren();
    for(const [i,m] of r.paired.moves.entries())
      stage.add(new Option((m.mode==="puct"?"Search":"Direct")+" · "+m.checkpoint,i));
    el("matchChart").src=el("matchLink").href="assets/match-"+id+".png";
    el("matchDetails").href="https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/"+id+"/experiment.md#matched-evaluation";
    stage.onchange();
  };
  selector.onchange();
  el("pairedMoves").hidden=false;
}

// Extreme examples from the matched games. One hypothetical legal move is never scored as a game.
/* Reproduce the separate chat answer verbatim. Legal recommendations get a board marker. */
function languageReplay(d){
  const pos=el("languageCase"),stage=el("languageStage"),panel=el("languageResults");
  const names={start:"Before Go updates",first:"After the first block",final:"After the last block"};
  for(const id of ["languageBoard","languagePrompt","languageHistory","languageAnswer","languageCheck"])
    el(id).replaceChildren();
  pos.replaceChildren();
  stage.replaceChildren();
  panel.hidden=!d;
  put("languageNote",d?.note||"The prompts are fixed. Answers are pending.");
  if(!d)return;
  d.boards.forEach((b,i)=>pos.add(new Option(b.label,i)));
  stage.onchange=()=>{
    const b=d.boards[pos.selectedIndex],r=b.answers[stage.value];
    draw({board:b.board,move:r.move},"languageBoard",false);
    put("languageAnswer",r.answer);
    put("languagePrompt",r.prompt);
    put("languageCheck",r.finding+(r.stop==="limit"?" The answer reached the token limit.":"")+
      (b.truth?" Referee check. "+b.truth:""));
    put("languageHistory",(b.side?b.side+" to play. ":"")+"The Go player chose "+b.played+
      " in the game. It used the checkpoint labeled “"+names[b.active]+"”.");
  };
  pos.onchange=()=>{
    const b=d.boards[pos.selectedIndex];
    stage.replaceChildren();
    for(const key of Object.keys(names))if(key in b.answers)stage.add(new Option(names[key],key));
    stage.value=b.active;
    stage.onchange();
  };
  pos.onchange();
}

function captureReplay(games){
  const box=el("captureReplay"),picker=el("captureCase"), view=el("captureView");
  const list=[];
  picker.replaceChildren();
  for(const g of games.filter(Boolean).reverse()){
    for(const outcome of ["win","loss"]){
      const r=g.captures?.examples?.[outcome];
      if(!r)continue;
      picker.add(new Option((g.label||"Post, original test")+" · "+outcome,String(list.length)));
      list.push([g,r]);
    }
  }
  box.hidden=!list.length;
  if(box.hidden){
    for(const id of ["captureBefore","captureAfter","captureAction","captureRoot","captureHeading","captureResult","capturePrompt"])el(id).replaceChildren();
    view.onchange=picker.onchange=null;
    return;
  }
  view.onchange=()=>{
    const [g,r]=list[picker.selectedIndex];
    const hypothetical=view.value==="alternative" && r.outcome==="loss";
    const a=hypothetical?r.capture:r.played;
    const next=hypothetical?r.alternative:r.actual;
    draw({board:r.board,move:a.action,visits:r.counts},"captureBefore",true);
    draw({board:next},"captureAfter",false);
    put("captureHeading",hypothetical?"If Qwen played "+a.name:"After the actual move");
    put("captureRoot","Opening "+r.opening+" · "+r.color+" to play · Move "+r.ply+". Network value "+sign(r.value,3)+".");
    const result=a.q===null?"no return estimate":"mean return "+sign(a.q,3);
    put("captureAction",a.name+" · "+(100*a.p).toFixed(2)+"% prior · "+a.visits+" visits · "+result+". "+a.stones+" opposing "+(a.stones===1?"stone":"stones")+" removed.");
    put("captureResult","In the game Qwen played "+r.played.name+" and "+(r.outcome==="win"?"won":"lost")+" by "+Math.abs(r.margin)+" after "+r.length+" moves.");
    put("capturePrompt",r.prompt);
    el("captureEvidence").href="https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/"+(g.key?g.id:"head-to-head")+"/experiment.md#capture-decisions";
  };
  picker.onchange=()=>{
    view.value="actual";
    view.disabled=list[picker.selectedIndex][1].outcome==="win";
    view.onchange();
  };
  picker.onchange();
}

/* Final board pairs share one opening. Scores always refer to the trained player. */
function showDuel(original,more=[]){
  if(!original)return;
  // All results are paired within a checkpoint. Only the reserved repeat has a second set of openings.
  const choices=[original,...more], picker=el("duelCase");
  picker.replaceChildren();
  for(const entry of choices)picker.add(new Option(entry.label||"Post, original test",entry.id));
  picker.selectedIndex=choices.length-1;
  el("duelChoice").hidden=!more.length;
  picker.onchange=()=>{
    const row=choices[picker.selectedIndex];
    const folder=row.key?row.id:"head-to-head";
    el("duelReport").href="https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/"+folder+"/experiment.md";
    showPair(row);
  };
  picker.onchange();
}

// In both games Black moves first. Order the two columns by which checkpoint plays Black.
function showFirstMoves(d,i,mode){
  const block=el("firstMoves");
  block.hidden=!d.first_moves;
  if(block.hidden){
    // Historical records may lack decision vectors. Remove stale boards as well as hiding the section.
    for(const role of ["Trained","Initial"]){
      el("first"+role).replaceChildren();
      put("pick"+role,"");
      put("stats"+role,"");
    }
    return;
  }
  for(const role of ["Trained","Initial"]){
    const r=d.first_moves.find(x=>x.i===i && x.mode===mode && x.side===role);
    const visits=r.counts;
    draw({board:r.board,move:r.action,visits},"first"+role,mode==="puct");
    put("pick"+role,role+" as Black · "+r.move);
    let status="Value "+sign(r.value,3)+". Top policy move "+r.top+" at "+num(100*r.top_p)+"%.";
    if(r.top!==r.move)status+=" Played "+r.move+" at "+num(100*r.p)+"%.";
    if(r.q!==null)status+=" "+r.visits+" of "+d.trials+" visits to "+r.move+", mean return "+sign(r.q,3)+".";
    else status+=" Direct play uses the policy alone.";
    if(r.ties>1)status+=" Tied with "+(r.ties-1)+" other moves.";
    put("stats"+role,status);
  }
}

function showPair(d){
  const opening=el("duelOpening"),mode=el("duelMode");
  opening.replaceChildren();
  d.openings.forEach((h,i)=>opening.add(new Option((i+1)+" · "+h.length+" moves",i)));
  mode.onchange=opening.onchange=()=>{
    const i=opening.selectedIndex,s=d.scores[mode.value];
    showFirstMoves(d,i,mode.value);
    const alt=d.endings?.[mode.value];
    put("duelEnding",alt?"What if either side took its first winning second pass? Trained points would be "+
        alt.points+" / "+alt.games+". This replay changes "+alt.changes.length+" game scores. The measured result above stays unchanged.":"");
    put("duelMoves","Opening moves · "+d.openings[i].map(m=>point(m,d.size)).join(" "));
    const tally=(value,word,plural=word+"s")=>value+" "+(value===1?word:plural);
    put("duelSummary","Trained player · "+s.points+" / "+s.games+" points · "+
      [tally(s.wins,"win"),tally(s.draws,"draw"),tally(s.losses,"loss","losses")].join(", "));
    for(const side of [1,-1]){
      const color=side===1?"Black":"White";
      const r=d.games.find(g=>g.opening_id===i && g.mode===mode.value && g.color===side);
      draw({board:r.board},"duelBoard"+color,false);
      const result=r.points===1?"Win":r.points===0?"Loss":"Draw";
      put("duel"+color,color+" · "+result+" · margin "+sign(r.margin*side,0)+" · "+r.moves.length+" moves");
    }
  };
  mode.onchange();
  el("headToHead").hidden=false;
}

// The root choices are simulations on the same board. Only one move was played.
function latePasses(data) {
  if(!data)return;
  const panel=el("latePasses"),picker=el("latePicker");
  put("lateMethod",data.method+" These training examples were chosen after inspection. A ring marks a played stone. A pass places no stone.");
  function choose(i){
    const row=data.cases[i];
    [...picker.children].forEach((button,j)=>button.setAttribute("aria-pressed",String(i===j)));
    draw(row,"lateBoard",false);
    put("lateVerdict",row.description);
    const rows=[["pass",row.passed],[row.placement,row.compared]];
    evidenceGrid("lateNumbers",["Move","Qwen","After noise","Visits"],
      rows.map(([move,x])=>[move,num(100*x.raw,3)+"%",num(100*x.mixed,2)+"%",x.visits+"/"+data.trials]));
    put("lateChecked",row.mechanism??(row.q===null?"Search never tried pass, so it never saw that win.":
        "Every simulation of pass returned "+sign(row.q,0)+" for "+row.actor+"."));
    el("lateSequence").replaceChildren(...row.sequence.map((move,k)=>{
      const tile=make("li",move,move==="pass"?"passed":move===row.action?"played":"other");
      tile.title="Simulation "+(k+1)+" · "+move;
      return tile;
    }));
    put("lateTitle",row.actor+"’s answer before search · "+row.tokens+" tokens");
    put("lateResponse",row.answer);
    el("lateResponse").scrollTop=0;
    put("lateIssue",row.issue);
    put("latePrompt",row.prompt+"\n\n"+JSON.stringify({game:row.id,ply:row.ply,value:row.value,
      marginIfPass:row.margin,meanReturnPass:row.q},null,2));
  }
  picker.replaceChildren(...data.cases.map((row,i)=>{
    const button=make("button",row.status+" · "+row.action);
    button.type="button";
    button.setAttribute("aria-controls","lateDetails");
    button.onclick=()=>choose(i);
    return button;
  }));
  choose(0);
  panel.hidden=false;
}

function passExamples(examples) {
  const panel=el("passExamples"),picker=el("passGame"),a=el("passPrior"),b=el("passLast");
  if(!examples||!examples.games.length)return;
  put("passIntro",examples.summary);
  picker.replaceChildren(...examples.games.map((e,i)=>new Option(e.moves.join(" → ")+" · "+e.winner+" won by "+e.margin,i)));
  function show(key){
    const game=examples.games[Number(picker.value)],r=game[key];
    a.textContent=game.prior.actor+" · first pass";
    b.textContent=game.last.actor+" · second pass";
    a.setAttribute("aria-pressed",String(key==="prior"));
    b.setAttribute("aria-pressed",String(key==="last"));
    draw({board:r.board},"passBoard",false);
    put("passVerdict","Turn "+r.ply+" · "+r.actor+(r.score>0?" won":" lost")+" by "+Math.abs(r.score));
    put("passPolicy","Pass probability "+num(100*r.policy)+"% · "+r.visits+"/"+r.budget+
        " visits · mean return for passing "+sign(r.q,3)+" from "+r.actor+"’s perspective.");
    put("passAccuracy",key==="last"?game.issue:"A pass gave the other player a chance to end the game immediately. The first pass alone did not end it.");
    put("passTitle",r.actor+" before search · "+r.tokens+" generated tokens");
    put("passResponse",r.answer);
    el("passResponse").scrollTop=0;
    put("passData",r.prompt+"\n\n"+JSON.stringify({game:game.id,previous:r.last,legalActions:r.legal,
      policyPass:r.policy,rootValue:r.value,meanReturnPass:r.q,signedFinalMargin:r.score},null,2));
  }
  a.onclick=()=>show("prior");
  b.onclick=()=>show("last");
  picker.onchange=()=>show("last");
  show("last");
  panel.hidden=false;
}

// Both the published table and the board views come from the offline replay of archived matches.
function evidenceGrid(id,headers,rows,links=[]){
  const grid=make("table"),head=grid.createTHead().insertRow(),body=grid.createTBody();
  for(const name of headers)head.append(make("th",name));
  rows.forEach((row,i)=>{
    const line=body.insertRow();
    row.forEach((value,k)=>{
      const cell=line.insertCell();
      cell.dataset.label=headers[k];
      if(k===0&&links[i]){
        const a=make("a",value);
        a.href=links[i];
        cell.append(a);
      }else cell.textContent=value;
    });
  });
  el(id).replaceChildren(grid);
}

function showMatches(m,d){
  if(m){
    evidenceGrid("comparisons",m.fields,m.rows.map(r=>m.keys.map(k=>r[k])),m.rows.map(r=>r.url));
    put("comparisonNote",m.description+" A dash means no separate score in this row.");
    el("checkpointTable").hidden=false;
  }
  if(!d)return;
  put("randomNote",d.note);
  put("randomStory",d.story);
  put("randomMath",d.check);
  if(d.simulation){
    put("simulatedPass",d.simulation.note);
    const labels=["Black loss","Draw","Black win"];
    const hypothetical=d.simulation.rows.map(([z,...rest])=>[labels[Number(z)+1]+" ("+Number(z)+")",...rest]);
    evidenceGrid("simulatedVisits",d.simulation.columns,hypothetical);
  }
  evidenceGrid("randomCounts",["Qwen","W/D/L","Qwen passes","Bot passes","Expected","Behind","Capture"],d.rows);
  const t=d.trial,picker=el("randomChoice");
  picker.replaceChildren(new Option("Pass · played","0"));
  t.choices.forEach((p,i)=>picker.add(new Option(p.action+" · legal capture",String(i+1))));
  // This trace records one total visit count, so pass only the stones to the SVG renderer.
  const actual={board:t.board};
  draw(actual,"randomOriginal",false);
  picker.onchange=()=>{
    const r=t.choices[picker.selectedIndex-1];
    draw(r||actual,"randomBoard",false);
    put("randomTitle",r?"After "+r.action+" · hypothetical":"After Black passes · observed");
    put("randomScore",r?
      "Black captures "+r.captures+". Current Black area margin "+sign(r.margin,0)+". White would play next. The eventual winner is unknown.":
      "Black loses by "+(-t.margin)+" points. Two consecutive passes end the game.");
  };
  picker.onchange();
  el("randomPlay").hidden=false;
}

function populate(){
  showMatches(data.matches_summary,data.uniform_audit);
  if(data.review){
    const r=data.review;
    put("replayCounts",`Across ${r.games.toLocaleString("en")} complete games, search examined a game-ending pass on ${r.visited_second_pass.toLocaleString("en")} turns. Its score always agreed with the referee. On ${r.played_known_loss} turns, the player chose a losing pass with a legal placement available.`);
    evidenceGrid("replayRules",["Move selection rule","Known losing passes chosen"],
      [["Sampled from visits",r.sampled_known_loss],["Most visits",r.greedy_known_loss]]);
    el("reviewPasses").hidden=false;
  }
  passExamples(data.early_passes);
  latePasses(data.late_passes);
  if(data.postponement) {
    const hold=data.postponement;
    put("stopDate","Research status · "+hold.date);
    put("stopSummary",hold.summary);
    put("stopDetail",hold.detail);
    put("stopUsage",hold.hardware);
    el("postponement").hidden=false;
  }
  if(data.primary_status)put("primaryStatus",data.primary_status);
  if(data.early_searches){
    put("replayNote",data.early_searches+" ");
    const a=make("a","Independent search replay ↗");
    a.href="https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/reviews/48-search-replay.md";
    el("replayNote").append(a);
    el("replayNote").hidden=false;
  }
  if(data.terminal_status){
    el("terminalStatus").hidden=false;
    put("terminalStatus",data.terminal_status+" ");
    const a=make("a","View evidence and selection checks ↗");
    a.href="https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/dev-language-post-S-terminal-02/experiment.md";
    el("terminalStatus").append(a);
  }
  if(data.numeric_status){
    el("numericStatus").hidden=false;
    put("numericStatus",data.numeric_status);
  }
  if(data.decode){
    const timing=data.flow||data.partition||data.compact_decode||data.decode;
    put("decodeNote",[data.scheduling,timing.summary,data.input_widths].filter(Boolean).join(" ")+" ");
    const ref=make("a","View decoder checks ↗");
    ref.href="https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/reports/experiments/"+timing.id+"/experiment.md";
    el("decodeNote").append(ref);
    el("decodeNote").hidden=false;
  }
  if(data.language_opening||data.greedy_language){
    const r=data.language_opening||data.greedy_language;
    if(data.language_opening)el("firstAnalysis").querySelector("h3").textContent="First completed search · sampled explanation";
    put("openingSummary",r.summary);
    if(data.language_opening){
      const size=Math.sqrt(r.visits.length-1),board=Array(size).fill(".".repeat(size));
      const total=r.visits.reduce((a,b)=>a+b,0);
      const toggle=el("openingToggle");
      const show=(visits)=>{
        const view=board.slice();
        if(!visits&&r.move<size*size){
          const j=size-1-Math.floor(r.move/size),i=r.move%size;
          view[j]=view[j].slice(0,i)+"X"+view[j].slice(i+1);
        }
        draw({board:view,move:r.move,visits:r.visits},"openingBoard",visits);
        put("openingMode",visits?"Search on an empty board":"Black played "+r.action);
        put("openingMeaning",visits?"Numbers show how often search visited each point. Pass received "+
          r.visits.at(-1)+" of "+total+" visits. The ring marks the move drawn from these counts.":
          "Qwen assigned "+num(100*r.policy[r.move],2)+"% to "+r.action+" before exploration. "+
          "Search visited it "+r.visits[r.move]+" times. Only this move was played.");
        toggle.textContent=visits?"Show the move played":"Show all visits";
        toggle.onclick=()=>show(!visits);
      };
      put("openingSearch",r.search);
      el("openingDisplay").hidden=false;
      show(true);
    }
    put("openingWords",r.reason);
    put("openingCheck",r.check||"");
    const moves=r.policy.map((p,i)=>[point(i,9),p,r.visits?.[i]??null]);
    put("openingRaw",r.prompt+"\n\n"+JSON.stringify({move:r.action,wdl:r.wdl,value:r.value,
      columns:["move","prior","visits"],moves},null,2));
    el("firstAnalysis").hidden=false;
    if(data.sampled_failure){
      const trial=data.sampled_failure,detail=make("details");
      detail.append(make("summary","Sampling with the diagram · why the GPU ran out of memory"),
        make("p",trial.summary),make("pre",trial.prompt),make("pre",trial.reason),make("p",trial.check));
      el("firstAnalysis").append(detail);
    }
    if(data.language_opening&&data.greedy_language){
      const old=data.greedy_language,prior=make("details");
      prior.append(make("summary","Earlier greedy answer and why play stopped"),make("p",old.summary),
        make("pre",old.reason),make("p",old.check));
      el("firstAnalysis").append(prior);
    }
  }
  if(data.stopped_language){
    put("cappedNote",data.stopped_language.summary+" First answer at cutoff · “"+data.stopped_language.reason.trim()+"…”");
    el("cappedNote").hidden=false;
  }
  // Keep the first two consecutive turns visible after the final model is released.
  const stages=[
    ["Token probabilities",data.az_first,data.az],["Token probabilities",data.az],
    ["Proven pass targets",data.terminal_first,data.terminal],["Proven pass targets",data.terminal],
    ["Written scores",data.numbers_first,data.numbers],["Written scores",data.numbers]
  ];
  for(const [label,experiment,complete] of stages){
    if(!experiment)continue;
    const first=Boolean(experiment.summary),box=el("primaryExamples");
    const heading=make("h3",label+(first?" · first self-play block":" · final self-play block"));
    const series=experiment===data.terminal||experiment===data.terminal_first?"terminal":
      experiment===data.az||experiment===data.az_first?"az":"numbers";
    if(first)heading.id={az:"firstBlock",terminal:"terminalBlock",numbers:"numericBlock"}[series];
    box.append(heading);
    const charts=[];
    if(first)box.append(make("p",experiment.summary),make("p",experiment.timing));
    if(!complete)charts.push(["training","Losses, signed reward and search diversity"]);
    if(experiment.evaluation)charts.push(["match","Paired scores with opening intervals"]);
    if(experiment.selfplay_comparison){
      charts.push(["shared","What changed on the same self-play inputs?"]);
      for(const line of data[series+"_comparison"])
        box.append(make("p",line));
    }
    if(first&&experiment.case){
      box.append(make("h4","Which point did White just occupy?"),make("p",experiment.case));
      charts.push(["first","White plays G3 and Black then recommends the same occupied point"]);
    }
    if(!first&&Object.keys(experiment.observed.examples).length)
      charts.push(["examples","Moves before and after search"]);
    for(const [key,caption] of charts){
      const a=make("a"),figure=make("img");
      figure.src="assets/"+key+"-"+experiment.training.run_id+".png";
      figure.alt=label+" · "+caption;
      a.href=figure.src;
      a.append(figure);
      box.append(a);
    }
    if(experiment.evaluation){
      const metric=series+"_passes",d=data[metric];
      if(d){
        const choices=make("div");
        choices.id=metric;
        choices.className="table evidence";
        choices.tabIndex=0;
        box.append(make("h4","When did each player pass?"),choices,make("p",d.note));
        evidenceGrid(metric,d.columns,d.rows);
      }
    }
    // The consecutive-turn illustration applies only to the starting probability player.
    const displayed=first&&!experiment.case?[]:Object.values(experiment.observed.examples);
    for(const x of displayed){
      const sample=make("article"),score=x.reward===1?"Win":x.reward===-1?"Loss":"Draw";
      const cap=x.stop==="eos"?"":" [incomplete]";
      sample.append(make("h3",score+" for the mover · turn "+x.ply),
        make("pre","Qwen · “"+x.reason.trim()+cap+"”"),
        make("p","Favorite "+x.favorite+" · value "+sign(x.value,3)+". Search played "+x.token.trim()+
          " ("+x.action+") with "+x.visits[x.move]+" / "+x.visits.reduce((a,b)=>a+b,0)+" visits."));
      sample.querySelector("pre").classList.add("response");
      if(x.digits)sample.append(make("pre","Move digits A1 to J9, then pass\n"+
        x.digits.slice(0,-1).match(/.{1,9}/g).join("\n")+"\nOutcome digit "+x.digits.at(-1)));
      const detail=make("details");
      detail.append(make("summary","Prompt and full prediction"),make("pre",x.prompt+"\n"+JSON.stringify(
        {reason:x.reason,outcome:x.wdl,digits:x.digits,digit_tokens:x.digit_tokens,
          value:x.value,policy:x.policy,visits:x.visits},null,2)));
      sample.append(detail);
      box.append(sample);
    }
    box.hidden=false;
  }
  const c=data.counts,d=data.assessment.decisions["base-A"];
  put("completed",c.evaluated);put("denominator","/ "+c.jobs);
  el("progress").max=c.jobs;el("progress").value=c.evaluated;
  put("progressNote",c.development+" development "+(c.development===1?"run":"runs")+" trained. Counted separately.");
  if(data.projection) {
    put("estimate",data.projection);
    el("workload").hidden=false;
  }
  if(data.snapshot) {
    put("observation","Last recorded snapshot · "+data.snapshot);
    el("observation").hidden=false;
  }
  put("decision","Base A · "+d.successes+" successful seeds out of "+d.observed+" evaluated. Primary result "+d.verdict+"."+
    (d.interval?" Exact 95% interval "+d.interval.map(x=>num(x,3)).join(" to ")+". One-sided p = "+num(d.p,6)+".":""));
  for(const r of data.runs.slice().reverse()){
    el("run").add(new Option(r.id,r.id));
    if(r.kind==="timing") continue;
    const div=make("details"), title=r.id+" · "+r.kind;
    div.append(make("summary",title));
    for(const m of ["puct","direct"]){
      const g=r.evaluation?.gains[m]?.primary;
      div.append(make("p",(m==="puct"?"With search":"Direct play")+" · "+
        (g?num(g.start)+"% to "+num(g.final)+"% ("+sign(g.delta)+" pp)":"Pending")));
    }
    el("dev").append(div);
  }
  if(!data.runs.length) el("run").add(new Option("Awaiting Qwen",""));
  index=Math.max(0,Math.floor(data.example.states.length/2)-1);
  controls();render();plot();table();searchReplay();moveTrace();valueReplay();restartReplay();fixedBatch();matchReplay(data.runs);showDuel(data.duel,data.challenges);
  captureReplay([data.duel,...(data.challenges||[])]);
  const methods=el("methodRows");
  for(const entry of data.methods||[]){
    const tr=make("tr"),th=make("th"),link=make("a",entry.name);
    link.href=entry.link.startsWith("https://")?entry.link:
      "https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/main/"+entry.link;
    th.scope="row";th.append(link);tr.append(th);
    for(const key of ["network","training","choice","reason"])tr.append(make("td",entry[key]));
    methods.append(tr);
  }
  languageReplay(data.language);
}

/* Display stop and freshness separately from the last recorded move. A timestamp can
   become stale even when the file is unchanged, so recompute this state every poll. */
function workerState(row) {
  if(row.error)return "Error";
  if(row.paused)return "Paused";
  if(row.verified || (row.complete && !["training","fit"].includes(row.starting?.phase)))return "Finished";
  if(Date.now()-Date.parse(row.at)>75000)return "Snapshot";
  return row.complete?"Verifying":"Live";
}

function showProgress(row) {
  const cfg=row.starting?.settings;
  const matches=row.starting?.phase==="evaluation";
  const bar=el("phaseProgress");
  const count=n=>Number(n).toLocaleString("en");
  const time=s=>s?.replace("T"," ").slice(0,19)+" UTC";
  const last=row.checkpoint?.at;
  put("stamp","Recorded "+time(row.at)+(last?" · Checkpoint "+time(last):""));
  el("lastBatch").hidden=true;
  bar.hidden=true;
  const track=(done,total)=>{
    if(!total)return;
    bar.max=total;bar.value=done;bar.hidden=false;
  };
  if(!cfg){
    put("operation",row.run_id);
    put("phaseDetail",row.loading?.stage||"Local development check");
    return;
  }
  if(row.starting?.phase==="fit"){
    const steps=Math.max(row.checkpoint?.updates||0,row.resumed?.updates||0,row.update?.step||0);
    track(steps,cfg.updates);
    put("operation","Fixed batch · "+steps+" / "+cfg.updates+" updates");
    put("phaseDetail","Repeating the same "+cfg.batch+" positions to check learning. "+
      (row.verified?"Diagnostic complete. No matches scored.":"Separate from study self-play."));
    return;
  }
  if(matches){
    // A new comparison starts with zero complete games, before its first move or matches event.
    const panel=row.comparison;
    const fresh=event=>!panel||event?.sequence>panel.sequence;
    const sample=fresh(row.matches)?row.matches:null;
    const move=fresh(row.move)?row.move:null;
    const label=move?.mode==="direct"?"Direct":"Search";
    // Each event records the side that moved. Convert the initial player's move to the trained side.
    const trained=move?.role==="player"?move.turn:-move?.turn;
    const detail=move?.opponent==="start"
      ?label+" · trained "+(trained===1?"Black":"White")+" vs initial "+(trained===1?"White":"Black")
      :move?[label,move.checkpoint,"against "+move.opponent].join(" · "):"Preparing the player";
    const first=move?"First batch of matches · move "+move.ply:"Preparing matches";
    const completed=sample?.completed??0,total=sample?.scheduled??panel?.games;
    const progress=total?count(completed)+" / "+count(total)+" matches recorded":first;
    put("operation",panel?panel.name+" · "+progress:progress);
    put("phaseDetail",panel&&move?detail+" · move "+move.ply:detail);
    if(panel)track(completed,total);
    if(sample?.games){
      track(sample.completed,sample.scheduled);
      const points=sample.batch_points;
      put("lastBatch","Last batch only · "+sample.mode+" · "+sample.checkpoint+" vs "+sample.opponent+
          " · "+points+" / "+sample.games+" points ("+num(100*points/sample.games,1)+"%). A draw earns half a point.");
      el("lastBatch").hidden=false;
    }
    return;
  }
  // The checkpoint cursor advances at the end of each block, even if the last move is still visible.
  const block=Math.min(cfg.blocks,Math.max(1,row.checkpoint?.block||0,row.resumed?.block||0,
    row.move?.block||0,row.update?.block||0,(row.block?.block||0)+1));
  const updates=Math.max(row.checkpoint?.updates||0,row.resumed?.updates||0,row.update?.step||0);
  const variable=cfg.job?.output==="language";
  const target=!variable && cfg.volume && data.batch_size ? cfg.blocks*cfg.volume/data.batch_size : 0;
  put("operation","Block "+block+" / "+cfg.blocks+" · "+count(updates)+(target?" / "+count(target):"")+" updates");
  track(updates,target);
  const collected=row.collected?.block===block?row.collected.positions:0;
  const positions=variable?count(collected)+" positions from finished batches · minimum "+count(cfg.volume)+" per block":
    cfg.volume?count(collected)+" positions from finished batches · "+count(cfg.volume)+" selected per block":"Timing group";
  const active=row.move?.block===block?row.move.active:0;
  const step=row.update?.block===block || row.checkpoint?.phase==="learn";
  const doing=row.complete?"Updates complete":step?"Fitting policy and value":active===1?"1 game active":active?active+" games active":"Preparing games";
  const activity=localState==="Live"||row.complete?doing:"Last recorded stage · "+doing;
  const budget=row.progress;
  const processed=budget?.target_examples?" · "+count(budget.examples)+" / "+count(budget.target_examples)+" positions used":"";
  const pace=budget?.pace;
  const remaining=localState==="Live" && pace?" · About "+num(pace.remaining_seconds/3600)+
    " h of training left at the mean of "+pace.sample+" completed self-play "+(pace.sample===1?"block":"blocks")+
    ". Game lengths vary. Evaluation follows separately.":"";
  put("phaseDetail",activity+" · "+positions+" · "+cfg.job.search.toUpperCase()+" · "+cfg.trials+
    " simulations per move"+processed+remaining);
}

/* Use the batch that issued each request, even when original roots share one cached prompt. */
function streamAnswers(d){
  const q=d.reason_prompts,p=d.prediction,e=d.explaining;
  const panel=el("analysisStream"), select=el("analysisRow");
  panel.hidden=!q?.prompts?.length;
  if(panel.hidden)return;
  // A new leaf can enter while unrelated responses keep growing. Display one matched event.
  const done=p?.sequence>Math.max(q.sequence,e?.sequence||0) && !!p.reasons;
  const result=done?p:e?.sequence>q.sequence?e:null;
  const prompts=result?.prompts||q.prompts;
  if(select.options.length!==prompts.length){
    const old=Math.max(0,select.selectedIndex);
    select.replaceChildren(...prompts.map((_,i)=>new Option((i+1)+" / "+prompts.length,i)));
    select.selectedIndex=old<prompts.length?old:0;
  }
  const show=()=>{
    const i=select.selectedIndex;
    const words=el("analysisWords");
    const followEnd=words.scrollHeight-words.scrollTop-words.clientHeight<30;
    const status=done?"Prediction complete":result?"Latest text during search":"Awaiting the first tokens";
    put("analysisStatus",status+" · "+(result?.tokens?.[i]?.length||0).toLocaleString("en")+" tokens received");
    put("analysisPrompt",prompts[i]);
    words.textContent=result?.reasons?.[i]??"Waiting for Qwen…";
    if(followEnd)words.scrollTop=words.scrollHeight;
  };
  select.onchange=show;
  show();
}

/* Never request live.json on the public web. The terminal and archived log keep the complete event stream. */
async function poll(){
  try{
    const reply=await fetch("live.json",{cache:"no-store",signal:AbortSignal.timeout(10000)});
    if(!reply.ok)throw Error();
    const next=await reply.json();
    if(!next.run_id){put("stream","Waiting for local training");return;}
    const previous=localState;
    localState=workerState(next);
    put("stream","Local · "+localState);
    const changed=previous!==localState;
    if(next.at===lastStamp&&!changed)return;
    if(!live){
      el("run").add(new Option("Local monitor","live"),0);el("run").value="live";
      following=true;pause();
    }
    live=next;lastStamp=live.at;
    el("telemetry").hidden=false;
    // A public snapshot can refer to an older run. The local view has a fresher journal.
    el("observation").hidden=true;
    showProgress(live);
    streamAnswers(live);
    const u=live.resources || {}, readings=el("machine");
    readings.replaceChildren();
    const stats=[["Elapsed",num(u.elapsed_s/60,1)+" min"],["GPU power",num(u.gpu_w,1)+" W"],
      ["Top agreement",live.update?num(100*live.update.top1,1)+"%":null],
      ["GPU",num(u.gpu_percent,0)+"%"],["VRAM",num(u.vram_mib/1024,2)+" GiB"],
      ["System CPU",num(u.cpu_percent,1)+"%"],["System RAM",num(u.ram_gib,1)+" GiB"],
      ["GPU energy",num(u.gpu_wh,2)+" Wh"],["GPU cost",u.gpu_energy_cost!=null?num(u.gpu_energy_cost,3)+" "+u.currency:"No tariff"],
      ["Log disk free",num(u.logs_free_gib,1)+" GiB"],["Data disk free",num(u.data_free_gib,1)+" GiB"]];
    if(live.starting?.phase==="evaluation")stats.splice(2,1);
    for(const [k,v] of stats){
      const item=make("div");item.append(make("small",k),make("strong",v??"—"));readings.append(item);
    }
    put("events",JSON.stringify({run:live.run_id,at:live.at,loading:live.loading,error:live.error,
      prompts:live.reason_prompts,inProgress:live.explaining,prediction:live.prediction,
      training:live.train_batch,recent:live.events},null,2));
    if(changed||live.move?.at!==lastMoveTime){render(); lastMoveTime=live.move?.at;}
    plot();
  }catch{
    put("stream","Local stream unavailable");
    localState="Offline";
    if(live)render();
  }finally{
    // Serial requests prevent a delayed answer from replacing a newer board.
    // https://developer.mozilla.org/en-US/docs/Web/API/Window/setInterval#ensure_that_execution_duration_is_shorter_than_interval_frequency
    setTimeout(poll,2300);
  }
}
fetch("data/study.json",{cache:"no-cache"}).then(response=>{
  if(!response.ok)throw Error("Evidence unavailable");
  return response.json();
}).then(value=>{
  data=value;populate();
  if(privateView)poll();
}).catch(()=>{
  el("error").hidden=false;put("error","Could not load the study records. Reload the page or open the linked research paper.");
});
