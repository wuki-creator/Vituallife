"use strict";
// A separate, offline benchmark. The browser exposes only the Gaussian generator.
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
process.chdir(__dirname);
for (const file of ["rhythm", "simulation"]) vm.runInThisContext(fs.readFileSync('model/'+file+'.js','utf8'));
const {DT,Simulation} = LifeSimulation;
const n = 120, seeds = Array.from({length:16},(_,i)=>41386+i);
const bell = new TissueRhythm(DT).source;
const g = Array.from({length:n},(_,i)=>bell.value(i+1));
const sum = arr=>arr.reduce((a,b)=>a+b,0);
const area = sum(g)/6;
const target = g.map((_,i)=>0.5-0.5*Math.cos(2*Math.PI*(i+1)/20));
const inputs = {
  Off:g.map(()=>0), Constant:g.map(()=>area/20), Square:g.map((v,i)=>Math.abs((i+1)%20-10)<=2?area/5:0),
  Cosine:target.map(v=>v*area/10),
  Permuted:g.map((_,i)=>g[(7*(i+1)+9)%20]), Gaussian:g
};
// A fixed time permutation preserves every amplitude within each cycle; no retuning.
for (const [name,a] of Object.entries(inputs)) {
  assert(Math.max(...a)<=1 && Math.min(...a)>=0);
  if(name!=='Off') assert(Math.abs(sum(a)-sum(g))<1e-10);
}
fs.mkdirSync('results',{recursive:true});
const fp=fs.openSync('results/steps.csv','w');
fs.writeSync(fp,'arm,seed,tick,input,activity,energy,dispersion,speed,alive,births,deaths,risk\n');
const tp=fs.openSync('results/tracks.bin','w');
const idx=['arm,seed,offset,tracks,ticks,ids'];
let offset=0;
for (const seed of seeds) {
  for (const [arm,values] of Object.entries(inputs)) {
    const r=new TissueRhythm(DT),s=new Simulation(seed,r);
    if(arm==='Off') r.source.enabled=false;
    else if(arm!=='Gaussian') r.source.value=t=>values[t-1];
    const rows=new Map(s.cells.map(c=>[c.id,new Float32Array(n)]));
    for (let t=0;t<n;t++) {
      const initial=s.cells.length;
      s.step();
      const a=s.history.at(-1);
      assert.equal(a.input,values[t]);
      assert.equal(a.alive,s.initialCount+s.births-s.deaths);
      assert(Number.isFinite(a.energy) && Number.isFinite(a.speed));
      if(!a.input) assert.equal(a.activity+a.speed,0);
      for(const c of s.cells){
        if(c.age===0) rows.delete(c.id);
        if(rows.has(c.id)) rows.get(c.id)[t]=c.activity;
      }
      fs.writeSync(fp,[arm,seed,t+1,a.input,a.activity,a.energy,a.dispersion,a.speed,a.alive,s.births,s.deaths,initial].join(',')+'\n');
    }
    const ids=s.cells.map(c=>c.id).filter(id=>rows.has(id));
    assert(ids.length>1);
    idx.push([arm,seed,offset,ids.length,n,ids.join('|')].join(','));
    for(const id of ids) fs.writeSync(tp,Buffer.from(rows.get(id).buffer));
    offset+=n*ids.length;
  }
  console.log('Completed seed',seed);
}
fs.closeSync(fp);fs.closeSync(tp);
fs.writeFileSync('results/track_index.csv',idx.join('\n')+'\n');
