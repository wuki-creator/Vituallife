"use strict";
// Offline controls. No changes to the live model or the dashboard controls.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
process.chdir(__dirname+'/..');
for(const f of ['rhythm','operator','simulation'])vm.runInThisContext(fs.readFileSync('web/'+f+'.js','utf8'));
const {Simulation,DT}=LifeSimulation;
const grid=Array.from({length:20},(_,i)=>i+1);
function gauss(d,s){return Math.abs(d)<=4*s?Math.exp(-.5*(d/s)**2):0;}
const asym=grid.map(i=>.72*gauss(i-8,1)+.32*gauss(i-14,2));
const arms=[['Forward',0,asym],['Reverse',0,[...asym].reverse()]];
for(let w of [.05,.075,.1,.125,.15,.175,.2])arms.push(['FixedPeak',w,grid.map(i=>.419*gauss(i-10,20*w))]);
arms.push(['Default',.1,grid.map(i=>.9*gauss(i-10,2))]);
fs.mkdirSync('extensions/results',{recursive:true});
fs.mkdirSync('cache',{recursive:true});
const out=fs.openSync('extensions/results/controls.csv','w');
fs.writeSync(out,'arm,width,seed,tick,u,activity,aspect,area,speed,alive\n');
const tracks=fs.openSync('cache/v3traces.csv','w');
fs.writeSync(tracks,'seed,cell,'+Array.from({length:120},(_,i)=>'t'+(i+1)).join(',')+'\n');
for(let seed=41386;seed<=41393;seed++){
  for(const [arm,w,pulse] of arms){
    const r=new TissueRhythm(DT),s=new Simulation(seed,r);
    if(arm!=='Default')r.source.value=t=>pulse[(t-1)%20];
    const rows=[],ids=new Map(s.cells.map(c=>[c.id,[]]));
    for(let t=1;t<=(arm==='Default'?120:240);t++){
      s.step();const h=s.history.at(-1);
      assert.equal(s.bands.u,PulseOperator.q(pulse[(t-1)%20]));
      if(arm==='Default')for(const c of s.cells){
        if(c.age===0)ids.delete(c.id);
        if(ids.has(c.id))ids.get(c.id).push(c.activity);
      }
      if(!s.bands.u)assert(h.activity===0&&h.speed===0);
      if(arm==='Default'||t>140)rows.push([arm,w,seed,t,s.bands.u/1000,h.activity,h.aspect,h.areaRatio,h.speed,h.alive].join(','));
    }
    if(arm==='Default')for(const c of s.cells){
      if(ids.has(c.id)){
        assert.equal(ids.get(c.id).length,120);
        fs.writeSync(tracks,[seed,c.id,...ids.get(c.id)].join(',')+'\n');
      }
    }
    fs.writeSync(out,rows.join('\n')+'\n');
  }
  console.log(seed);
}
fs.closeSync(out);fs.closeSync(tracks);
