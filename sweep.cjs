"use strict";
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
process.chdir(__dirname);
for(const f of ['rhythm','operator','simulation'])vm.runInThisContext(fs.readFileSync('web/'+f+'.js','utf8'));
const {Simulation,DT}=LifeSimulation;
const N=240,arms=[];
const g=new TissueRhythm(DT).source;
const G=Array.from({length:20},(_,i)=>g.value(i+1));
const sum=a=>a.reduce((s,x)=>s+x,0);
const dose=sum(G);
// Preserve the original default cohort. No fitting to reference traces.
const base={Gaussian:G,Off:G.map(()=>0),Constant:G.map(()=>dose/20),
  Cosine:G.map((_,i)=>dose*(1-Math.cos(2*Math.PI*(i+1)/20))/20),
  Square:G.map((_,i)=>Math.abs(i+1-10)<=2?dose/5:0),Permuted:G.map((_,i)=>G[(7*(i+1)+9)%20])};
for(const [arm,values] of Object.entries(base))arms.push({arm,values,period:20,width:0});
for (const period of [16,20,24]){
  for(const width of [.05,.075,.1,.125,.15,.175,.20]){
    const sigma=period*width;
    const r=Array.from({length:period},(_,i)=>{
      const d=i+1-period/2;
      return Math.abs(d)>4*sigma?0:Math.exp(-0.5*(d/sigma)**2);
    });
    const values=r.map(v=>v*.105*period/sum(r));
    assert(Math.max(...values)<=1);
    arms.push({arm:'Sweep',values,period,width});
  }
}
fs.mkdirSync('results',{recursive:true});
const dest=fs.openSync('results/dynamics.csv','w');
fs.writeSync(dest,'arm,seed,period,width,tick,input,u,activity,aspect,area,speed,dispersion,alive,births,deaths\n');
for(let seed=41386;seed<41402;seed++){
 const content=[];
 for(const {arm,values,period,width} of arms){
   if(arm==='Sweep'&&seed>=41394)continue;
   const r=new TissueRhythm(DT),s=new Simulation(seed,r);
   if(arm!=='Gaussian') r.source.value=k=>values[(k-1)%period];
   for(let t=1;t<=(arm==='Sweep'?N:120);t++){
     s.step();
     const a=s.history.at(-1);
     assert.equal(a.alive,s.initialCount+s.births-s.deaths);
     assert(a.activity>=0&&a.activity<=1&&Number.isFinite(a.aspect));
     if(!s.bands.u)assert.equal(a.speed+a.activity,0);
     content.push([arm,seed,period,width,t,a.input,s.bands.u/1000,a.activity,a.aspect,a.areaRatio,a.speed,a.dispersion,a.alive,s.births,s.deaths].join(','));
   }
 }
 fs.writeSync(dest,content.join('\n')+'\n');console.log(seed);
}
fs.closeSync(dest);
