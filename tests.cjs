"use strict";
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
process.chdir(__dirname);
for(const f of ['rhythm','operator','simulation'])vm.runInThisContext(fs.readFileSync('web/'+f+'.js','utf8'));
const {Simulation,DT}=LifeSimulation;
const op=PulseOperator;
for(const u of [0,1,50,300,999,1000]) for(const x of [0,1,17,511,999,1000]){
  assert.equal(op.mix(u,x,x),x);
  for(const f of [0,1,999,1000])for(const e of [0,350,500,999,1000]){
    const a=op.response(u,e,x,f,1000-f);
    const d=op.deform(u,x,a);
    assert(Number.isInteger(d)&&Number.isInteger(a)&&0<=a&&a<=1000&&0<=d&&d<=1000);
    if(!u){assert.equal(d,x);assert.equal(a,0);}
  }
}
let r=new TissueRhythm(DT),s=new Simulation(41386,r);
const snap=()=>JSON.stringify([s.cells.map(({activity,...cell})=>cell),s.field,s.activeTime,s.births,s.deaths]);
function freeze(n){
  const a=snap(),rand=s.random;
  s.random=()=>{throw Error('silent draw')};
  for(let i=0;i<n;i++){
    s.step();assert.equal(s.meanSpeed,0);assert(s.cells.every(c=>c.activity===0));
  }
  assert.equal(snap(),a);
  s.random=rand;
}
r.source.enabled=false;freeze(60);
s.reset();r.source.amplitude=0;freeze(80);
s.reset();for(let i=0;i<51;i++)s.step();
assert(s.cells.some(c=>c.strain>0));
assert.equal(r.observer.period,20);r.source.omitNext(51);
while(s.tick<59)s.step();freeze(22);
assert(r.observer.lastMiss.expected>0);assert.equal(r.observer.lastMiss.response,0);
for(let j=0;j<9;j++)s.step();assert(s.meanSpeed>0);
r.source.enabled=false;s.silence();assert(s.cells.every(c=>c.activity===0));freeze(120);
const blind=new Simulation(41386,new TissueRhythm(DT));
blind.rhythm.observer.observe=()=>0;s.reset();
for(let i=0;i<120;i++){s.step();blind.step();}
assert.deepEqual(s.cells,blind.cells);
console.log("PASS 720 integer cases, freeze, zero amplitude, observer isolation, omission, mid-peak stop.");
