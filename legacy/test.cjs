'use strict';
const fs = require("node:fs"),vm = require("node:vm"),assert = require("node:assert/strict");
process.chdir(__dirname);
for(const f of ['rhythm','simulation']) vm.runInThisContext(fs.readFileSync('model/'+f+'.js','utf8'));
const {Simulation,DT}=LifeSimulation;
const snap=s=>JSON.stringify([s.cells.map(({activity,...rest})=>rest),Array.from(s.field),s.births,s.deaths,s.nextId,s.activeTime]);
function frozen(s,n) {
  const before=snap(s),rng=s.random;
  s.random=()=>{throw new Error("random draw without input")};
  for(let i=0;i<n;i++) {
    s.step();
    assert(!s.cells.some(c=>c.activity!==0));
    assert.equal(s.history.at(-1).speed,0);
    assert.equal(s.history.at(-1).activity,0);
    assert.equal(s.history.at(-1).input,0);
  }
  assert.equal(snap(s),before);
  s.random=rng;
}
const r=new TissueRhythm(DT),s=new Simulation(41386,r);
frozen(new Simulation(),40);
r.source.enabled=false;
frozen(s,100);
s.reset();
r.source.amplitude=0;
frozen(s,100);
s.reset();
for(let i=0;i<50;i++)s.step();
assert(s.meanSpeed>0 && s.cells.every(c=>c.activity>0));
r.source.enabled=false;s.silence();
assert.equal(s.history.at(-1).activity,0);
assert.equal(s.meanSpeed,0);
assert(s.cells.every(c=>c.activity===0));
frozen(s,80);
r.source.enabled=true;r.source.restart(s.tick);
for(let i=0;i<10;i++)s.step();
assert(s.meanSpeed>0);
s.reset();
for(let i=0;i<51;i++)s.step();
assert.equal(r.observer.period,20);
r.source.omitNext(51);
assert.equal(r.source.skip,70);
while(s.tick<59)s.step();
frozen(s,22);
assert(r.observer.lastMiss.expected>0);
assert.equal(r.observer.lastMiss.response,0);
console.log('Miss at tick 70: expected',r.observer.lastMiss.expected,'actual',r.observer.lastMiss.response);
s.step();assert(s.meanSpeed>0);
const normal=new Simulation(41386,new TissueRhythm(DT));
const blind=new Simulation(41386,new TissueRhythm(DT));
blind.rhythm.observer.observe=()=>0;
for(let i=0;i<120;i++){normal.step();blind.step();}
assert.equal(snap(normal),snap(blind));
assert.deepEqual(normal.cells,blind.cells);
console.log('PASS: detached, disabled, zero amplitude, mid-pulse silence, resume, skipped beat, observer isolation.');
