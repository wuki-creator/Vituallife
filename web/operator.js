"use strict";
// Per-mille integer arithmetic. All intermediate products are below 2^53.
const PulseOperator = (() => {
  const q=x=>Math.max(0,Math.min(1000,Math.round(1000*x)));
  const mix=(w,f,s)=>Math.floor((w*f+(1000-w)*s)/1000);
  function response(u,e,w,f,s){
    return Math.min(1000,Math.floor(u*(700+Math.floor(450*e/1000))*(500+mix(w,f,s))/1000000));
  }
  const deform=(u,d,a)=>u===0?d:Math.floor(((4000-u)*d+u*a)/4000);
  const axes=d=>[1+d/1600,1-d/4200];
  class Bank {
    constructor(){this.history=Array(8).fill(0);}
    push(input){
      const u=q(input);
      this.history.unshift(u);this.history.pop();
      const fast=Math.floor((2*u+this.history[1]+this.history[2])/4);
      const slow=Math.floor(this.history.reduce((x,y)=>x+y,0)/8);
      return {u,fast,slow};
    }
    clear(){this.history.fill(0);}
  }
  return {q,mix,response,deform,axes,Bank};
})();
