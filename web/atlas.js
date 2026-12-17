"use strict";
(()=>{
  const $=id=>document.getElementById(id), percent=v=>(100*v).toFixed(1)+'%';
  const titles={Area:"面积",Eccentricity:"离心率",Calcium:"钙信号"};
  const labels={"PhC-C2DH-U373":"U373 细胞","Fluo-C2DL-MSC":"MSC 细胞","Fluo-N2DH-GOWT1":"GOWT1 细胞核","Islet A":"胰岛 A","Islet B":"胰岛 B"};
  function plot(data,color,bar,base,top){
    const x=i=>35+i*223/(data.length-1),y=v=>89-(v-base)*75/(top-base);
    const ticks=[base,(base+top)/2,top].map(v=>'<path stroke="#dbe6e8" d="M32 '+y(v)+'h233"/><text x="26" y="'+(y(v)+3)+'" text-anchor="end">'+v.toFixed(2)+'</text>').join('');
    const path=bar ? data.map((v,i)=>'<rect x="'+(x(i)-5)+'" y="'+y(v)+'" width="10" height="'+(89-y(v))+'" rx="1.5" fill="'+color+'"/>').join('') :
      '<polyline fill="none" stroke="'+color+'" stroke-width="2.4" stroke-linejoin="round" points="'+data.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>';
    return '<svg viewBox="0 0 274 112" aria-hidden="true">'+ticks+path+'<text x="35" y="105">1</text><text x="146" text-anchor="middle" y="105">'+(bar?'谐波序号':'周期内步数')+'</text><text x="259" y="105" text-anchor="end">'+data.length+'</text></svg>';
  }
  function draw(){
    const a=VLifeData.grid.filter(r=>r.T===Number($("s-period").value))[Number($("s-width").value)];
    $("s-ratio").value=percent(a.w);
    $("atlas-charts").innerHTML=[["输入波形","峰值 "+Math.max(...a.u).toFixed(3),plot(a.u,'#ad540e',false,0,1)],
      ["傅里叶功率","高次谐波 "+percent(a.H),plot(a.power,'#4c63af',true,0,1)],
      ["平均长宽比","峰谷差 "+a.R.toFixed(4),plot(a.aspect,'#007969',false,1,Math.max(1.2,Math.ceil(Math.max(...a.aspect)*10)/10))]
    ].map(([name,value,svg])=>'<div><div class="chart-key">'+name+'<b>'+value+'</b></div>'+svg+'</div>').join('');
  }
  for (const k of ["s-period","s-width"]) $(k).addEventListener("input",draw);
  const td=([gain,n])=>'<td class="'+(gain>0?'gain':'loss')+'">'+(gain>0?'+':'')+gain.toFixed(2)+'% <small>n='+n+'</small></td>';
  $("fold-table").innerHTML='<table><thead><tr><th>数据与指标</th><th>视频 1 或后半段</th><th>视频 2</th></tr></thead><tbody>'+
    VLifeData.folds.map(([ds,e,values])=>'<tr><th>'+labels[ds]+' · '+titles[e]+'</th>'+values.map(td).join('')+(values.length===1?'<td>—</td>':'')+'</tr>').join('')+'</tbody></table>';
  draw();
})();
