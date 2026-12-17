"use strict";
(() => {
  const byId = id => document.getElementById(id);
  const data = JSON.parse(byId("run").textContent);
  const put = (id, value) => { byId(id).textContent = value; };
  const money = n => n.toLocaleString("en-US", {style:"currency", currency:"USD"});
  const percent = n => (100*n).toFixed(1) + "%";
  const bps = n => (n*10000).toFixed(2);
  const date = ms => new Date(ms).toISOString().slice(0,16).replace("T"," ") + " UTC";
  const display = new Map(Object.entries({
    price:"Prices", nav:"Prices + NAV", events:"Prices + events", all:"All features",
    no_geo:"Excluding geopolitics", rolling:"Rolling", lightgbm:"LightGBM",
    joint:"Joint forest", separate:"Separate forests", arima:"AutoARIMA", unchanged:"Unchanged"
  }));
  const name = s => display.get(s) || s;
  function node(tag, text) {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    return el;
  }
  function table(id, headers, rows, empty) {
    const container = byId(id);
    container.replaceChildren();
    if (!rows.length) {
      container.append(node("p",empty));
      return;
    }
    const scroll=node("div"), grid=node("table"), top=grid.createTHead().insertRow();
    scroll.className="scroll";
    scroll.tabIndex=0;
    for (const h of headers) top.append(node("th",h));
    const body=grid.createTBody();
    for (const cells of rows) {
      const tr=body.insertRow();
      if (cells[0] instanceof Element && cells[0].ariaPressed==="true") tr.className="selected";
      for (const value of cells) tr.insertCell().append(value);
    }
    scroll.append(grid);
    container.append(scroll);
  }

  // Draw in CSS pixels so labels stay the same size on a phone.
  function plot(id, dates, lines, band, index) {
    const host=byId(id);
    host.replaceChildren();
    if (!dates.length) return;
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.setAttribute("aria-hidden","true");
    host.append(svg);
    const w=svg.clientWidth, h=svg.clientHeight, l=64, r=w-14, b=h-29;
    function draw(tag,attrs,text) {
      const el=document.createElementNS(svg.namespaceURI,tag);
      for (const [attr,value] of Object.entries(attrs)) el.setAttribute(attr,value);
      if (text !== undefined) el.textContent=text;
      svg.append(el);
    }
    const values=[...lines,...band].flat();
    const low=Math.min(...values), high=Math.max(...values);
    const pad=Math.max((high-low)*0.07,0.01);
    const x=i=>dates.length===1 ? (l+r)/2 : l+i*(r-l)/(dates.length-1);
    const y=v=>12+(b-12)*(high+pad-v)/(high-low+2*pad);
    const coords=series=>series.map((v,i)=>x(i)+","+y(v));
    for (let i=0;i<=4;i++) {
      const value=low-pad+(high-low+2*pad)*i/4;
      const label=value.toLocaleString("en-US",{maximumFractionDigits:2,notation:"compact"});
      draw("line",{x1:l,y1:y(value),x2:r,y2:y(value),stroke:"#dfe7ed"});
      draw("text",{x:l-8,y:y(value)+4,fill:"#50647b","font-size":11,"text-anchor":"end"},"$"+label);
    }
    const ticks=Math.min(dates.length,Math.max(2,Math.floor((r-l)/95)));
    for (let i=0;i<ticks;i++) {
      const j=Math.round(i*(dates.length-1)/Math.max(1,ticks-1));
      draw("text",{x:x(j),y:h-6,fill:"#50647b","font-size":11,
        "text-anchor":j===0?"start":j===dates.length-1?"end":"middle"}, dates[j]);
    }
    if (band.length) draw("polygon",{points:[...coords(band[0]),...coords(band[1]).reverse()].join(" "),fill:"#cdeee5"});
    if (index!==undefined) draw("line",{x1:x(index),x2:x(index),y1:8,y2:b,stroke:"#8999ac","stroke-dasharray":"3 3"});
    lines.forEach((series,i)=>{
      const color=i?"#007567":"#162a47";
      draw("polyline",{points:coords(series).join(" "),fill:"none",stroke:color,"stroke-width":2,
        "stroke-dasharray":i?"6 4":"none","stroke-linejoin":"round"});
      const j=index ?? series.length-1;
      draw("circle",{cx:x(j),cy:y(series[j]),r:4.4,fill:color,stroke:"white","stroke-width":1.5});
    });
    if (index!==undefined) svg.onclick=e=>{
      const t=(e.clientX-svg.getBoundingClientRect().left-l)/(r-l);
      inspect(Math.max(0,Math.min(dates.length-1,Math.round(t*(dates.length-1)))));
    };
  }

  let series, rows, visible;
  function inspect(index) {
    const kind=byId("window").value;
    const p=visible[index];
    byId("day").selectedIndex=index;
    byId("prev").disabled=index===0;
    byId("next").disabled=index===visible.length-1;
    const [lo,mid,hi,actual]=p[kind];
    const hit=actual>=lo && actual<=hi;
    const panel=byId("point");
    panel.replaceChildren();
    for (const [label,value] of [
      ["Observed "+kind,money(actual)],["Median",money(mid)],["80% range",money(lo)+" – "+money(hi)],
      ["Observation",hit?"Inside":"Outside"],["Profit probability",percent(p.prob)]
    ]) {
      const line=node("div"), v=node("strong",value);
      if (label==="Observation") v.className=hit?"hit":"miss";
      line.append(node("span",label),v);
      panel.append(line);
    }
    panel.append(node("p","Intraday profit after "+p.cost+" bp costs"),node("p","Cutoff "+date(p.at)));
    if (!p.calibrated) panel.append(node("p","Limited calibration history"));
    const val=j=>visible.map(e=>e[kind][j]);
    plot("price",visible.map(e=>e.day),[val(3),val(1)],[val(0),val(2)],index);
    const evidence=data.events.filter(e=>e.assets.includes(series.ticker) && e.at<=p.at).slice(0,10);
    put("count","· "+evidence.length+" latest");
    table("events",["Event","Category","Region","Occurred","Available","Source"],
      evidence.map(e=>[e.id,e.type,e.region,date(e.occurred),date(e.at),e.source]),
      "No event evidence supplied before this cutoff. Coverage is unknown.");
  }
  function showDates() {
    visible=series.points.slice(-Number(byId("period").value));
    byId("day").replaceChildren(...visible.map(p=>new Option(p.day,p.day)));
    inspect(visible.length-1);
  }
  function render() {
    let candidates=data.variants;
    for (const key of ["ticker","horizon","model","group"]) {
      if (key==="model") rows=candidates;
      const select=byId(key), old=select.value;
      const values=[...new Set(candidates.map(v=>String(v[key])))];
      if (key==="horizon") values.sort((a,b)=>a-b);
      const label=v=>key==="horizon"?v+" session"+(v==="1"?"":"s"):name(v);
      select.replaceChildren(...values.map(v=>new Option(label(v),v)));
      if (values.includes(old)) select.value=old;
      candidates=candidates.filter(v=>String(v[key])===select.value);
    }
    series=candidates[0];
    const s=series, points=s.points;
    put("range",(data.asOf?"As of "+data.asOf+"  ·  ":"")+points[0].day+" – "+points.at(-1).day+"  ·  "+s.n+" targets");
    put("scope",s.ticker+"  /  "+byId("horizon").selectedOptions[0].text);
    put("price-heading",s.ticker+" price history");
    byId("summary").replaceChildren();
    for (const [label,value,hint] of [
      ["Pinball loss",bps(s.pinball)+" bp","Mean across return quantiles"],
      ["Open error",money(s.open_mae),"Mean absolute median error"],
      ["Close error",money(s.close_mae),"Mean absolute median error"],
      ["Close coverage",percent(s.close_coverage),"Target 80%"]
    ]) {
      const card=node("div");
      card.className="metric";
      card.append(node("small",label),node("strong",value),node("p",hint));
      byId("summary").append(card);
    }
    showDates();
    table("scores",["Model","Features","Loss (bp)","Open MAE","Close MAE","Open coverage","Close coverage","Missing inputs"],
      [...rows].sort((a,b)=>a.pinball-b.pinball).map(v=>{
        const btn=node("button",name(v.model));
        btn.setAttribute("aria-pressed",String(v===s));
        btn.setAttribute("aria-label","Inspect "+name(v.model)+" with "+name(v.group));
        btn.onclick=()=>{
          byId("model").value=v.model;
          byId("group").replaceChildren(new Option(v.group,v.group));
          render();
          byId("model").focus();
        };
        return [btn,name(v.group),bps(v.pinball),money(v.open_mae),money(v.close_mae),
          percent(v.open_coverage),percent(v.close_coverage),percent(v.feature_missing)];
      }));
    table("comparisons",["Reference","Features","Block","Dates","Δ loss (bp)","95% interval (bp)"],
      data.comparisons.filter(c=>c.model===s.model && c.group===s.group && c.horizon===s.horizon)
        .map(c=>[name(c.reference_model),name(c.reference_group),c.block,c.dates,bps(c.delta),
          c.low===null||c.high===null?"Insufficient dates":bps(c.low)+" to "+bps(c.high)]),
      "No paired comparisons reported for this selection.");
  }
  function portfolio() {
    const rule=byId("rule");
    for (const option of rule.options) option.disabled=!data.ledger.some(e=>e.rule===option.value);
    rule.disabled=!data.ledger.length;
    if (rule.selectedOptions[0].disabled && data.ledger.length) rule.value=data.ledger[0].rule;
    const rows=data.ledger.filter(e=>e.rule===rule.value);
    const [base,stress]=[1,2].map(i=>rows.filter(e=>e.stress===i));
    byId("costs").replaceChildren();
    if (!base.length || base.length!==stress.length || base.some((e,i)=>e.day!==stress[i].day)) {
      put("equity","No matched normal and doubled cost ledger available.");
      return;
    }
    byId("costs").append(node("span","Normal costs · "+money(base.at(-1).equity)),
                         node("span","Double costs · "+money(stress.at(-1).equity)));
    plot("equity",base.map(e=>e.day),[base,stress].map(curve=>curve.map(e=>e.equity)),[]);
  }
  function journal() {
    const n=data.journal.filter(e=>e.status==="pending").length;
    put("locked",data.journal.length+" locked · "+n+" pending · "+data.gaps.length+" gaps");
    const format=(v,fn=money)=>v===""||!Number.isFinite(Number(v))?"—":fn(Number(v));
    const covered=v=>["true","1","1.0"].includes(v.toLowerCase())?"Inside":"Outside";
    const journalRows=data.journal.sort((a,b)=>b.target_session.localeCompare(a.target_session));
    table("future",["Target","Origin","Fund","Model","Status","Open p50","Observed","Error","80% band","Close p50","Observed","Error","80% band","Locked"],
      journalRows.map(e=>{
        const outcome=key=>e.status==="settled" ?
          [format(e["actual_"+key]),format(e[key+"_error"]),covered(e[key+"_covered"])] : ["—","—","—"];
        return [e.target_session,e.session,e.ticker,name(e.model),e.status,format(e.open_p50),
          ...outcome("open"),format(e.close_p50),...outcome("close"),e.locked_at];
      }),"No saved forecasts supplied. Add a forward journal and regenerate this page.");
    byId("monthly").hidden=!(data.summary.length||data.gaps.length);
    table("monthlyScores",["Fund","Model","Start","End","Paired","Missed","Missing outcomes","Open MAE","Close MAE","Open coverage","Close coverage","Δ open MAE","Δ close MAE"],
      data.summary.map(e=>[e.ticker,name(e.model),e.start,e.end,e.paired,e.missed,e.missing_actual,
        format(e.open_mae),format(e.close_mae),format(e.open_coverage,percent),format(e.close_coverage,percent),
        format(e.open_mae_delta),format(e.close_mae_delta)]),"No summary supplied.");
    table("gaps",["Target","Fund","Model","Status"],
      data.gaps.map(e=>[e.target_session,e.ticker,name(e.model),e.status]),"No gaps reported.");
  }
  journal();
  put("version","RUN / "+data.version.slice(0,12));
  for (const key of ["ticker","horizon","model","group"]) byId(key).onchange=render;
  byId("worst").onclick=()=>{
    byId("period").value="0";
    showDates();
    const key=byId("window").value;
    const errors=visible.map(e=>Math.abs(e[key][3]-e[key][1]));
    inspect(errors.indexOf(Math.max(...errors)));
    byId("events").closest("details").open=true;
  };
  byId("period").onchange=showDates;
  byId("prev").onclick=()=>inspect(byId("day").selectedIndex-1);
  byId("next").onclick=()=>inspect(byId("day").selectedIndex+1);
  byId("window").onchange=byId("day").onchange=()=>inspect(byId("day").selectedIndex);
  byId("rule").onchange=portfolio;
  window.addEventListener("resize",()=>{inspect(byId("day").selectedIndex); portfolio();});
  render();
  portfolio();
})();
