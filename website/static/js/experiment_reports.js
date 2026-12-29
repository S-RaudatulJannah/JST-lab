(() => {
  "use strict";
  const BASE = "/api/experiment-reports";
  const ARCH = {mlp:"MLP", mobilenetv2:"MobileNetV2", vgg16:"VGG16", cnn:"CNN"};
  const DATA = {flora:"Flora Vokal", cats_dogs:"Cats and Dogs", down_syndrome:"Down Syndrome", batik:"Motif Batik"};
  const METRIC = {accuracy:"Accuracy", precision_macro:"Macro precision", recall_macro:"Macro recall", f1_macro:"Macro F1"};
  const make = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  };
  const fileUrl = (path, download=false) => BASE + "/file/" +
    path.split("/").map(encodeURIComponent).join("/") + (download ? "?download=true" : "");
  const pct = v => Number.isFinite(v) ? (v*100).toFixed(2)+"%" : "—";
  const displayPct = (m, k) => k!=="accuracy" && m.metrics.metric_precision?.includes("2 desimal") && Number.isFinite(m.metrics[k]) ? "≈"+Math.round(m.metrics[k]*100)+"%" : pct(m.metrics[k]);
  const num = v => Number.isFinite(v) ? String(v) : "—";
  const fileExt = f => f.path.split(".").pop().toLowerCase();
  const fileName = f => f.path.split("/").pop();
  const key = m => m.architecture+"/"+m.dataset;
  async function get(url, type="json") {
    const r = await fetch(url, {cache:"no-cache"});
    if (!r.ok) throw new Error("HTTP "+r.status);
    return type==="json" ? r.json() : r.text();
  }
  function link(label, href, newTab=false) {
    const a=make("a","jr-button",label); a.href=href;
    if(newTab) { a.target="_blank"; a.rel="noopener"; }
    return a;
  }
  function select(label, options, initial) {
    const wrapper=make("label","jr-control",label), el=make("select");
    for(const [value,name] of Object.entries(options)) {
      const opt=make("option",null,name); opt.value=value; el.append(opt);
    }
    el.value=initial; wrapper.append(el); return {wrapper,el};
  }
  function panel(title, subtitle) {
    const box=make("div","jr-panel");
    if(title) box.append(make("h3",null,title));
    if(subtitle) box.append(make("p","jr-muted",subtitle));
    return box;
  }
  function parseCSV(text) {
    const rows=[]; let row=[], field="", quoted=false;
    text=text.replace(/^\uFEFF/,"");
    for(let i=0;i<text.length;i++) {
      const c=text[i];
      if(c==='"') {
        if(quoted && text[i+1]==='"') { field+='"'; i++; }
        else quoted=!quoted;
      } else if(c===","&&!quoted) { row.push(field); field=""; }
      else if((c==="\n"||c==="\r")&&!quoted) {
        if(c==="\r"&&text[i+1]==="\n") i++;
        row.push(field); rows.push(row); row=[]; field="";
      } else field+=c;
    }
    if(field.length||row.length) {row.push(field);rows.push(row);}
    return rows;
  }
  function table(headers, rows, numeric=[]) {
    const wrap=make("div","jr-tablewrap"), t=make("table"), thead=make("thead"), tbody=make("tbody");
    const top=make("tr");
    headers.forEach((h,i)=>top.append(make("th",numeric.includes(i)?"jr-num":null,h)));
    thead.append(top);
    for(const row of rows) {
      const tr=make("tr");
      row.forEach((val,i)=>{
        const td=make("td",numeric.includes(i)?"jr-num":null);
        if(val instanceof Node) td.append(val); else td.textContent=String(val??"");
        tr.append(td);
      });
      tbody.append(tr);
    }
    t.append(thead,tbody);wrap.append(t);return wrap;
  }
  function fileFigure(f) {
    const card=make("div","jr-figure");
    const caption=f.kind==="confusion_matrix_estimate"?"Confusion matrix — ESTIMASI":
      f.kind==="training_history_baseline"?"Learning curve — baseline":
      f.kind==="confusion_matrix"?"Confusion matrix": "Learning curve";
    card.append(make("h3",null,caption));
    if(f.note && f.kind==="confusion_matrix_estimate") card.append(make("p","jr-note",f.note));
    const a=make("a","jr-image-link");a.href=fileUrl(f.path);a.target="_blank";a.rel="noopener";
    const image=make("img");image.src=a.href; image.alt=caption;image.loading="lazy";
    image.addEventListener("error",()=>{a.replaceWith(make("p","jr-error","Grafik tidak dapat dimuat."));});
    a.append(image);const tools=make("div","jr-row");tools.append(link("Perbesar",fileUrl(f.path),true),link("Unduh PNG",fileUrl(f.path,true)));card.append(a,tools,make("p","jr-source",f.source));
    return card;
  }
  function artifact(f) {
    const ext=fileExt(f), clean=f.label.replace(/^\s*\d+\s*[—–-]\s*/,"");
    const entry=make("details","jr-file"), summary=make("summary","jr-artifact-title"), body=make("div","jr-file-body");
    summary.append(make("span",null,clean),make("span","jr-file-type",ext.toUpperCase()));
    entry.append(summary,body);
    let loaded=false;
    entry.addEventListener("toggle",async()=>{
      if(!entry.open||loaded) return;
      loaded=true;
      body.replaceChildren(make("p","jr-muted","Memuat berkas…"));
      try {
        const ext=fileExt(f), content=make("div");
        if(ext==="png") {
          const a=make("a");a.href=fileUrl(f.path);a.target="_blank";a.rel="noopener";
          const img=make("img");img.src=a.href;img.alt=f.label;a.append(img);content.append(a);
        } else {
          const raw=await get(fileUrl(f.path),"text");
          if(ext==="csv") {
            const rows=parseCSV(raw);
            if(rows.length) content.append(table(rows[0],rows.slice(1)));
            else content.append(make("p","jr-empty","Tabel kosong."));
          } else if(ext==="json") {
            content.append(make("pre",null,JSON.stringify(JSON.parse(raw),null,2)));
          } else content.append(make("pre",null,raw));
        }
        body.replaceChildren(content);
        if(f.note) body.append(make("p","jr-muted",f.note));
        body.append(make("p","jr-source","Sumber: "+f.source),link("Unduh berkas",fileUrl(f.path,true)));
      } catch(e) {
        loaded=false;body.replaceChildren(make("p","jr-error","Berkas tidak dapat dimuat: "+e.message));
      }
    });
    return entry;
  }
  function group(title,files,open=false) {
    if(!files.length) return null;
    const d=make("details","jr-group");d.open=open;
    const inner=make("div","jr-group-inner");
    files.forEach(f=>inner.append(artifact(f)));
    d.append(make("summary",null,title+" ("+files.length+")"),inner);return d;
  }
  function category(f) {
    const name=fileName(f);
    if(f.kind.startsWith("classification_report")||name.startsWith("final_"))return "Evaluasi akhir";
    if (f.kind.includes("training")||name.includes("history")||name.startsWith("baseline_"))return "Training dan baseline";
    if (/hyperparameter|resolution|hog_|lbp_|feature_|comprehensive_experiment/.test(name))return "Eksperimen model";
    if(/ablation|without_augmentation/.test(name))return "Ablation study";
    if(/distribution|dataset_split/.test(name))return "Distribusi dataset";
    return "Metadata dan konfigurasi";
  }
  function showDetail(box,m) {
    const a=m.metrics;
    const header=make("div","jr-heading");
    header.append(make("h2",null,ARCH[m.architecture]+" · "+DATA[m.dataset]));
    const kp=make("div","jr-kpis");
    for(const [label,value] of [
      ["Accuracy",displayPct(m,"accuracy")],["Macro precision",displayPct(m,"precision_macro")],
      ["Macro recall",displayPct(m,"recall_macro")],["Macro F1",displayPct(m,"f1_macro")],
      ["Data test",num(a.test_samples)],["Test loss",Number.isFinite(a.test_loss)?a.test_loss.toFixed(4):"—"]
    ]) {
      const k=make("div","jr-kpi");k.append(make("p","jr-muted",label),make("strong",null,value));kp.append(k);
    }
    const notes=make("div");
    for(const n of m.notes||[]) notes.append(make("p","jr-note",n));
    if(m.dataset==="down_syndrome") notes.append(make("p","jr-note","Hanya hasil evaluasi agregat dataset akademik; bukan diagnosis atau skrining medis."));
    const figures=make("div","jr-figures");
    const primary=m.files.filter(f=>f.kind.startsWith("confusion_matrix")||["training_history","training_history_baseline"].includes(f.kind));
    primary.forEach(f=>figures.append(fileFigure(f)));
    const other=m.files.filter(f=>!primary.includes(f));
    box.replaceChildren(header,kp,make("p","jr-muted","Presisi sumber: "+(a.metric_precision||"Sesuai laporan")),notes,figures);
    for(const title of ["Evaluasi akhir","Training dan baseline","Eksperimen model","Ablation study","Distribusi dataset","Metadata dan konfigurasi"]) {
      const g=group(title,other.filter(f=>category(f)===title),false); if(g)box.append(g);
    }
    box.append(make("p","jr-source","Sumber: "+m.source));
  }
  async function init() {
    const mount=document.getElementById("experiment-mount");
    if(!mount || document.getElementById("jst-reports"))return;
    const root=make("div");root.id="jst-reports";
    root.append(make("p","jr-muted","Memuat laporan eksperimen…"));mount.append(root);
    try {
      const data=await get(BASE+"/manifest");
      const models=data.models;
      if(!Array.isArray(models)||models.length!==16)throw new Error("Manifest tidak berisi 16 model.");
      const summary=panel("Rekap evaluasi test set");
      const filters=make("div","jr-controls");
      const dataset=select("Dataset",{all:"Semua dataset",...DATA},"flora");
      const arch=select("Arsitektur",{all:"Semua arsitektur",...ARCH},"all");
      filters.append(dataset.wrapper,arch.wrapper,link("Unduh CSV",fileUrl("summary_metrics.csv",true)));
      const rowTable=make("div"),count=make("p","jr-muted");
      summary.append(filters,count,rowTable,make("p","jr-note","Jumlah dan pembagian test set dapat berbeda antar model. Perbandingan bersifat deskriptif. Tanda ≈ menunjukkan pembulatan dari laporan asli."));
      const chart=panel("Perbandingan metrik per dataset","Skala 0–100%; jumlah sampel ditampilkan pada tabel rekap.");
      const chartFilters=make("div","jr-controls");
      const chartDataset=select("Dataset",DATA,"flora");
      const chartMetric=select("Metrik",METRIC,"accuracy");
      chartFilters.append(chartDataset.wrapper,chartMetric.wrapper);
      const chartArea=make("div","jr-chart");chart.append(chartFilters,chartArea);
      const detail=panel("Detail eksperimen");
      const detailControl=select("Model",Object.fromEntries(models.map(m=>[key(m),ARCH[m.architecture]+" · "+DATA[m.dataset]])),key(models[0]));
      const content=make("div","jr-detail-content");
      detail.append(detailControl.wrapper,content);
      function renderDetail() {
        const m=models.find(m=>key(m)===detailControl.el.value);
        if(m)showDetail(content,m);
      }
      function renderTable() {
        const filtered=models.filter(m=>(dataset.el.value==="all"||m.dataset===dataset.el.value)&&(arch.el.value==="all"||m.architecture===arch.el.value));
        count.textContent=filtered.length+" dari "+models.length+" model";
        rowTable.replaceChildren(table(["Dataset","Arsitektur","Accuracy","Macro precision","Macro recall","Macro F1","N test","Test loss","Detail"],
          filtered.map(m=>{
            const button=make("button","jr-button","Lihat");button.type="button";
            button.onclick=()=>{detailControl.el.value=key(m);renderDetail();detail.scrollIntoView({behavior:"smooth",block:"start"});detailControl.el.focus({preventScroll:true});};
            const a=m.metrics;
            return [DATA[m.dataset],ARCH[m.architecture],displayPct(m,"accuracy"),displayPct(m,"precision_macro"),displayPct(m,"recall_macro"),displayPct(m,"f1_macro"),num(a.test_samples),Number.isFinite(a.test_loss)?a.test_loss.toFixed(4):"—",button];
          }),[2,3,4,5,6,7]));
      }
      function renderChart() {
        const metric=chartMetric.el.value;
        chartArea.replaceChildren();
        models.filter(m=>m.dataset===chartDataset.el.value).forEach(m=>{
          const v=m.metrics[metric], row=make("div","jr-chartrow"), track=make("div","jr-track"), bar=make("div","jr-bar");
          bar.style.width=Number.isFinite(v)?Math.max(0,Math.min(100,100*v))+"%":"0%";
          track.append(bar);row.append(make("span",null,ARCH[m.architecture]),track,make("span","jr-value",displayPct(m,metric)));chartArea.append(row);
        });
        const axis=make("div","jr-axis");["0%","25%","50%","75%","100%"].forEach(x=>axis.append(make("span",null,x)));chartArea.append(axis);
      }
      dataset.el.onchange=()=>{renderTable();if(dataset.el.value!=="all"){chartDataset.el.value=dataset.el.value;renderChart();}};
      arch.el.onchange=renderTable;chartDataset.el.onchange=renderChart;chartMetric.el.onchange=renderChart;detailControl.el.onchange=renderDetail;
      root.replaceChildren(summary,chart,detail);
      renderTable();renderChart();renderDetail();
    } catch(e) {
      root.replaceChildren(make("p","jr-error","Laporan eksperimen belum dapat dimuat ("+e.message+"). Periksa folder experiments dan router API."));
    }
  }
  if(document.readyState==="loading")document.addEventListener("DOMContentLoaded",init,{once:true});else init();
})();
