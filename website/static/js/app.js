(() => {
  "use strict";
  const $=id=>document.getElementById(id);
  const element=(tag,cls,text)=>{
    const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n;
  };
  const DATA={flora:{name:"Flora Vokal",desc:"Audio · 10 kelas",guide:"Alamanda, anggrek, dahlia, krisan, lily, matahari, mawar, melati, teratai, tulip."},
    cats_dogs:{name:"Cats and Dogs",desc:"Gambar · 2 kelas",guide:"Kucing dan anjing."},
    batik:{name:"Motif Batik",desc:"Gambar · 20 kelas",guide:"Gunakan gambar motif yang terlihat jelas."},
    down_syndrome:{name:"Down Syndrome",desc:"Gambar · 2 kelas",guide:"Gunakan sampel dataset akademik yang diizinkan."}};
  const ARCH={mlp:"MLP",mobilenetv2:"MobileNetV2",vgg16:"VGG16",cnn:"CNN"};
  const pages={dashboard:["Dashboard","Ringkasan model dan dataset klasifikasi."],prediction:["Klasifikasi","Uji satu arsitektur menggunakan gambar atau suara."],comparison:["Perbandingan Model","Bandingkan empat arsitektur menggunakan input yang sama."],experiments:["Hasil Eksperimen","Performa model dari eksperimen asli kelompok."]};
  const MAX_BYTES=20*1024*1024;
  let page="dashboard", audioMode="record", selectedFile=null, objectURL=null, busy=false, requestId=0, lastModels=[], archiveModels=[];

  const percent=v=>v!==null&&v!==undefined&&Number.isFinite(Number(v))?(Number(v)*100).toFixed(2)+"%":"—";
  const formatNumber=v=>Number.isFinite(Number(v))?Number(v).toLocaleString("id-ID"):"—";
  const time=v=>Number.isFinite(Number(v))?Number(v).toLocaleString("id-ID",{maximumFractionDigits:2})+" ms":"—";
  async function getJSON(path,opts){
    const response=await fetch(path,opts);
    const data=await response.json().catch(()=>({}));
    if(!response.ok)throw new Error(typeof data.detail==="string"?data.detail:("HTTP "+response.status));
    return data;
  }
  function clearResults(){["result-message","comparison-summary","prediction-results"].forEach(id=>$(id).replaceChildren());}
  function setError(value){$("input-error").textContent=value||"";$("input-error").hidden=!value;}
  function setRecordError(value){$("record-error").textContent=value||"";$("record-error").hidden=!value;}
  function revokePreview(){
    $("audio-preview").pause();$("audio-preview").removeAttribute("src");$("audio-preview").load();
    $("image-preview").removeAttribute("src");
    if(objectURL)URL.revokeObjectURL(objectURL);objectURL=null;
  }
  function clearFile(resetInput=true){
    selectedFile=null;revokePreview();
    if(resetInput)$("file-input").value="";
    $("preview").hidden=true;$("image-preview").hidden=true;$("audio-preview").hidden=true;$("private-preview").hidden=true;
    updateControls();
  }
  function validFile(file){
    if(!file||!file.size)return "File kosong atau belum dipilih.";
    if(file.size>MAX_BYTES)return "Ukuran file maksimal 20 MB.";
    const ext=file.name.split(".").pop().toLowerCase();
    if($("dataset").value==="flora"&&ext!=="wav")return "Gunakan file audio berformat WAV.";
    if($("dataset").value!=="flora"&&!["jpg","jpeg","png","bmp"].includes(ext))return "Gunakan gambar JPG, JPEG, PNG atau BMP.";
    return "";
  }
  function chooseFile(file,origin,duration=null){
    clearFile(false);setError("");clearResults();
    const error=validFile(file);
    if(error){$("file-input").value="";setError(error);return;}
    selectedFile=file;
    $("preview-name").textContent=file.name;
    $("preview-meta").textContent=(file.size/1024).toFixed(1)+" KB"+(duration!==null?" · "+duration.toFixed(1)+" detik":"")+(origin==="record"?" · Hasil rekaman":"");
    if($("dataset").value==="flora"){
      objectURL=URL.createObjectURL(file);$("audio-preview").src=objectURL;$("audio-preview").hidden=false;
    }else if($("dataset").value==="down_syndrome"){
      $("private-preview").hidden=false;
    }else{
      objectURL=URL.createObjectURL(file);$("image-preview").src=objectURL;$("image-preview").hidden=false;
    }
    $("preview").hidden=false;updateControls();
  }
  function drawWave(samples){
    const canvas=$("waveform"), ctx=canvas.getContext("2d");
    if(!ctx)return;
    const w=canvas.width,h=canvas.height;
    ctx.clearRect(0,0,w,h);ctx.strokeStyle="#adcfca";ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(0,h/2);ctx.lineTo(w,h/2);ctx.stroke();
    if(!samples||!samples.length)return;
    ctx.lineWidth=2;ctx.strokeStyle="#087f75";ctx.beginPath();
    for(let i=0;i<w;i++){const k=Math.min(samples.length-1,Math.floor(i*samples.length/w));const y=h/2-Math.max(-1,Math.min(1,samples[k]*2))*h*.45;i?ctx.lineTo(i,y):ctx.moveTo(i,y);}
    ctx.stroke();
  }
  const recorder=new window.JSTAudio.Recorder({
    onState(state){
      const states={idle:"Siap merekam",requesting:"Menunggu izin mikrofon…",recording:"Sedang merekam",stopping:"Menyiapkan file WAV…",ready:"Rekaman selesai"};
      $("record-state").textContent=states[state]||state;
      document.querySelector(".recorder").classList.toggle("recording",state==="recording");
      updateControls();
    },
    onTime(seconds){$("record-timer").textContent="00:"+String(Math.floor(Math.min(seconds,6))).padStart(2,"0");},
    onWave:drawWave,
    onError:value=>setRecordError(value),
    onFile:(file,duration)=>chooseFile(file,"record",duration)
  });
  function updateControls(){
    const rs=recorder.state, active=["requesting","recording","stopping"].includes(rs);
    const academic=$("dataset").value==="down_syndrome";
    const okay=selectedFile&&!busy&&!active&&(!academic||$("academic-confirmed").checked);
    $("predict-button").disabled=!okay;
    $("predict-button").textContent=busy?"Memproses…":page==="comparison"?"Bandingkan empat model":"Jalankan prediksi";
    $("record-start").disabled=busy||active||rs==="ready";
    $("record-start").hidden=rs==="ready";
    $("record-stop").disabled=busy||rs!=="recording";
    $("record-stop").hidden=rs==="idle"||rs==="ready";
    $("record-reset").hidden=!(rs==="ready"||rs==="requesting");
    $("record-reset").textContent=rs==="requesting"?"Batal":"Rekam ulang";
    $("record-reset").disabled=busy;
    ["dataset","architecture","mode-record","mode-upload","file-input","clear-file","academic-confirmed"].forEach(id=>$(id).disabled=busy);
    $("input-ready").textContent=busy?"Model sedang memproses input.":active?"Selesaikan rekaman terlebih dahulu.":selectedFile?(academic&&!$("academic-confirmed").checked?"Konfirmasi penggunaan akademik terlebih dahulu.":"Input siap diproses."):$("dataset").value==="flora"&&audioMode==="record"?"Mulai rekam suara terlebih dahulu.":"Pilih file untuk menguji model.";
  }
  function setMode(mode){
    if(busy)return;
    recorder.cancel();clearFile();setError("");setRecordError("");clearResults();audioMode=mode;refreshInput();
  }
  function refreshInput(){
    const ds=$("dataset").value,isAudio=ds==="flora",academic=ds==="down_syndrome";
    $("dataset-info-name").textContent=DATA[ds].name;$("dataset-info-desc").textContent=DATA[ds].desc;$("class-guide").textContent=DATA[ds].guide;
    $("input-title").textContent=isAudio?"Input audio":"Input gambar";$("input-format").textContent=isAudio?"WAV":"JPG / PNG / BMP";
    $("input-mode").hidden=!isAudio;$("mode-record").setAttribute("aria-pressed",String(audioMode==="record"));$("mode-upload").setAttribute("aria-pressed",String(audioMode==="upload"));
    $("record-panel").hidden=!(isAudio&&audioMode==="record");$("upload-panel").hidden=isAudio&&audioMode==="record";
    $("file-input").accept=isAudio?".wav":".jpg,.jpeg,.png,.bmp";
    $("file-hint").textContent=isAudio?"WAV · maksimal 20 MB":"JPG, JPEG, PNG, BMP · maksimal 20 MB";
    $("drop-title").textContent=isAudio?"Tarik file audio WAV ke sini":"Tarik gambar ke sini";
    $("academic-notice").hidden=!academic;
    updateControls();
  }
  function resetForDataset(){
    recorder.cancel();clearFile();setError("");setRecordError("");clearResults();$("academic-confirmed").checked=false;audioMode="record";refreshInput();
  }
  function showPage(next,dataset){
    if(!pages[next])return;
    if(page!==next){
      requestId++; // A response from a previous page must not replace the current page's results.
      recorder.cancel();clearFile();setError("");setRecordError("");clearResults();$("academic-confirmed").checked=false;
    }
    page=next;
    document.querySelectorAll(".section").forEach(s=>s.classList.toggle("active",s.id===((next==="prediction"||next==="comparison")?"predict-section":next)));
    document.querySelectorAll(".nav-button").forEach(b=>{
      const active=b.dataset.page===next;b.classList.toggle("active",active);if(active)b.setAttribute("aria-current","page");else b.removeAttribute("aria-current");
    });
    $("page-title").textContent=pages[next][0];$("page-subtitle").textContent=pages[next][1];
    $("architecture-field").hidden=next==="comparison";$("all-architectures").hidden=next!=="comparison";
    if(dataset&&DATA[dataset]&&!busy){$("dataset").value=dataset;resetForDataset();}
    refreshInput();window.scrollTo({top:0,left:0,behavior:"auto"});
  }
  document.querySelectorAll(".nav-button").forEach(b=>b.addEventListener("click",()=>showPage(b.dataset.page)));
  document.querySelectorAll("[data-go]").forEach(b=>b.addEventListener("click",()=>showPage(b.dataset.go)));
  document.querySelectorAll(".dataset-card").forEach(b=>b.addEventListener("click",()=>showPage("prediction",b.dataset.dataset)));
  $("dataset").addEventListener("change",resetForDataset);
  $("architecture").addEventListener("change",clearResults);
  $("academic-confirmed").addEventListener("change",updateControls);
  $("mode-record").onclick=()=>setMode("record");$("mode-upload").onclick=()=>setMode("upload");
  $("record-start").onclick=()=>{if(busy)return;clearFile();clearResults();setRecordError("");setError("");recorder.start();};
  $("record-stop").onclick=()=>recorder.stop();
  $("record-reset").onclick=()=>{recorder.cancel();clearFile();clearResults();setRecordError("");};
  $("clear-file").onclick=()=>{recorder.cancel();clearFile();clearResults();setError("");setRecordError("");};
  $("file-input").addEventListener("change",()=>{if(busy)return;const f=$("file-input").files[0];if(f)chooseFile(f,"upload");});
  const drop=$("drop-zone");
  ["dragover","dragenter"].forEach(kind=>drop.addEventListener(kind,e=>{e.preventDefault();if(!busy)drop.classList.add("dragging");}));
  ["dragleave","drop"].forEach(kind=>drop.addEventListener(kind,e=>{e.preventDefault();drop.classList.remove("dragging");}));
  drop.addEventListener("drop",e=>{if(busy)return;const f=e.dataTransfer.files[0];if(f){$("file-input").value="";chooseFile(f,"upload");}});
  window.addEventListener("pagehide",()=>{recorder.cancel();revokePreview();});
  function progressRow(label,value){
    const v=Number(value), row=element("div","prob-item");
    const title=element("div","prob-label");title.append(element("span",null,label),element("strong",null,percent(v)));
    const track=element("div","progress-track"), fill=element("div","progress-fill");fill.style.width=(Number.isFinite(v)?Math.max(0,Math.min(100,v*100)):0)+"%";track.append(fill);row.append(title,track);return row;
  }
  function summaryMessage(title,detail,type){
    const box=element("div","message-panel"+(type==="error"?" error":""));
    if(type==="loading")box.append(element("div","spinner"));
    const text=element("div");text.append(element("strong",null,title),element("p","muted",detail));box.append(text);$("result-message").replaceChildren(box);
  }
  function renderResult(r){
    const card=element("article","panel result-card");
    const header=element("div","result-top");header.append(element("h3",null,r.architecture_name||ARCH[r.architecture]||r.architecture));
    if(r.status==="error"){
      card.classList.add("error");card.append(header,element("p","inline-error",r.error||"Model tidak berhasil memproses input."));return card;
    }
    header.append(element("span","format-tag",r.runtime==="vgg_service"?"VGG service":"TensorFlow"));
    const pred=element("div");pred.append(element("p","muted","Kelas prediksi"),element("div","prediction",r.predicted_label),element("p","score","Skor model: "+percent(r.confidence)));
    card.append(header,pred);
    const probs=[...(r.probabilities||[])].sort((a,b)=>Number(b.probability)-Number(a.probability));
    const rows=element("div","probability-list");probs.slice(0,5).forEach(p=>rows.append(progressRow(p.label,p.probability)));card.append(rows);
    if(probs.length>5){
      const rest=element("details","prob-extra");rest.append(element("summary",null,"Lihat "+(probs.length-5)+" kelas lainnya"));
      const more=element("div","probability-list");probs.slice(5).forEach(p=>more.append(progressRow(p.label,p.probability)));rest.append(more);card.append(rest);
    }
    const metrics=element("div","result-metrics");
    for(const [label,value] of [["Parameter",formatNumber(r.parameters)],["Ukuran model",r.model_size_mb+" MB"],["Preprocessing",time(r.preprocessing_ms)],["Jalur inferensi",time(r.inference_path_ms)],["Total proses",time(r.total_ms)]]){
      const block=element("div");block.append(element("span",null,label),element("strong",null,value));metrics.append(block);
    }
    card.append(metrics);
    if(r.academic_only) card.append(element("p","notice","Keluaran model untuk dataset akademik, bukan diagnosis."));
    return card;
  }
  function renderComparison(results){
    const box=element("article","panel summary-table");box.append(element("h2",null,"Ringkasan perbandingan"));
    const wrap=element("div","table-wrap"),table=element("table"),head=element("thead"),tr=element("tr");
    ["Arsitektur","Kelas prediksi","Skor model","Preprocessing","Jalur inferensi","Total proses"].forEach(h=>tr.append(element("th",null,h)));head.append(tr);table.append(head);
    const body=element("tbody");
    for(const r of results){
      const row=element("tr");
      const values=r.status==="error"?[r.architecture_name||ARCH[r.architecture]||r.architecture,"Gagal","—","—","—","—"]:[r.architecture_name||ARCH[r.architecture]||r.architecture,r.predicted_label,percent(r.confidence),time(r.preprocessing_ms),time(r.inference_path_ms),time(r.total_ms)];
      values.forEach((v,i)=>row.append(element("td",r.status==="error"&&i===1?"failed":null,v)));body.append(row);
    }
    table.append(body);wrap.append(table);box.append(wrap,element("p","muted small","Skor model bukan accuracy test set. Waktu proses dapat mencakup pemuatan model dan komunikasi layanan lokal."));$("comparison-summary").append(box);
  }
  $("prediction-form").addEventListener("submit",async e=>{
    e.preventDefault();if(busy||!selectedFile||["requesting","recording","stopping"].includes(recorder.state))return;
    const ds=$("dataset").value, compare=page==="comparison", path=compare?"/api/compare":"/api/predict", error=validFile(selectedFile);
    if(error){setError(error);return;}
    if(ds==="down_syndrome"&&!$("academic-confirmed").checked){setError("Konfirmasi penggunaan sampel akademik diperlukan.");return;}
    const file=selectedFile,id=++requestId, form=new FormData();
    form.append("dataset",ds);form.append("file",file,file.name);form.append("academic_confirmed",String($("academic-confirmed").checked));
    if(!compare)form.append("architecture",$("architecture").value);
    busy=true;updateControls();clearResults();setError("");
    summaryMessage("Memproses "+(compare?"empat model":"prediksi")+"…","Pemuatan model pertama kali mungkin memerlukan waktu lebih lama.","loading");
    try{
      const data=await getJSON(path,{method:"POST",body:form});
      if(id!==requestId)return;
      const results=compare?data.results:[data.result];
      if(!Array.isArray(results)||!results.length||results.some(r=>!r))throw new Error("Respons API tidak sesuai.");
      const count=compare?data.successful_models:1;
      const headline=compare?count+"/4 model berhasil":"Prediksi selesai";
      summaryMessage(headline, file.name+" · "+DATA[ds].name+". Skor model bukan jaminan kebenaran prediksi.",count===0?"error":"success");
      if(compare)renderComparison(results);
      $("prediction-results").classList.toggle("single",!compare);results.forEach(r=>$("prediction-results").append(renderResult(r)));
      $("result-message").scrollIntoView({behavior:"smooth",block:"start"});
    }catch(err){if(id===requestId)summaryMessage("Prediksi gagal",err.message,"error");}
    finally{busy=false;updateControls();}
  });
  function renderModels(){
    const ds=$("model-filter").value;
    const models=lastModels.filter(m=>ds==="all"||m.dataset===ds);
    const body=$("models-table");body.replaceChildren();
    for(const m of models){
      const row=element("tr");[m.architecture_name,m.dataset_name,m.input_shape.join(" × "),m.num_classes,m.model_size_mb+" MB"].forEach(v=>row.append(element("td",null,v)));body.append(row);
    }
    $("model-count").textContent=models.length+" dari "+lastModels.length+" model";
  }
  function renderDashboardChart(){
    const root=$("dashboard-chart"), ds=$("dashboard-metric-dataset").value;
    root.replaceChildren();
    for(const a of Object.keys(ARCH)){
      const item=archiveModels.find(m=>m.architecture===a&&m.dataset===ds);
      if(!item)continue;
      const value=item.metrics.accuracy,row=element("div","chart-row"), track=element("div","progress-track"),bar=element("div","progress-fill");
      bar.style.width=Math.max(0,Math.min(100,value*100))+"%";track.append(bar);
      row.append(element("span",null,ARCH[a]),track,element("strong",null,percent(value)));root.append(row);
    }
    if(!root.children.length)root.append(element("p","muted","Laporan eksperimen belum tersedia."));
  }
  $("model-filter").addEventListener("change",renderModels);$("dashboard-metric-dataset").addEventListener("change",renderDashboardChart);
  async function initialize(){
    try{
      const h=await getJSON("/api/health");
      $("server-status").textContent="Backend aktif";$("total-models").textContent=h.total_models;$("total-architectures").textContent=h.architectures;$("total-datasets").textContent=h.datasets;
      const data=await getJSON("/api/models");lastModels=data.models||[];renderModels();
    }catch(e){$("server-status").classList.add("error");$("server-status").textContent="Backend / model bermasalah";$("model-count").textContent="Gagal memuat daftar model: "+e.message;}
    try{archiveModels=(await getJSON("/api/experiment-reports/manifest")).models||[];renderDashboardChart();}
    catch(e){$("dashboard-chart").replaceChildren(element("p","muted","Laporan tidak dapat dimuat."));}
  }
  refreshInput();drawWave(null);initialize();
})();
