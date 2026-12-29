(() => {
  "use strict";
  // PCM 16-bit mono RIFF/WAVE, with the actual capture sampling rate.
  function encodeWav(chunks, sampleRate) {
    const length=chunks.reduce((n,c)=>n+c.length,0);
    const bytes=new ArrayBuffer(44+length*2), view=new DataView(bytes);
    const str=(offset,s)=>{for(let i=0;i<s.length;i++)view.setUint8(offset+i,s.charCodeAt(i));};
    str(0,"RIFF");view.setUint32(4,36+length*2,true);str(8,"WAVE");
    str(12,"fmt ");view.setUint32(16,16,true);view.setUint16(20,1,true);
    view.setUint16(22,1,true);view.setUint32(24,sampleRate,true);
    view.setUint32(28,sampleRate*2,true);view.setUint16(32,2,true);view.setUint16(34,16,true);
    str(36,"data");view.setUint32(40,length*2,true);
    let i=44;
    for(const chunk of chunks) for(const raw of chunk){
      const x=Number.isFinite(raw)?Math.max(-1,Math.min(1,raw)):0;
      view.setInt16(i,Math.round(x<0?x*32768:x*32767),true);i+=2;
    }
    return bytes;
  }
  const MAX_SECONDS=6;
  function message(error) {
    if(error.name==="NotAllowedError"||error.name==="SecurityError")return "Izin mikrofon ditolak. Izinkan mikrofon melalui pengaturan browser, lalu coba lagi.";
    if(error.name==="NotFoundError"||error.name==="DevicesNotFoundError")return "Mikrofon tidak ditemukan.";
    if(error.name==="NotReadableError"||error.name==="TrackStartError")return "Mikrofon tidak dapat digunakan. Periksa apakah mikrofon sedang dipakai aplikasi lain.";
    return error.message||"Perekaman gagal. Kamu masih dapat menggunakan upload audio.";
  }

  class Recorder {
    constructor(handlers={}) {
      this.handlers=handlers;this.session=null;this.state="idle";this.sequence=0;
    }
    stateTo(s){this.state=s;this.handlers.onState?.(s);}
    disposeSession(session){
      if(!session)return;
      clearTimeout(session.autoTimer);clearTimeout(session.stopTimer);clearInterval(session.tick);
      if(session.stream)session.stream.getTracks().forEach(t=>t.stop());
      if(session.node){session.node.port.onmessage=null;session.node.onprocessorerror=null;session.node.disconnect();}
      session.source?.disconnect();session.mute?.disconnect();
      if(session.context && session.context.state!=="closed")session.context.close().catch(()=>{});
    }
    cancel(){
      this.sequence++;
      const s=this.session;this.session=null;
      this.disposeSession(s);this.stateTo("idle");this.handlers.onTime?.(0);this.handlers.onWave?.(null);
    }
    async start(){
      if(this.state!=="idle"&&this.state!=="ready")return;
      this.cancel();
      const id=this.sequence;
      const s={chunks:[],count:0,peak:0};this.session=s;this.stateTo("requesting");
      try{
        const C=window.AudioContext||window.webkitAudioContext;
        if(!window.isSecureContext||!navigator.mediaDevices?.getUserMedia||!C||!window.AudioWorkletNode)throw new Error("Perekaman membutuhkan browser modern melalui localhost atau HTTPS. Gunakan upload WAV jika tidak tersedia.");
        // Create/resume while the user's click provides activation.
        try{s.context=new C({sampleRate:16000});}catch(_){s.context=new C();}
        const resume=s.context.resume();
        resume.catch(()=>{});
        const stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:{ideal:1},echoCancellation:false,noiseSuppression:false,autoGainControl:false},video:false});
        if(this.sequence!==id||this.session!==s){stream.getTracks().forEach(t=>t.stop());return;}
        s.stream=stream;
        await resume;
        await s.context.audioWorklet.addModule("/static/js/pcm_recorder_worklet.js?v=2");
        if(this.sequence!==id||this.session!==s)return;
        s.rate=s.context.sampleRate;
        s.source=s.context.createMediaStreamSource(stream);
        s.node=new AudioWorkletNode(s.context,"jst-pcm-recorder",{numberOfInputs:1,numberOfOutputs:1,outputChannelCount:[1],processorOptions:{maxSamples:Math.floor(s.rate*MAX_SECONDS)}});
        s.mute=s.context.createGain();s.mute.gain.value=0;
        s.node.port.onmessage=e=>{
          if(this.session!==s)return;
          if(e.data.type==="samples"){
            const samples=e.data.samples;
            s.chunks.push(samples);s.count+=samples.length;
            for(const x of samples)s.peak=Math.max(s.peak,Math.abs(x));
            this.handlers.onTime?.(s.count/s.rate);
            this.handlers.onWave?.(samples);
          }else if(e.data.type==="done")this.complete(s);
        };
        s.node.onprocessorerror=()=>this.fail(s,new Error("Pemrosesan audio pada browser gagal."));
        stream.getAudioTracks().forEach(t=>{t.onended=()=>{if(this.session===s && this.state==="recording")this.stop();};});
        s.source.connect(s.node);s.node.connect(s.mute);s.mute.connect(s.context.destination);
        this.stateTo("recording");
        // Wall clock fallback if the audio processor cannot receive samples.
        s.autoTimer=setTimeout(()=>this.stop(),(MAX_SECONDS+0.4)*1000);
      }catch(error){
        if(this.session===s)this.fail(s,error);
      }
    }
    stop(){
      const s=this.session;
      if(!s||this.state!=="recording")return;
      this.stateTo("stopping");
      // Ask the processor to flush any pending samples, then close the microphone.
      s.node.port.postMessage("stop");
      s.stream.getTracks().forEach(t=>t.stop());
      clearTimeout(s.autoTimer);
      s.stopTimer=setTimeout(()=>{if(this.session===s)this.complete(s);},1000);
    }
    fail(s,error){
      if(this.session!==s)return;this.session=null;this.disposeSession(s);this.stateTo("idle");
      this.handlers.onTime?.(0);this.handlers.onWave?.(null);this.handlers.onError?.(message(error));
    }
    async complete(s){
      if(this.session!==s||s.completing)return;
      s.completing=true;this.stateTo("stopping");
      clearTimeout(s.stopTimer);clearTimeout(s.autoTimer);
      s.stream.getTracks().forEach(t=>t.stop());
      const duration=s.count/s.rate;
      if(duration<0.25){this.fail(s,new Error("Rekaman terlalu pendek. Ucapkan satu nama bunga dan coba lagi."));return;}
      if(s.peak<0.0001){this.fail(s,new Error("Tidak ada sinyal suara yang cukup jelas. Periksa mikrofon dan coba lagi."));return;}
      try{
        let chunks=s.chunks, rate=s.rate;
        // Training WAVs use 16 kHz. The offline Web Audio renderer resamples
        // with filtering when the hardware/context runs at a different rate.
        if(rate!==16000){
          const Offline=window.OfflineAudioContext||window.webkitOfflineAudioContext;
          if(!Offline)throw new Error("Browser tidak mendukung konversi sample rate. Gunakan upload WAV.");
          const offline=new Offline(1,Math.max(1,Math.round(s.count*16000/rate)),16000);
          const buf=offline.createBuffer(1,s.count,rate);let offset=0;
          for(const c of chunks){buf.getChannelData(0).set(c,offset);offset+=c.length;}
          const src=offline.createBufferSource();src.buffer=buf;src.connect(offline.destination);src.start();
          const result=await offline.startRendering();
          if(this.session!==s)return;
          chunks=[result.getChannelData(0)];rate=16000;
        }
        const wav=encodeWav(chunks,rate);
        const name="rekaman_flora_"+Date.now()+".wav";
        const file=new File([wav],name,{type:"audio/wav"});
        this.session=null;this.disposeSession(s);this.stateTo("ready");
        this.handlers.onTime?.(duration);this.handlers.onWave?.(null);
        this.handlers.onFile?.(file,duration,rate);
      }catch(error){this.fail(s,error);}
    }
  }
  window.JSTAudio={Recorder,encodeWav,MAX_SECONDS};
})();
