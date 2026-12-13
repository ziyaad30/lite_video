const $=id=>document.getElementById(id);
const form=$("form"),prompt=$("prompt"),preview=$("preview");
let activeJob=null,pollHandle=null,startedAt=0,clockHandle=null,currentProgress=0;
function updatePreviewRatio(){const w=Number($("width").value)||16,h=Number($("height").value)||9;if(w>0&&h>0){$("video-frame").style.setProperty("--preview-ratio",w+" / "+h);$("video-frame").style.setProperty("--preview-width-ratio",String(w/h));}}
$("width").addEventListener("input",updatePreviewRatio);$("height").addEventListener("input",updatePreviewRatio);updatePreviewRatio();
const formatClock=seconds=>{const n=Math.max(0,Math.floor(seconds));return [Math.floor(n/3600),Math.floor(n%3600/60),n%60].map(v=>String(v).padStart(2,"0")).join(":");};
const setProgress=(value,label)=>{currentProgress=Math.max(0,Math.min(1,Number(value)||0));$("fill").style.width=Math.round(currentProgress*100)+"%";$("percent").textContent=Math.round(currentProgress*100)+"%";if(label)$("stage").textContent=label;updateTimer();};
function updateTimer(){const running=startedAt?Math.floor((Date.now()-startedAt)/1000):0;const remaining=currentProgress>=1?0:(currentProgress>=.03?running*(1-currentProgress)/currentProgress:0);const eta=currentProgress>=.03||currentProgress>=1?formatClock(remaining):"00:00:00";$("elapsed").textContent=formatClock(running)+" / "+eta;}
prompt.addEventListener("input",()=>$("count").textContent=prompt.value.length+" / 10000");
preview.addEventListener("loadedmetadata",()=>{$("empty").hidden=true;$("output-state").textContent="COMPLETE";$("meta").textContent=preview.videoWidth+" × "+preview.videoHeight+" · "+preview.duration.toFixed(2)+" sec · video + audio";});
form.addEventListener("submit",async e=>{
 e.preventDefault();$("notice").hidden=true;
 const width=Number($("width").value),height=Number($("height").value),frames=Number($("frames").value),steps=Number($("steps").value);
 if(!prompt.value.trim()||!Number.isInteger(width)||!Number.isInteger(height)||width<=0||height<=0||!Number.isInteger(frames)||frames<=0||!Number.isInteger(steps)||steps<=0||width%32||height%32){$("notice").textContent="Enter a prompt, valid dimensions (multiples of 32), and positive whole-number frame and step counts.";$("notice").hidden=false;return;}
 $("generate").disabled=true;$("generate").textContent="STARTING…";$("output-state").textContent="GENERATING";$("state").textContent="GENERATING";setProgress(.01,"Starting generation");startedAt=Date.now();currentProgress=.01;updateTimer();clockHandle=setInterval(updateTimer,500);
 try{const r=await fetch("/api/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({prompt:prompt.value.trim(),width,height,frames,steps})});const data=await r.json();if(!r.ok)throw new Error(data.error||"Could not start generation.");activeJob=data.job_id;poll();}
 catch(err){fail(err.message);}
});
async function poll(){if(!activeJob)return;try{const r=await fetch("/api/jobs/"+activeJob);const j=await r.json();setProgress(j.progress||0,j.stage||"Generating");if(j.status==="complete"){preview.src=j.video_url;$("download").href=j.video_url+"/download";$("download").hidden=false;$("state").textContent="COMPLETE";$("output-state").textContent="COMPLETE";$("generate").disabled=false;$("generate").innerHTML="<span>↻</span> GENERATE ANOTHER";clearInterval(clockHandle);currentProgress=1;updateTimer();activeJob=null;return;}if(j.status==="error"){fail(j.error||"Generation failed.");return;}if(j.status==="cancelled"){fail("Generation cancelled.");return;}pollHandle=setTimeout(poll,1000);}catch(err){fail(err.message);}}
function fail(message){clearTimeout(pollHandle);clearInterval(clockHandle);$("notice").textContent=message;$("notice").hidden=false;$("state").textContent="ERROR";$("output-state").textContent="ERROR";$("stage").textContent="Generation failed";$("generate").disabled=false;$("generate").innerHTML="<span>↻</span> TRY AGAIN";activeJob=null;}
