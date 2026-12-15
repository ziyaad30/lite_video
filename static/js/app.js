const $=id=>document.getElementById(id);
const form=$("form"),prompt=$("prompt"),preview=$("preview");
const loraEnabled=$("lora-enabled"),loraStrength=$("lora-strength"),loraSelect=$("lora-select");
let availableLoras=[];
function syncLoraControls(){loraStrength.disabled=!loraEnabled.checked;loraSelect.disabled=!loraEnabled.checked||availableLoras.length===0;}
loraEnabled.addEventListener("change",()=>{syncLoraControls();saveUiSettings();});
async function loadLoraOptions(){
 try{
  const response=await fetch("/api/loras"),data=await response.json();
  if(!response.ok)throw new Error(data.error||"Could not load LoRA adapters.");
  availableLoras=Array.isArray(data.adapters)?data.adapters:[];
  const previous=new Set(JSON.parse(localStorage.getItem(SETTINGS_STORAGE_KEY)||"{}").lora_paths||[]);
  loraSelect.replaceChildren();
  for(const adapter of availableLoras){const option=document.createElement("option");option.value=adapter.id;option.textContent=adapter.name;option.selected=previous.has(adapter.id)||(!previous.size&&availableLoras.length===1);loraSelect.append(option);}
  $("lora-hint").textContent=availableLoras.length?availableLoras.length+" local adapter(s) available. Use Ctrl/Shift to select multiple.":"No adapters found in models/loras.";
  syncLoraControls();
 }catch(error){$("lora-hint").textContent=error.message;syncLoraControls();}
}
loraSelect.addEventListener("change",saveUiSettings);
loadLoraOptions();
let activeJob=null,pollHandle=null,startedAt=0,clockHandle=null,currentProgress=0;
const formatClock=seconds=>{const n=Math.max(0,Math.floor(seconds));return [Math.floor(n/3600),Math.floor(n%3600/60),n%60].map(v=>String(v).padStart(2,"0")).join(":");};
const setProgress=(value,label)=>{currentProgress=Math.max(0,Math.min(1,Number(value)||0));$("fill").style.width=Math.round(currentProgress*100)+"%";$("percent").textContent=Math.round(currentProgress*100)+"%";if(label)$("stage").textContent=label;updateTimer();};
function updateTimer(){const running=startedAt?Math.floor((Date.now()-startedAt)/1000):0;const remaining=currentProgress>=1?0:(currentProgress>=.03?running*(1-currentProgress)/currentProgress:0);const eta=currentProgress>=.03||currentProgress>=1?formatClock(remaining):"00:00:00";$("elapsed").textContent=formatClock(running)+" / "+eta;}

let referenceFile=null,referenceObjectUrl=null;
const upload=$("image-upload"),fileInput=$("reference-file"),referencePreview=$("reference-preview");
function clearReference(){
 referenceFile=null;fileInput.value="";
 if(referenceObjectUrl)URL.revokeObjectURL(referenceObjectUrl);
 referenceObjectUrl=null;$("reference-image").removeAttribute("src");
 referencePreview.hidden=true;$("upload-placeholder").hidden=false;upload.classList.remove("has-image");
}
function setReference(file){
 if(!file)return;
 if(!["image/png","image/jpeg","image/webp"].includes(file.type)){showNotice("Choose a PNG, JPEG or WebP image.");return;}
 if(file.size>16*1024*1024){showNotice("Reference image must be 16 MB or smaller.");return;}
 clearReference();referenceFile=file;referenceObjectUrl=URL.createObjectURL(file);
 $("reference-image").src=referenceObjectUrl;referencePreview.hidden=false;
 $("upload-placeholder").hidden=true;upload.classList.add("has-image");$("notice").hidden=true;
}
function showNotice(message){$("notice").textContent=message;$("notice").hidden=false;}
upload.addEventListener("click",e=>{if(e.target===fileInput||e.target.closest("#remove-reference"))return;fileInput.click();});
upload.addEventListener("keydown",e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();fileInput.click();}});
fileInput.addEventListener("change",()=>setReference(fileInput.files[0]));
for(const eventName of ["dragenter","dragover"]){upload.addEventListener(eventName,e=>{e.preventDefault();upload.classList.add("drag-over");});}
for(const eventName of ["dragleave","drop"]){upload.addEventListener(eventName,e=>{e.preventDefault();upload.classList.remove("drag-over");});}
upload.addEventListener("drop",e=>setReference(e.dataTransfer.files[0]));
$("remove-reference").addEventListener("click",e=>{e.stopPropagation();clearReference();});
async function fileAsBase64(file){return await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(String(reader.result).split(",",2)[1]);reader.onerror=()=>reject(new Error("Could not read the reference image."));reader.readAsDataURL(file);});}

prompt.addEventListener("input",()=>$("count").textContent=prompt.value.length+" / 10000");

const SETTINGS_STORAGE_KEY="lite-video:settings:v1";
const persistedInputs=["prompt","width","height","frames","steps","seed","lora-strength"];
function saveUiSettings(){
 try{
  const settings={};
  for(const id of persistedInputs)settings[id]=$(id).value;
  settings["lora-enabled"]=loraEnabled.checked;
  settings.lora_paths=Array.from(loraSelect.selectedOptions,option=>option.value);
  localStorage.setItem(SETTINGS_STORAGE_KEY,JSON.stringify(settings));
 }catch(_error){}
}
function restoreUiSettings(){
 try{
  const raw=localStorage.getItem(SETTINGS_STORAGE_KEY);
  if(!raw)return;
  const settings=JSON.parse(raw);
  if(!settings||typeof settings!=="object"||Array.isArray(settings))return;
  for(const id of persistedInputs)if(typeof settings[id]==="string")$(id).value=settings[id];
  if(typeof settings["lora-enabled"]==="boolean")loraEnabled.checked=settings["lora-enabled"];
  if(Array.isArray(settings.lora_paths)){for(const option of loraSelect.options)option.selected=settings.lora_paths.includes(option.value);}
  syncLoraControls();
 }catch(_error){}
}
restoreUiSettings();
$("count").textContent=prompt.value.length+" / 10000";
for(const id of persistedInputs){
 $(id).addEventListener("input",saveUiSettings);
 $(id).addEventListener("change",saveUiSettings);
}
loraEnabled.addEventListener("change",saveUiSettings);

function renderVideoMeta(width,height,duration,seed){
 $("meta").textContent=Number(width)+" × "+Number(height)+" · "+Number(duration).toFixed(2)+" sec · video + audio";
 if(seed===undefined||seed===null)return;
 $("meta").append(document.createTextNode(" · "));
 const seedButton=document.createElement("button");
 seedButton.type="button";seedButton.className="seed-copy";seedButton.textContent="SEED "+String(seed);
 seedButton.title="Click to copy seed";
 seedButton.addEventListener("click",async()=>{
  try{
   await navigator.clipboard.writeText(String(seed));
   seedButton.textContent="COPIED ✓";
   setTimeout(()=>{seedButton.textContent="SEED "+String(seed);},1400);
  }catch(_error){seedButton.textContent="COPY UNAVAILABLE";}
 });
 $("meta").append(seedButton);
}
preview.addEventListener("loadedmetadata",()=>{$("empty").hidden=true;$("output-state").textContent="COMPLETE";});

form.addEventListener("submit",async e=>{
 e.preventDefault();$("notice").hidden=true;
 const width=Number($("width").value),height=Number($("height").value),frames=Number($("frames").value),steps=Number($("steps").value),seed=Number($("seed").value);
 const loraStrengthValue=Number(loraStrength.value);
 if(!prompt.value.trim()||!Number.isInteger(width)||!Number.isInteger(height)||width<=0||height<=0||!Number.isInteger(frames)||frames<9||frames>481||(frames-9)%8!==0||!Number.isInteger(steps)||steps<=0||!Number.isSafeInteger(seed)||seed < -1||width%32||height%32||(loraEnabled.checked&&!Number.isFinite(loraStrengthValue))){$("notice").textContent="Enter a prompt, valid dimensions (multiples of 32), and a frame count of 9, 17, 25, …, 481 and a positive whole-number step count. Seed must be -1 or a non-negative whole number.";$("notice").hidden=false;return;}
 $("generate").disabled=true;$("generate").textContent="GENERATING…";$("cancel").hidden=false;$("cancel").disabled=true;$("cancel").textContent="GENERATING…";$("output-state").textContent="GENERATING";$("state").textContent="GENERATING";setProgress(0.00,"Starting generation");startedAt=Date.now();currentProgress=0.00;updateTimer();clockHandle=setInterval(updateTimer,500);
 try{const selectedLoras=Array.from(loraSelect.selectedOptions,option=>option.value);if(loraEnabled.checked&&!selectedLoras.length){showNotice("Select at least one LoRA adapter.");$("generate").disabled=false;$("generate").textContent="▶ GENERATE VIDEO";return;}const payload={prompt:prompt.value.trim(),width,height,frames,steps,seed,lora_enabled:loraEnabled.checked,lora_paths:selectedLoras,lora_strength:loraEnabled.checked?loraStrengthValue:1.0};if(referenceFile){payload.image_base64=await fileAsBase64(referenceFile);}const r=await fetch("/api/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});const data=await r.json();if(!r.ok)throw new Error(data.error||"Could not start generation.");activeJob=data.job_id;$("cancel").disabled=false;$("cancel").textContent="CANCEL GENERATION";poll();}
 catch(err){fail(err.message);}
});
async function poll(){if(!activeJob)return;try{const r=await fetch("/api/jobs/"+activeJob);const j=await r.json();setProgress(j.progress||0,j.stage||"Generating");if(j.status==="complete"){$("cancel").disabled=true;$("cancel").textContent="CANCEL GENERATION";window.completedSeed=j.seed;preview.src=j.video_url;$("download").href=j.video_url+"/download";renderVideoMeta(j.width,j.height,j.duration,j.seed);$("download").hidden=false;$("state").textContent="COMPLETE";$("output-state").textContent="COMPLETE";$("generate").disabled=false;$("generate").innerHTML="<span>↻</span> GENERATE ANOTHER";clearInterval(clockHandle);currentProgress=1;updateTimer();activeJob=null;return;}if(j.status==="error"){fail(j.error||"Generation failed.");return;}if(j.status==="cancelled"){fail("Generation cancelled.");return;}pollHandle=setTimeout(poll,1000);}catch(err){fail(err.message);}}
function fail(message){$("cancel").disabled=true;$("cancel").textContent="CANCEL GENERATION";clearTimeout(pollHandle);clearInterval(clockHandle);$("notice").textContent=message;$("notice").hidden=false;$("state").textContent="ERROR";$("output-state").textContent="ERROR";$("stage").textContent="Generation failed";$("generate").disabled=false;$("generate").innerHTML="<span>↻</span> TRY AGAIN";activeJob=null;}

$("cancel").addEventListener("click",async()=>{if(!activeJob)return;const job=activeJob;$("cancel").disabled=true;$("cancel").textContent="CANCELLING…";try{const r=await fetch("/api/jobs/"+job+"/cancel",{method:"POST"});const data=await r.json();if(!r.ok)throw new Error(data.error||"Could not cancel generation.");clearTimeout(pollHandle);clearInterval(clockHandle);activeJob=null;$("cancel").disabled=true;$("cancel").textContent="CANCEL GENERATION";$("state").textContent="CANCELLED";$("output-state").textContent="CANCELLED";$("stage").textContent="Generation cancelled";$("generate").disabled=false;$("generate").innerHTML="<span>↻</span> GENERATE VIDEO";}catch(err){$("cancel").disabled=false;$("cancel").textContent="CANCEL GENERATION";$("notice").textContent=err.message;$("notice").hidden=false;}});
