const form=document.getElementById("run-form");
const promptInput=document.getElementById("prompt");
const stepInput=document.getElementById("steps");
const runButton=document.getElementById("run-button");
const cancelButton=document.getElementById("cancel-button");
const promptCount=document.getElementById("prompt-count");
const progressFill=document.getElementById("progress-fill");
const progressPercent=document.getElementById("progress-percent");
const stageName=document.getElementById("stage-name");
const statePill=document.getElementById("state-pill");
const activityLog=document.getElementById("activity-log");
const resultTitle=document.getElementById("result-title");
const resultDetail=document.getElementById("result-detail");
let pollHandle=null;
let lastPair=-1;
let startedAt=0;

function elapsed(seconds){const n=Math.max(0,Math.floor(seconds));return String(Math.floor(n/60)).padStart(2,"0")+":"+String(n%60).padStart(2,"0")}
function updateCount(){promptCount.textContent=promptInput.value.length+" / 2000"}
function logLine(message,meta=""){if(activityLog.querySelector(".log-empty"))activityLog.innerHTML="";const row=document.createElement("div");row.className="log-line";const time=document.createElement("span");time.className="log-time";time.textContent=new Date().toLocaleTimeString([],{hour:"2-digit",minute:"2-digit",second:"2-digit"});const msg=document.createElement("span");msg.className="log-message";msg.textContent=message;const extra=document.createElement("span");extra.className="log-meta";extra.textContent=meta;row.append(time,msg,extra);activityLog.append(row);while(activityLog.children.length>18)activityLog.firstElementChild.remove();activityLog.scrollTop=activityLog.scrollHeight}
function setState(status,message){statePill.className="live-pill"+(["starting","conditioning","sampling"].includes(status)?" active":["error"].includes(status)?" error":"");statePill.innerHTML="<i></i> "+status.replaceAll("_"," ").toUpperCase();stageName.textContent=message||status}
function renderTask(data){if(!data||data.status==="idle")return;const active=!!data.running;runButton.disabled=active;cancelButton.disabled=!active;promptInput.disabled=active;stepInput.disabled=active;setState(data.status,data.message);if(data.started_at)startedAt=data.started_at;
if(data.progress){const p=data.progress;const done=Number(p.completed_pairs||0),total=Number(p.total_pairs||0);const percent=total?Math.min(100,done/total*100):0;progressFill.style.width=percent+"%";progressPercent.textContent=Math.round(percent)+"%";document.getElementById("pair-count").textContent=done+" / "+total+" block-step pairs";document.getElementById("step-count").textContent="STEP "+(p.step||"—")+" / "+(p.steps||data.steps||"—");document.getElementById("progress-label").textContent=active?"TRANSFORMER BLOCK STREAMING":"SAMPLER FINISHED";
if(done!==lastPair){lastPair=done;logLine("Step "+(p.step||"?")+" · block "+(p.last_block??"?")+" completed",done+" / "+total)}}
if(data.status==="complete"){progressFill.style.width="100%";progressPercent.textContent="100%";document.getElementById("progress-label").textContent="LATENTS VERIFIED";const r=data.result||{};resultTitle.textContent="Sampler diagnostic passed";resultDetail.textContent=(r.block_step_pairs_completed||0)+" block-step pairs · finite video and audio latents · "+(r.elapsed_seconds||0)+" sec";logLine("Final latent tensors verified; transformer stage released","PASS")}
else if(data.status==="error"){resultTitle.textContent="Run failed";resultDetail.textContent=(data.result&& (data.result.error||data.result.detail||data.result.error_type))||"See the returned diagnostic result.";logLine("Diagnostic returned an error","FAILED")}
else if(data.status==="cancelled"){resultTitle.textContent="Run cancelled";resultDetail.textContent="The active diagnostic process was stopped.";logLine("Run cancelled","STOP")}
if(active&&startedAt){document.getElementById("elapsed").textContent=elapsed(Date.now()/1000-startedAt)}else if(data.finished_at&&data.started_at){document.getElementById("elapsed").textContent=elapsed(data.finished_at-data.started_at)}
document.getElementById("log-state").textContent=active?"PROCESS ACTIVE":"PROCESS CLOSED";
}
async function refresh(){try{const response=await fetch("/api/status");const data=await response.json();renderTask(data);if(!data.running&&pollHandle){clearInterval(pollHandle);pollHandle=null}}catch(e){setState("offline","Cannot reach local Flask server")}}
form.addEventListener("submit",async event=>{event.preventDefault();const prompt=promptInput.value.trim();if(!prompt){promptInput.focus();return}runButton.disabled=true;cancelButton.disabled=false;lastPair=-1;startedAt=Date.now()/1000;progressFill.style.width="0%";progressPercent.textContent="0%";document.getElementById("pair-count").textContent="0 / 0 block-step pairs";document.getElementById("step-count").textContent="STEP — / —";document.getElementById("progress-label").textContent="STARTING ENGINE";resultTitle.textContent="Run in progress";resultDetail.textContent="Waiting for isolated Gemma conditioning.";activityLog.innerHTML="";logLine("Starting "+stepInput.value+"-step run","QUEUED");setState("starting","Preparing local engine");try{const response=await fetch("/api/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({prompt,steps:Number(stepInput.value)})});const data=await response.json();if(!response.ok)throw new Error(data.error||"Unable to start run");if(!pollHandle)pollHandle=setInterval(refresh,900);await refresh()}catch(error){runButton.disabled=false;cancelButton.disabled=true;setState("error","Could not start run");logLine(error.message,"ERROR")}});
cancelButton.addEventListener("click",async()=>{cancelButton.disabled=true;try{await fetch("/api/cancel",{method:"POST"});logLine("Cancellation requested","STOPPING")}catch(e){logLine("Could not send cancellation request","ERROR")}});
promptInput.addEventListener("input",updateCount);
updateCount();refresh();setInterval(()=>{if(!runButton.disabled&&startedAt===0)return;if(runButton.disabled)refresh()},1200);
