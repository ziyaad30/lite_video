const form=document.getElementById("run-form");
const promptInput=document.getElementById("prompt");
const runButton=document.getElementById("run-button");
const preview=document.getElementById("video-preview");
const emptyPreview=document.getElementById("preview-empty");
const promptCount=document.getElementById("prompt-count");
const duration=document.getElementById("duration");

function updateDuration(){
  const frames=Number(document.getElementById("frames").value);
  const fps=Number(document.getElementById("fps").value);
  duration.textContent=frames>0&&fps>0?(frames/fps).toFixed(2)+" sec":"—";
}
function updatePromptCount(){promptCount.textContent=promptInput.value.length+" / 10000";}
for(const id of ["frames","fps"]) document.getElementById(id).addEventListener("input",updateDuration);
promptInput.addEventListener("input",updatePromptCount);
preview.addEventListener("loadedmetadata",()=>{
  emptyPreview.hidden=true;
  document.getElementById("output-state").textContent="READY";
  document.getElementById("video-meta").textContent=preview.videoWidth+" × "+preview.videoHeight+" · "+preview.duration.toFixed(2)+" sec";
});
preview.addEventListener("error",()=>{
  document.getElementById("output-state").textContent="PREVIEW ERROR";
});
form.addEventListener("submit",async event=>{
  event.preventDefault();
  const payload={
    prompt:promptInput.value.trim(),
    width:Number(document.getElementById("width").value),
    height:Number(document.getElementById("height").value),
    frames:Number(document.getElementById("frames").value),
    fps:Number(document.getElementById("fps").value),
    steps:Number(document.getElementById("steps").value),
    seed:Number(document.getElementById("seed").value)
  };
  try{
    const response=await fetch("/api/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
    const result=await response.json();
    if(!response.ok) throw new Error(result.error||"Generation could not start.");
  }catch(error){
    document.getElementById("engine-notice").textContent=error.message;
  }
});
updateDuration();
updatePromptCount();
