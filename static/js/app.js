(() => {
  const form = document.getElementById("generation-form");
  const fileInput = document.getElementById("source-image");
  const uploadZone = document.getElementById("upload-zone");
  const uploadEmpty = document.getElementById("upload-empty");
  const uploadSelected = document.getElementById("upload-selected");
  const imageThumb = document.getElementById("image-thumb");
  const imageName = document.getElementById("image-name");
  const generateButton = document.getElementById("generate-button");
  const cancelButton = document.getElementById("cancel-button");
  const formError = document.getElementById("form-error");
  const progressFill = document.getElementById("progress-fill");
  const progressValue = document.getElementById("progress-value");
  const progressDetail = document.getElementById("progress-detail");
  const stageLabel = document.getElementById("stage-label");
  const elapsedValue = document.getElementById("elapsed-value");
  const etaValue = document.getElementById("eta-value");
  const etaCaption = document.getElementById("eta-caption");
  const statusPill = document.getElementById("status-pill");
  const statusText = statusPill.querySelector("span");
  const activityState = document.getElementById("activity-state");
  const activityMessage = document.getElementById("activity-message");
  const activityMarker = document.getElementById("activity-marker");
  const activityTime = document.getElementById("activity-time");
  const actualSeed = document.getElementById("actual-seed");
  const emptyPreview = document.getElementById("empty-preview");
  const resultVideo = document.getElementById("result-video");
  const videoTag = document.getElementById("video-corner-tag");
  const downloadLink = document.getElementById("download-link");

  let selectedImage = null;
  let imageObjectUrl = null;
  let activeJobId = null;
  let pollHandle = null;
  let elapsedHandle = null;
  let jobStartedAt = null;
  let lastElapsed = 0;

  const formatTime = (seconds) => {
    if (!Number.isFinite(seconds) || seconds < 0) return "00:00:00";
    const value = Math.floor(seconds);
    const hours = Math.floor(value / 3600);
    const minutes = Math.floor((value % 3600) / 60);
    const secs = value % 60;
    return [hours, minutes, secs].map((part) => String(part).padStart(2, "0")).join(":");
  };

  const setStatus = (state, label) => {
    statusPill.className = "status-pill" + (state ? " " + state : "");
    statusText.textContent = label;
  };

  const setProgress = (value, detail) => {
    const safe = Math.max(0, Math.min(100, Number(value) || 0));
    progressFill.style.width = safe + "%";
    progressValue.textContent = Math.round(safe) + "%";
    progressDetail.textContent = detail || "—";
  };

  const setActivity = (state, message, timeText) => {
    activityState.textContent = state;
    activityMessage.textContent = message;
    activityTime.textContent = timeText || "—";
    activityMarker.className = "activity-marker" +
      (state === "Generating" ? " active" : state === "Complete" ? " done" : "");
  };

  const showError = (message) => {
    formError.textContent = message;
    formError.hidden = false;
  };

  const clearImage = () => {
    selectedImage = null;
    fileInput.value = "";
    if (imageObjectUrl) URL.revokeObjectURL(imageObjectUrl);
    imageObjectUrl = null;
    imageThumb.removeAttribute("src");
    uploadSelected.hidden = true;
    uploadEmpty.hidden = false;
  };

  const selectImage = (file) => {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      showError("Choose a valid image file.");
      return;
    }
    formError.hidden = true;
    selectedImage = file;
    if (imageObjectUrl) URL.revokeObjectURL(imageObjectUrl);
    imageObjectUrl = URL.createObjectURL(file);
    imageThumb.src = imageObjectUrl;
    imageName.textContent = file.name;
    uploadEmpty.hidden = true;
    uploadSelected.hidden = false;
  };

  document.getElementById("browse-image").addEventListener("click", (event) => {
    event.stopPropagation();
    fileInput.click();
  });
  uploadZone.addEventListener("click", (event) => {
    if (event.target.closest("button")) return;
    if (!selectedImage) fileInput.click();
  });
  uploadZone.addEventListener("keydown", (event) => {
    if ((event.key === "Enter" || event.key === " ") && !selectedImage) {
      event.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => selectImage(fileInput.files[0]));
  document.getElementById("remove-image").addEventListener("click", (event) => {
    event.stopPropagation();
    clearImage();
  });
  uploadZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    uploadZone.classList.add("dragover");
  });
  uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("dragover"));
  uploadZone.addEventListener("drop", (event) => {
    event.preventDefault();
    uploadZone.classList.remove("dragover");
    const file = event.dataTransfer.files && event.dataTransfer.files[0];
    selectImage(file);
  });
  document.getElementById("random-seed").addEventListener("click", () => {
    document.getElementById("seed").value = "-1";
  });

  const renderJob = (job) => {
    if (job.status === "queued" || job.status === "running" || job.status === "cancelling") {
      setStatus("running", job.status === "queued" ? "QUEUED" : "GENERATING");
      generateButton.disabled = true;
      cancelButton.disabled = job.status === "cancelling";
      cancelButton.textContent = job.status === "cancelling" ? "Cancelling…" : "Cancel generation";
      generateButton.querySelector("span:nth-child(2)").textContent = "Generating…";
      const stage = String(job.stage || "working").replaceAll("_", " ");
      stageLabel.textContent = job.status === "cancelling" ? "Cancelling after current operation" : stage.charAt(0).toUpperCase() + stage.slice(1);
      const pairDetail = job.total_pairs
        ? job.completed_pairs + " / " + job.total_pairs + " block-step pairs"
        : "Preparing generation";
      setProgress(job.progress || 0, pairDetail);
      const eta = job.eta_seconds;
      if (eta !== null && eta !== undefined && Number.isFinite(Number(eta))) {
        etaValue.textContent = formatTime(Number(eta));
        etaCaption.textContent = "Based on current sampling speed";
      } else {
        etaValue.textContent = stage.includes("decod") || stage.includes("mux") ? "Finishing…" : "Calculating…";
        etaCaption.textContent = "Updating from live progress";
      }
      elapsedValue.textContent = formatTime(job.elapsed_seconds || 0);
      setActivity("Generating", stageLabel.textContent + " in progress", formatTime(job.elapsed_seconds || 0));
      return;
    }

    generateButton.disabled = false;
    cancelButton.disabled = true;
    generateButton.querySelector("span:nth-child(2)").textContent = "Generate video";
    if (job.status === "completed") {
      setStatus("completed", "COMPLETE");
      setProgress(0, "Completed");
      stageLabel.textContent = "Generation complete";
      etaValue.textContent = "Completed";
      etaCaption.textContent = "Your video is ready";
      elapsedValue.textContent = formatTime(job.elapsed_seconds || lastElapsed);
      actualSeed.textContent = String(job.actual_seed);
      if (job.output_url) {
        emptyPreview.hidden = true;
        resultVideo.hidden = false;
        resultVideo.src = job.output_url + "?v=" + Date.now();
        resultVideo.load();
        videoTag.hidden = false;
        downloadLink.href = job.download_url;
        downloadLink.hidden = false;
      }
      setActivity("Complete", "Video and audio exported successfully.", formatTime(job.elapsed_seconds || lastElapsed));
    } else if (job.status === "cancelled") {
      setStatus("error", "CANCELLED");
      setProgress(0, "Cancelled");
      stageLabel.textContent = "Generation cancelled";
      etaValue.textContent = "Cancelled";
      etaCaption.textContent = "Generation stopped";
      elapsedValue.textContent = formatTime(job.elapsed_seconds || lastElapsed);
      setActivity("Cancelled", "Generation was cancelled.", formatTime(job.elapsed_seconds || lastElapsed));
    } else if (job.status === "error") {
      setStatus("error", "FAILED");
      etaValue.textContent = "—";
      etaCaption.textContent = "Generation did not finish";
      stageLabel.textContent = "Generation failed";
      setActivity("Failed", job.error || "An unexpected error occurred.", formatTime(job.elapsed_seconds || lastElapsed));
      showError(job.error || "Generation failed. Check the server console for details.");
    }
    stopPolling();
  };

  const stopPolling = () => {
    if (pollHandle) window.clearInterval(pollHandle);
    if (elapsedHandle) window.clearInterval(elapsedHandle);
    pollHandle = null;
    elapsedHandle = null;
  };

  const pollJob = async () => {
    if (!activeJobId) return;
    try {
      const response = await fetch("/api/jobs/" + encodeURIComponent(activeJobId), { cache: "no-store" });
      const job = await response.json();
      if (!response.ok) throw new Error(job.error || "Unable to read job status.");
      lastElapsed = Number(job.elapsed_seconds || lastElapsed);
      renderJob(job);
    } catch (error) {
      stopPolling();
      generateButton.disabled = false;
      cancelButton.disabled = true;
      generateButton.querySelector("span:nth-child(2)").textContent = "Generate video";
      setStatus("error", "CONNECTION LOST");
      showError(error.message);
    }
  };

  cancelButton.addEventListener("click", async () => {
    if (!activeJobId || cancelButton.disabled) return;
    cancelButton.disabled = true;
    cancelButton.textContent = "Cancelling…";
    stageLabel.textContent = "Cancelling after current operation";
    setActivity("Cancelling", "Waiting for the current pipeline operation to finish…", elapsedValue.textContent);
    try {
      const response = await fetch("/api/jobs/" + encodeURIComponent(activeJobId) + "/cancel", { method: "POST" });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Could not cancel generation.");
      await pollJob();
    } catch (error) {
      cancelButton.disabled = false;
      cancelButton.textContent = "Cancel generation";
      showError(error.message);
    }
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    formError.hidden = true;
    stopPolling();

    const data = new FormData(form);
    data.delete("source_image");
    if (selectedImage) data.append("source_image", selectedImage, selectedImage.name);

    activeJobId = null;
    lastElapsed = 0;
    jobStartedAt = Date.now();
    elapsedValue.textContent = "00:00:00";
    etaValue.textContent = "Calculating…";
    etaCaption.textContent = "Waiting for live sampling progress";
    actualSeed.textContent = "—";
    setProgress(0, "0 / 100");
    stageLabel.textContent = "Submitting generation";
    setStatus("running", "SUBMITTING");
    setActivity("Generating", "Starting the Sulphur 2 pipeline…", "00:00:00");
    emptyPreview.hidden = false;
    resultVideo.pause();
    resultVideo.removeAttribute("src");
    resultVideo.load();
    resultVideo.hidden = true;
    videoTag.hidden = true;
    downloadLink.hidden = true;
    generateButton.disabled = true;
    cancelButton.disabled = true;
    generateButton.querySelector("span:nth-child(2)").textContent = "Starting…";

    try {
      const response = await fetch("/api/generate", { method: "POST", body: data });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Could not start generation.");
      activeJobId = result.job_id;
      actualSeed.textContent = String(result.seed);
      stageLabel.textContent = "Queued for generation";
      generateButton.querySelector("span:nth-child(2)").textContent = "Generating…";
      pollHandle = window.setInterval(pollJob, 1000);
      elapsedHandle = window.setInterval(() => {
        if (jobStartedAt !== null && activeJobId) {
          elapsedValue.textContent = formatTime((Date.now() - jobStartedAt) / 1000);
        }
      }, 1000);
      await pollJob();
    } catch (error) {
      generateButton.disabled = false;
      generateButton.querySelector("span:nth-child(2)").textContent = "Generate video";
      setStatus("error", "ERROR");
      setActivity("Failed", error.message, "—");
      showError(error.message);
    }
  });

  window.addEventListener("beforeunload", stopPolling);
})();
