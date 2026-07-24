const elements = {
  systemStatus: document.querySelector("#systemStatus"),
  sourceTab: document.querySelector("#sourceTab"),
  resultTab: document.querySelector("#resultTab"),
  detectorState: document.querySelector("#detectorState"),
  downloadResult: document.querySelector("#downloadResult"),
  videoStage: document.querySelector("#videoStage"),
  videoPlayer: document.querySelector("#videoPlayer"),
  emptyState: document.querySelector("#emptyState"),
  processingOverlay: document.querySelector("#processingOverlay"),
  overlayTitle: document.querySelector("#overlayTitle"),
  overlayDetail: document.querySelector("#overlayDetail"),
  resolutionMetric: document.querySelector("#resolutionMetric"),
  durationMetric: document.querySelector("#durationMetric"),
  eventsMetric: document.querySelector("#eventsMetric"),
  confidenceMetric: document.querySelector("#confidenceMetric"),
  speedMetric: document.querySelector("#speedMetric"),
  fileInput: document.querySelector("#fileInput"),
  dropZone: document.querySelector("#dropZone"),
  fileSummary: document.querySelector("#fileSummary"),
  fileName: document.querySelector("#fileName"),
  fileSize: document.querySelector("#fileSize"),
  removeFile: document.querySelector("#removeFile"),
  runtimeMode: document.querySelector("#runtimeMode"),
  progressMessage: document.querySelector("#progressMessage"),
  progressPercent: document.querySelector("#progressPercent"),
  progressTrack: document.querySelector("#progressTrack"),
  progressBar: document.querySelector("#progressBar"),
  startButton: document.querySelector("#startButton"),
  cancelButton: document.querySelector("#cancelButton"),
  newButton: document.querySelector("#newButton"),
  eventsList: document.querySelector("#eventsList"),
  eventSummary: document.querySelector("#eventSummary"),
  toast: document.querySelector("#toast"),
  toastMessage: document.querySelector("#toastMessage"),
};

const pipelineSteps = [...document.querySelectorAll(".pipeline-step")];
const state = {
  file: null,
  localUrl: null,
  resultUrl: null,
  jobId: null,
  pollTimer: null,
  running: false,
  activeView: "source",
};

const STAGE_ORDER = {
  queued: 0,
  uploading: 0,
  initializing: 0,
  screening: 1,
  candidate_review: 2,
  finalizing: 3,
  completed: 4,
};

const STAGE_MESSAGES = {
  queued: "等待分析资源",
  initializing: "正在初始化检测后端",
  screening: "CPU 行为初筛运行中",
  candidate_review: "正在复检候选事件",
  finalizing: "正在生成检测结果",
  completed: "分析完成",
  failed: "分析失败",
  cancelled: "任务已停止",
};

function refreshIcons() {
  if (window.lucide) {
    window.lucide.createIcons({ attrs: { "stroke-width": 1.8 } });
  }
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / 1024 ** index).toFixed(index === 0 ? 0 : 1)} ${units[index]}`;
}

function formatDuration(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  const rounded = Math.max(0, Math.round(seconds));
  const minutes = Math.floor(rounded / 60);
  const rest = rounded % 60;
  return `${String(minutes).padStart(2, "0")}:${String(rest).padStart(2, "0")}`;
}

function showToast(message) {
  elements.toastMessage.textContent = message;
  elements.toast.classList.remove("hidden");
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => elements.toast.classList.add("hidden"), 4200);
}

function setProgress(value, message) {
  const safe = Math.max(0, Math.min(100, Number(value) || 0));
  elements.progressBar.style.width = `${safe}%`;
  elements.progressPercent.textContent = `${Math.round(safe)}%`;
  elements.progressTrack.setAttribute("aria-valuenow", String(Math.round(safe)));
  elements.progressMessage.textContent = message || "处理中";
}

function setDetectorState(value) {
  const normalized = String(value || "NORMAL").toUpperCase();
  elements.detectorState.textContent = normalized;
  elements.detectorState.className = `state-chip ${normalized.toLowerCase()}`;
}

function updatePipeline(stage, detectorState = "NORMAL") {
  const current = STAGE_ORDER[stage] ?? -1;
  pipelineSteps.forEach((step, index) => {
    step.classList.remove("active", "complete", "alert");
    if (current > index) step.classList.add("complete");
    if (current === index) step.classList.add("active");
  });
  if (["SUSPECTED", "PRE_ALARM", "CONFIRMED"].includes(detectorState)) {
    const review = pipelineSteps[2];
    review.classList.add(detectorState === "CONFIRMED" ? "alert" : "active");
  }
  if (stage === "completed") {
    pipelineSteps.forEach((step) => step.classList.add("complete"));
  }
}

function setVideoSource(url, view) {
  if (!url) return;
  elements.videoPlayer.pause();
  elements.videoPlayer.src = url;
  elements.videoPlayer.load();
  elements.videoStage.classList.add("has-video");
  elements.emptyState.classList.add("hidden");
  state.activeView = view;
  elements.sourceTab.classList.toggle("active", view === "source");
  elements.resultTab.classList.toggle("active", view === "result");
  elements.sourceTab.setAttribute("aria-selected", String(view === "source"));
  elements.resultTab.setAttribute("aria-selected", String(view === "result"));
}

function selectFile(file) {
  if (!file) return;
  const extension = file.name.split(".").pop()?.toLowerCase();
  if (!["mp4", "mov", "avi", "mkv", "webm", "m4v"].includes(extension)) {
    showToast("请选择受支持的视频文件");
    return;
  }
  if (file.size > 500 * 1024 * 1024) {
    showToast("视频大小不能超过 500MB");
    return;
  }
  if (state.localUrl) URL.revokeObjectURL(state.localUrl);
  state.file = file;
  state.localUrl = URL.createObjectURL(file);
  state.resultUrl = null;
  elements.fileName.textContent = file.name;
  elements.fileSize.textContent = formatBytes(file.size);
  elements.dropZone.classList.add("hidden");
  elements.fileSummary.classList.remove("hidden");
  elements.removeFile.classList.remove("hidden");
  elements.startButton.disabled = false;
  elements.resultTab.disabled = true;
  elements.downloadResult.classList.add("hidden");
  setVideoSource(state.localUrl, "source");
  setProgress(0, "等待开始");
  updatePipeline("queued");
  setDetectorState("NORMAL");

  elements.videoPlayer.addEventListener(
    "loadedmetadata",
    () => {
      elements.resolutionMetric.textContent = `${elements.videoPlayer.videoWidth}×${elements.videoPlayer.videoHeight}`;
      elements.durationMetric.textContent = formatDuration(elements.videoPlayer.duration);
    },
    { once: true }
  );
}

async function resetWorkspace(deleteJob = true) {
  window.clearTimeout(state.pollTimer);
  if (deleteJob && state.jobId) {
    try {
      await fetch(`/api/jobs/${state.jobId}`, { method: "DELETE" });
    } catch (_) {
      // The UI can reset even if server-side cleanup is still pending.
    }
  }
  if (state.localUrl) URL.revokeObjectURL(state.localUrl);
  state.file = null;
  state.localUrl = null;
  state.resultUrl = null;
  state.jobId = null;
  state.running = false;
  elements.fileInput.value = "";
  elements.videoPlayer.removeAttribute("src");
  elements.videoPlayer.load();
  elements.videoStage.classList.remove("has-video");
  elements.emptyState.classList.remove("hidden");
  elements.processingOverlay.classList.add("hidden");
  elements.dropZone.classList.remove("hidden");
  elements.fileSummary.classList.add("hidden");
  elements.removeFile.classList.add("hidden");
  elements.startButton.classList.remove("hidden");
  elements.startButton.disabled = true;
  elements.cancelButton.classList.add("hidden");
  elements.newButton.classList.add("hidden");
  elements.resultTab.disabled = true;
  elements.downloadResult.classList.add("hidden");
  elements.runtimeMode.textContent = "待运行";
  elements.resolutionMetric.textContent = "—";
  elements.durationMetric.textContent = "—";
  elements.eventsMetric.textContent = "—";
  elements.confidenceMetric.textContent = "—";
  elements.speedMetric.textContent = "—";
  elements.eventSummary.textContent = "尚无检测结果";
  elements.eventsList.innerHTML = `
    <div class="events-empty">
      <i data-lucide="activity" aria-hidden="true"></i>
      <span>完成视频检测后，候选事件会显示在这里</span>
    </div>`;
  setProgress(0, "等待开始");
  setDetectorState("NORMAL");
  updatePipeline("queued");
  refreshIcons();
}

function startUpload() {
  if (!state.file || state.running) return;
  state.running = true;
  elements.startButton.classList.add("hidden");
  elements.cancelButton.classList.remove("hidden");
  elements.removeFile.classList.add("hidden");
  elements.processingOverlay.classList.remove("hidden");
  elements.overlayTitle.textContent = "正在上传视频";
  elements.overlayDetail.textContent = "准备端侧分析任务";
  updatePipeline("uploading");

  const data = new FormData();
  data.append("file", state.file);
  const request = new XMLHttpRequest();
  request.open("POST", "/api/jobs");
  request.upload.addEventListener("progress", (event) => {
    if (event.lengthComputable) {
      const uploadProgress = Math.min(4, (event.loaded / event.total) * 4);
      setProgress(uploadProgress, "正在上传视频");
    }
  });
  request.addEventListener("load", () => {
    let payload = {};
    try {
      payload = JSON.parse(request.responseText);
    } catch (_) {
      payload = {};
    }
    if (request.status < 200 || request.status >= 300) {
      finishWithError(payload.detail || "视频上传失败");
      return;
    }
    state.jobId = payload.id;
    setProgress(payload.progress || 5, payload.message);
    pollJob();
  });
  request.addEventListener("error", () => finishWithError("无法连接检测服务"));
  request.send(data);
}

async function pollJob() {
  if (!state.jobId) return;
  try {
    const response = await fetch(`/api/jobs/${state.jobId}`, { cache: "no-store" });
    if (!response.ok) throw new Error("读取任务状态失败");
    const job = await response.json();
    applyJob(job);
    if (["completed", "failed", "cancelled"].includes(job.status)) return;
    state.pollTimer = window.setTimeout(pollJob, 650);
  } catch (error) {
    finishWithError(error.message || "任务状态读取失败");
  }
}

function applyJob(job) {
  const localizedMessage = STAGE_MESSAGES[job.stage] || job.message;
  setProgress(job.progress, localizedMessage);
  setDetectorState(job.detector_state);
  updatePipeline(job.stage, job.detector_state);
  elements.overlayTitle.textContent =
    job.detector_state === "CONFIRMED" ? "检测到跌倒事件" : "正在分析视频";
  elements.overlayDetail.textContent = localizedMessage;

  if (job.runtime?.pose_backend || job.runtime?.review_backend) {
    elements.runtimeMode.textContent = `${job.runtime.pose_backend || "CPU"} · ${job.runtime.review_backend || "Review"}`;
  } else if (job.status === "processing") {
    elements.runtimeMode.textContent = "CPU-NPU 级联";
  }

  if (job.status === "completed") {
    state.running = false;
    state.resultUrl = `${job.result_url}?v=${Date.now()}`;
    elements.processingOverlay.classList.add("hidden");
    elements.cancelButton.classList.add("hidden");
    elements.newButton.classList.remove("hidden");
    elements.resultTab.disabled = false;
    elements.downloadResult.href = job.result_url;
    elements.downloadResult.classList.remove("hidden");
    elements.resolutionMetric.textContent = `${job.source.width}×${job.source.height}`;
    elements.durationMetric.textContent = formatDuration(job.source.duration_s);
    elements.eventsMetric.textContent = String(job.summary.confirmed_falls);
    elements.confidenceMetric.textContent = `${Math.round((job.summary.max_confidence || 0) * 100)}%`;
    elements.speedMetric.textContent = job.summary.realtime_factor
      ? `${job.summary.realtime_factor}×`
      : "—";
    renderEvents(job.events || []);
    setVideoSource(state.resultUrl, "result");
    elements.runtimeMode.textContent = `${shortBackend(job.runtime.pose_backend)} · ${shortBackend(job.runtime.review_backend)}`;
    return;
  }

  if (job.status === "failed") {
    finishWithError(job.error || job.message || "视频分析失败");
  } else if (job.status === "cancelled") {
    state.running = false;
    resetWorkspace(false);
    showToast("检测任务已停止");
  }
}

function shortBackend(value) {
  const labels = {
    MotionBoxPoseBackend: "运动框姿态",
    HybridPoseBackend: "MediaPipe 姿态",
    MediaPipePoseBackend: "MediaPipe 姿态",
    HeuristicReviewBackend: "启发式复检",
    OpenCvOnnxReviewBackend: "ONNX 复检",
    VitisAiNpuReviewBackend: "AMD NPU 复检",
    VitisAIExecutionProvider: "AMD NPU 复检",
    OpenVINOExecutionProvider: "Intel NPU 复检",
    CANNExecutionProvider: "昇腾 NPU 复检",
    QNNExecutionProvider: "Qualcomm NPU 复检",
  };
  return labels[value] || String(value || "未知后端");
}

function renderEvents(events) {
  const confirmed = events.filter((event) => event.final_state === "CONFIRMED");
  elements.eventSummary.textContent = confirmed.length
    ? `确认 ${confirmed.length} 个跌倒事件`
    : "未确认跌倒事件";
  if (!events.length) {
    elements.eventsList.innerHTML = `
      <div class="events-empty">
        <i data-lucide="shield-check" aria-hidden="true"></i>
        <span>本次视频未产生候选跌倒事件</span>
      </div>`;
    refreshIcons();
    return;
  }
  elements.eventsList.innerHTML = events
    .map((event, index) => {
      const confirmedEvent = event.final_state === "CONFIRMED";
      const confidence = Math.round((event.confidence || 0) * 100);
      return `
        <article class="event-row" data-event-time="${event.trigger_time_s}" title="定位到该事件">
          <div class="event-time">
            <strong>${formatDuration(event.trigger_time_s)}</strong>
            <span>事件 ${String(index + 1).padStart(2, "0")}</span>
          </div>
          <div class="event-title">
            <strong>${confirmedEvent ? "确认跌倒" : "候选已排除"}</strong>
            <span>${event.reviewed_frame_count}/${event.frame_count} 帧完成复检</span>
          </div>
          <span class="event-state ${confirmedEvent ? "confirmed" : "dismissed"}">
            ${confirmedEvent ? "CONFIRMED" : "DISMISSED"}
          </span>
          <div class="event-value">
            <strong>${confidence}%</strong>
            <span>事件置信度</span>
          </div>
          <a class="icon-button" href="${event.details_url}" target="_blank" title="查看事件 JSON" aria-label="查看事件 JSON">
            <i data-lucide="external-link"></i>
          </a>
        </article>`;
    })
    .join("");
  elements.eventsList.querySelectorAll(".event-row").forEach((row) => {
    row.addEventListener("click", (event) => {
      if (event.target.closest("a")) return;
      if (state.resultUrl) setVideoSource(state.resultUrl, "result");
      elements.videoPlayer.currentTime = Number(row.dataset.eventTime) || 0;
      elements.videoPlayer.play().catch(() => {});
      elements.videoStage.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  });
  refreshIcons();
}

function finishWithError(message) {
  window.clearTimeout(state.pollTimer);
  state.running = false;
  elements.processingOverlay.classList.add("hidden");
  elements.startButton.classList.remove("hidden");
  elements.startButton.disabled = !state.file;
  elements.cancelButton.classList.add("hidden");
  elements.removeFile.classList.toggle("hidden", !state.file);
  setProgress(0, "任务失败");
  updatePipeline("failed");
  showToast(message);
}

elements.fileInput.addEventListener("change", (event) => selectFile(event.target.files[0]));
elements.dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  elements.dropZone.classList.add("dragging");
});
elements.dropZone.addEventListener("dragleave", () => elements.dropZone.classList.remove("dragging"));
elements.dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  elements.dropZone.classList.remove("dragging");
  selectFile(event.dataTransfer.files[0]);
});
elements.startButton.addEventListener("click", startUpload);
elements.removeFile.addEventListener("click", () => resetWorkspace());
elements.cancelButton.addEventListener("click", () => resetWorkspace());
elements.newButton.addEventListener("click", () => resetWorkspace());
elements.sourceTab.addEventListener("click", () => setVideoSource(state.localUrl, "source"));
elements.resultTab.addEventListener("click", () => setVideoSource(state.resultUrl, "result"));

window.addEventListener("beforeunload", () => {
  if (state.localUrl) URL.revokeObjectURL(state.localUrl);
});

async function checkHealth() {
  try {
    const response = await fetch("/api/health", { cache: "no-store" });
    if (!response.ok) throw new Error();
  } catch (_) {
    elements.systemStatus.classList.add("offline");
    elements.systemStatus.querySelector("span:last-child").textContent = "检测服务离线";
  }
}

refreshIcons();
checkHealth();
