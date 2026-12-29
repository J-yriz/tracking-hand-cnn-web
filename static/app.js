const state = {
  architecture: "gru",
  seed: 42,
  source: "camera",
  choices: [],
  sequenceLength: 30,
  maxUploadMb: 150,
  videoExtensions: ["mp4", "mov", "avi", "mkv", "webm", "m4v"],
  models: [],
  videoFile: null,
  videoUrl: null,
  cameraStream: null,
  liveSessionId: null,
  frameTimer: null,
  frameBusy: false,
  requestBusy: false,
  lastStatus: "ready",
  hasLivePrediction: false,
  lastLivePredictionDetail: "",
  device: "cpu",
  cudaAvailable: false,
};

const elements = {
  runtimeText: document.querySelector("#runtime-text"),
  runtimeDot: document.querySelector("#runtime-dot"),
  checkpointNote: document.querySelector("#checkpoint-note"),
  sourceMeta: document.querySelector("#source-meta"),
  cameraVideo: document.querySelector("#camera-video"),
  cameraCanvas: document.querySelector("#camera-canvas"),
  uploadPreview: document.querySelector("#upload-preview"),
  viewportEmpty: document.querySelector("#viewport-empty"),
  resultTitle: document.querySelector("#result-title"),
  resultBadge: document.querySelector("#result-badge"),
  resultEmpty: document.querySelector("#result-empty"),
  resultError: document.querySelector("#result-error"),
  errorTitle: document.querySelector("#error-title"),
  errorMessage: document.querySelector("#error-message"),
  resultLoading: document.querySelector("#result-loading"),
  loadingTitle: document.querySelector("#loading-title"),
  loadingMessage: document.querySelector("#loading-message"),
  resultOutput: document.querySelector("#result-output"),
  predictionLetter: document.querySelector("#prediction-letter"),
  predictionClass: document.querySelector("#prediction-class"),
  confidenceValue: document.querySelector("#confidence-value"),
  confidenceTrack: document.querySelector("#confidence-track"),
  confidenceFill: document.querySelector("#confidence-fill"),
  top5List: document.querySelector("#top5-list"),
  resultDetail: document.querySelector("#result-detail"),
  startCamera: document.querySelector("#start-camera"),
  stopCamera: document.querySelector("#stop-camera"),
  videoInput: document.querySelector("#video-input"),
  fileName: document.querySelector("#file-name"),
  analyzeVideo: document.querySelector("#analyze-video"),
  clearVideo: document.querySelector("#clear-video"),
  dropzone: document.querySelector("#dropzone"),
  architectureChoices: document.querySelector("#architecture-choices"),
  seedChoices: document.querySelector("#seed-choices"),
};

function selectedModel() {
  return state.models.find(
    (model) =>
      model.architecture === state.architecture && model.seed === state.seed,
  );
}

function selectedModelChoice() {
  return state.choices.find((choice) => choice.id === state.architecture);
}

function setResultState(mode, message = "") {
  state.lastStatus = mode;
  elements.resultEmpty.hidden = mode !== "empty";
  elements.resultError.hidden = mode !== "error";
  elements.resultLoading.hidden = mode !== "loading";
  elements.resultOutput.hidden = mode !== "output";
  elements.resultBadge.classList.toggle("is-error", mode === "error");
  elements.resultBadge.classList.toggle("is-live", mode === "live");

  if (mode === "empty") {
    elements.resultBadge.textContent = "Siap";
    elements.resultTitle.textContent = "Menunggu input";
    elements.resultEmpty.querySelector("p").textContent = message;
  } else if (mode === "error") {
    elements.resultBadge.textContent = "Perlu diperiksa";
    elements.resultTitle.textContent = "Pengujian belum selesai";
    elements.errorTitle.textContent = "Terjadi kendala";
    elements.errorMessage.textContent = message;
  } else if (mode === "loading") {
    elements.resultBadge.textContent = "Berjalan";
    elements.resultTitle.textContent = "Pengujian berlangsung";
    elements.loadingTitle.textContent = "Memproses...";
    elements.loadingMessage.textContent = message || "Mohon tunggu sebentar.";
  } else if (mode === "live") {
    elements.resultBadge.textContent = "Kamera aktif";
    elements.resultTitle.textContent = "Menunggu gestur";
  } else if (mode === "output") {
    elements.resultBadge.textContent = "Selesai";
    elements.resultTitle.textContent = "Prediksi selesai";
  }
}

function formatPercent(value) {
  return `${(Number(value || 0) * 100).toFixed(1)}%`;
}

function renderPrediction(result, details = "") {
  const label = String(result.display_label || result.label || "?");
  const confidence = Number(
    result.display_confidence ?? result.confidence ?? 0,
  );
  elements.predictionLetter.textContent = label.slice(0, 1).toUpperCase();
  elements.predictionClass.textContent = `Kelas ${label}`;
  elements.confidenceValue.textContent = formatPercent(confidence);
  elements.confidenceTrack.setAttribute(
    "aria-valuenow",
    String(Math.round(confidence * 100)),
  );
  elements.confidenceFill.style.width = `${Math.max(0, Math.min(100, confidence * 100))}%`;

  elements.top5List.replaceChildren();
  for (const [index, item] of (result.top5 || []).entries()) {
    const row = document.createElement("li");
    row.className = "top5-item";

    const labelNode = document.createElement("span");
    labelNode.className = "top5-label";
    labelNode.textContent = String(item.label);

    const track = document.createElement("span");
    track.className = "top5-track";
    track.setAttribute("aria-hidden", "true");
    const fill = document.createElement("span");
    fill.style.width = `${Math.max(0, Math.min(100, Number(item.probability) * 100))}%`;
    track.append(fill);

    const probability = document.createElement("span");
    probability.className = "top5-probability";
    probability.textContent = formatPercent(item.probability);

    row.setAttribute("aria-label", `Peringkat ${index + 1}`);
    row.append(labelNode, track, probability);
    elements.top5List.append(row);
  }
  elements.resultDetail.textContent = details;
  setResultState("output");
}

function showLiveStatus(message, badge) {
  elements.sourceMeta.textContent = message;
  if (!state.hasLivePrediction) {
    setResultState("live");
    elements.resultTitle.textContent = message;
    elements.resultEmpty.querySelector("p").textContent = message;
    elements.resultBadge.textContent = badge;
    elements.resultBadge.classList.add("is-live");
    return;
  }

  elements.resultEmpty.hidden = true;
  elements.resultError.hidden = true;
  elements.resultLoading.hidden = true;
  elements.resultOutput.hidden = false;
  elements.resultTitle.textContent = "Prediksi langsung";
  elements.resultBadge.textContent = badge;
  elements.resultBadge.classList.add("is-live");
  elements.resultDetail.textContent = `${state.lastLivePredictionDetail} · ${message}`;
}

async function readJson(response) {
  let payload;
  try {
    payload = await response.json();
  } catch {
    throw new Error("Server mengirim respons yang tidak bisa dibaca.");
  }
  if (!response.ok) {
    throw new Error(payload.error || `Permintaan gagal (${response.status}).`);
  }
  return payload;
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  return readJson(response);
}

function refreshModelStatus() {
  const choice = state.choices.find((entry) => entry.id === state.architecture);
  const archModels = state.models.filter(
    (model) => model.architecture === state.architecture,
  );
  const availableForArchitecture = archModels.filter((model) => model.available);
  const selected = selectedModel();

  for (const modelChoice of state.choices) {
    const models = state.models.filter((model) => model.architecture === modelChoice.id);
    const available = models.filter((model) => model.available);
    const status = [...elements.architectureChoices.querySelectorAll("[data-model-status]")]
      .find((node) => node.dataset.modelStatus === modelChoice.id);
    if (!status) continue;
    status.textContent = available.length
      ? `${available.length} dari ${models.length} checkpoint siap`
      : "Checkpoint belum ada";
    status.classList.toggle("is-ready", available.length > 0);
    status.classList.toggle("is-missing", available.length === 0);
  }

  for (const button of elements.architectureChoices.querySelectorAll("[data-model]")) {
    const isSelected = button.dataset.model === state.architecture;
    button.setAttribute("aria-pressed", String(isSelected));
  }

  elements.seedChoices.replaceChildren();
  for (const seed of choice?.seeds || []) {
    const model = state.models.find(
      (entry) => entry.architecture === state.architecture && entry.seed === seed,
    );
    const button = document.createElement("button");
    button.className = "seed-option";
    button.type = "button";
    button.dataset.seed = String(seed);
    button.setAttribute("aria-pressed", String(Number(seed) === Number(state.seed)));

    const value = document.createElement("span");
    value.className = "seed-value";
    value.textContent = String(seed);
    const status = document.createElement("span");
    status.className = `seed-status ${model?.available ? "is-ready" : "is-missing"}`;
    status.textContent = model?.available ? "Siap" : "Belum ada";
    button.append(value, status);
    button.addEventListener("click", () => selectSeed(seed));
    elements.seedChoices.append(button);
  }

  if (selected?.available) {
    const sourceNote = selected.source === "huggingface" && !selected.downloaded
      ? " (diunduh dari Hugging Face saat pertama dipakai)"
      : "";
    elements.checkpointNote.textContent = `${choice?.name || state.architecture} seed ${state.seed} siap diuji${sourceNote}.`;
    elements.checkpointNote.classList.add("is-ready");
    elements.checkpointNote.classList.remove("is-missing");
    elements.runtimeText.textContent = `${availableForArchitecture.length} checkpoint siap · ${state.device.toUpperCase()}`;
    elements.runtimeDot.classList.add("is-ready");
    elements.runtimeDot.classList.remove("is-missing");
  } else {
    const path = selected?.path || "website/models";
    elements.checkpointNote.textContent = `Checkpoint ${choice?.name || state.architecture} seed ${state.seed} belum ada. Letakkan file di ${path}.`;
    elements.checkpointNote.classList.add("is-missing");
    elements.checkpointNote.classList.remove("is-ready");
    elements.runtimeText.textContent = "Checkpoint belum tersedia";
    elements.runtimeDot.classList.add("is-missing");
    elements.runtimeDot.classList.remove("is-ready");
  }
}

function setSelection(buttons, attribute, value) {
  for (const button of buttons) {
    const selected = button.dataset[attribute] === String(value);
    button.setAttribute("aria-pressed", String(selected));
  }
}

function uploadHint() {
  return `${state.videoExtensions.map((extension) => extension.toUpperCase()).join(", ")}, maksimal ${state.maxUploadMb} MB`;
}

async function loadModels() {
  elements.runtimeText.textContent = "Memeriksa checkpoint...";
  try {
    const response = await api("/api/models");
    state.models = response.models;
    state.choices = response.choices || [];
    state.maxUploadMb = Number(response.max_upload_mb || 150);
    state.videoExtensions = response.video_extensions || state.videoExtensions;
    elements.fileName.textContent = uploadHint();
    elements.architectureChoices.replaceChildren();
    for (const choice of state.choices) {
      const button = document.createElement("button");
      button.className = "choice";
      button.type = "button";
      button.dataset.model = choice.id;
      button.setAttribute("aria-pressed", "false");
      const title = document.createElement("span");
      title.className = "choice-title";
      title.textContent = choice.name;
      const note = document.createElement("span");
      note.className = "choice-note";
      note.textContent = choice.description;
      const status = document.createElement("span");
      status.className = "choice-status";
      status.dataset.modelStatus = choice.id;
      status.textContent = "Memeriksa checkpoint";
      button.append(title, note, status);
      button.addEventListener("click", () => selectArchitecture(choice.id));
      elements.architectureChoices.append(button);
    }
    if (!state.choices.length) {
      elements.architectureChoices.textContent = "Belum ada model di website/config.json.";
      elements.seedChoices.textContent = "Tambahkan model dan seed di konfigurasi.";
      throw new Error("Tidak ada model yang didefinisikan di konfigurasi.");
    }
    const defaultChoice = state.choices.find((choice) => choice.id === response.default_model)
      || state.choices[0];
    state.architecture = defaultChoice.id;
    state.seed = defaultChoice.seeds.includes(Number(response.default_seed))
      ? Number(response.default_seed)
      : defaultChoice.seeds[0];
    state.device = response.device || "cpu";
    state.cudaAvailable = Boolean(response.cuda_available);
    refreshModelStatus();
  } catch (error) {
    elements.runtimeText.textContent = "Server belum siap";
    elements.runtimeDot.classList.add("is-missing");
    setResultState("error", error.message);
  }
}

function selectArchitecture(architecture) {
  const choice = state.choices.find((entry) => entry.id === architecture);
  if (!choice) return;
  state.architecture = architecture;
  if (!choice.seeds.includes(Number(state.seed))) state.seed = choice.seeds[0];
  refreshModelStatus();
  if (state.lastStatus === "output") setResultState("empty", "Model berubah. Jalankan pengujian baru untuk melihat hasil.");
}

function selectSeed(seed) {
  const choice = state.choices.find((entry) => entry.id === state.architecture);
  if (!choice?.seeds.includes(Number(seed))) return;
  state.seed = Number(seed);
  refreshModelStatus();
  if (state.lastStatus === "output") setResultState("empty", "Seed berubah. Jalankan pengujian baru untuk melihat hasil.");
}

async function stopCamera() {
  if (state.frameTimer !== null) {
    window.cancelAnimationFrame(state.frameTimer);
    state.frameTimer = null;
  }

  if (state.cameraStream) {
    for (const track of state.cameraStream.getTracks()) track.stop();
    state.cameraStream = null;
  }
  elements.cameraVideo.srcObject = null;
  elements.cameraVideo.hidden = true;
  elements.cameraCanvas.hidden = true;
  elements.stopCamera.hidden = true;
  elements.startCamera.hidden = false;
  elements.viewportEmpty.hidden = false;
  elements.sourceMeta.textContent = "Kamera belum aktif";

  if (state.liveSessionId) {
    const sessionId = state.liveSessionId;
    state.liveSessionId = null;
    try {
      await api("/api/live/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId }),
      });
    } catch {
      // Browser stream is already stopped; server expires idle sessions.
    }
  }
}

function drawLiveFrame(result) {
  const video = elements.cameraVideo;
  const canvas = elements.cameraCanvas;
  if (!video.videoWidth || !video.videoHeight) return;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  if (!result.landmarks) return;

  const points = result.landmarks.map(([x, y]) => [x * canvas.width, y * canvas.height]);
  const links = [
    [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15],
    [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
  ];
  context.strokeStyle = "#e06a3d";
  context.fillStyle = "#fffaf0";
  context.lineWidth = Math.max(2, canvas.width / 420);
  context.lineCap = "round";
  for (const [start, end] of links) {
    context.beginPath();
    context.moveTo(...points[start]);
    context.lineTo(...points[end]);
    context.stroke();
  }
  for (const [x, y] of points) {
    context.beginPath();
    context.arc(x, y, Math.max(2.5, canvas.width / 260), 0, Math.PI * 2);
    context.fill();
    context.stroke();
  }
}

async function sendCameraFrame() {
  if (state.frameBusy || !state.liveSessionId || elements.cameraVideo.readyState < 2) return;
  state.frameBusy = true;
  const sessionId = state.liveSessionId;
  const video = elements.cameraVideo;
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, 640 / video.videoWidth);
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);

  try {
    const blob = await new Promise((resolve, reject) => {
      canvas.toBlob((value) => (value ? resolve(value) : reject(new Error("Tidak bisa mengambil frame kamera."))), "image/jpeg", 0.82);
    });
    const form = new FormData();
    form.append("session_id", sessionId);
    form.append("frame", blob, "frame.jpg");
    const result = await api("/api/live/frame", { method: "POST", body: form });
    if (state.liveSessionId !== sessionId) return;
    drawLiveFrame(result);

    if (result.status === "prediction") {
      state.hasLivePrediction = true;
      state.lastLivePredictionDetail = `${selectedModelChoice()?.name || state.architecture} · seed ${state.seed} · ${state.device.toUpperCase()} · inferensi ${result.inference_ms.toFixed(1)} ms`;
      renderPrediction(result, state.lastLivePredictionDetail);
      elements.resultTitle.textContent = "Prediksi langsung";
      elements.resultBadge.textContent = "Kamera aktif";
      elements.resultBadge.classList.add("is-live");
    } else {
      if (result.status === "no_hand") {
        showLiveStatus("Tangan belum terdeteksi", "Tangan hilang");
      } else if (result.status === "multiple_hands") {
        showLiveStatus("Lebih dari satu tangan", "Tampilkan satu tangan");
      } else {
        showLiveStatus(
          `Mengumpulkan frame ${result.buffered}/${result.sequence_length}`,
          "Mengumpulkan",
        );
      }
    }
  } catch (error) {
    await stopCamera();
    setResultState("error", error.message);
  } finally {
    state.frameBusy = false;
  }
}

function cameraFrameLoop() {
  if (!state.liveSessionId) return;
  if (!state.frameBusy) void sendCameraFrame();
  state.frameTimer = window.requestAnimationFrame(cameraFrameLoop);
}

async function startCamera() {
  if (state.requestBusy) return;
  state.requestBusy = true;
  state.hasLivePrediction = false;
  state.lastLivePredictionDetail = "";
  elements.startCamera.disabled = true;
  setResultState("loading", "Menyiapkan model dan meminta izin kamera.");
  let sessionId = null;
  try {
    const session = await api("/api/live/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ architecture: state.architecture, seed: state.seed }),
    });
    state.sequenceLength = Number(session.sequence_length || state.sequenceLength);
    state.liveSessionId = session.session_id;
    sessionId = session.session_id;
    try {
      state.cameraStream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      });
    } catch (error) {
      await stopCamera();
      throw new Error(error.name === "NotAllowedError" ? "Izin kamera ditolak. Izinkan akses kamera di browser, lalu coba lagi." : `Kamera tidak bisa dibuka: ${error.message}`);
    }

    elements.cameraVideo.srcObject = state.cameraStream;
    elements.cameraVideo.hidden = false;
    elements.cameraCanvas.hidden = false;
    elements.uploadPreview.hidden = true;
    elements.viewportEmpty.hidden = true;
    elements.sourceMeta.textContent = `${session.model_name || selectedModelChoice()?.name || state.architecture} · seed ${state.seed}`;
    elements.startCamera.hidden = true;
    elements.stopCamera.hidden = false;
    await elements.cameraVideo.play();
    if (state.source !== "camera" || state.liveSessionId !== sessionId) {
      await stopCamera();
      return;
    }
    setResultState("live");
    elements.resultTitle.textContent = `Mengumpulkan frame 0/${state.sequenceLength}`;
    state.frameTimer = window.requestAnimationFrame(cameraFrameLoop);
  } catch (error) {
    if (sessionId && state.liveSessionId === sessionId) await stopCamera();
    setResultState("error", error.message);
  } finally {
    state.requestBusy = false;
    elements.startCamera.disabled = false;
  }
}

function clearUploadedVideo() {
  if (state.videoUrl) URL.revokeObjectURL(state.videoUrl);
  state.videoUrl = null;
  state.videoFile = null;
  elements.videoInput.value = "";
  elements.uploadPreview.removeAttribute("src");
  elements.uploadPreview.load();
  elements.uploadPreview.hidden = true;
  elements.viewportEmpty.hidden = false;
  elements.fileName.textContent = uploadHint();
  elements.dropzone.classList.remove("has-file");
  elements.analyzeVideo.disabled = true;
  elements.clearVideo.hidden = true;
  elements.sourceMeta.textContent = "Video belum dipilih";
}

function acceptVideo(file) {
  if (!file) return;
  const suffix = file.name.split(".").pop()?.toLowerCase();
  const allowed = state.videoExtensions.includes(suffix);
  if (!allowed || !file.type.startsWith("video/")) {
    setResultState("error", `Format file tidak didukung. Gunakan ${state.videoExtensions.map((extension) => extension.toUpperCase()).join(", ")}.`);
    return;
  }
  if (file.size > state.maxUploadMb * 1024 * 1024) {
    setResultState("error", `Video lebih besar dari batas upload ${state.maxUploadMb} MB.`);
    return;
  }
  if (state.videoUrl) URL.revokeObjectURL(state.videoUrl);
  state.videoFile = file;
  state.videoUrl = URL.createObjectURL(file);
  elements.uploadPreview.src = state.videoUrl;
  elements.uploadPreview.hidden = false;
  elements.cameraVideo.hidden = true;
  elements.cameraCanvas.hidden = true;
  elements.viewportEmpty.hidden = true;
  elements.fileName.textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(1)} MB`;
  elements.dropzone.classList.add("has-file");
  elements.analyzeVideo.disabled = false;
  elements.clearVideo.hidden = false;
  elements.sourceMeta.textContent = "Video siap dianalisis";
  setResultState("empty", "Video siap. Tekan Analisis video untuk mulai pengujian.");
}

async function analyzeVideo() {
  if (!state.videoFile || state.requestBusy) return;
  state.requestBusy = true;
  elements.analyzeVideo.disabled = true;
  setResultState("loading", "MediaPipe membaca tiap frame dan menghitung prediksi. Durasi proses mengikuti panjang video.");
  const form = new FormData();
  form.append("architecture", state.architecture);
  form.append("seed", String(state.seed));
  form.append("video", state.videoFile);
  try {
    const result = await api("/api/predict/video", { method: "POST", body: form });
    renderPrediction(
      result,
      `${result.model_name || result.architecture} · seed ${result.seed} · ${state.device.toUpperCase()} · ${result.frames_processed} frame · ${result.windows} window · ${result.frames_with_hand} frame bertangan`,
    );
    elements.sourceMeta.textContent = `${result.frames_processed} frame dianalisis`;
  } catch (error) {
    setResultState("error", error.message);
  } finally {
    state.requestBusy = false;
    elements.analyzeVideo.disabled = !state.videoFile;
  }
}

function setSource(source) {
  if (state.source === source) return;
  state.source = source;
  setSelection(document.querySelectorAll("[data-source]"), "source", source);
  document.querySelector("#source-camera").hidden = source !== "camera";
  document.querySelector("#source-upload").hidden = source !== "upload";
  if (source !== "camera") stopCamera();
  elements.cameraVideo.hidden = source !== "camera" || !state.cameraStream;
  elements.cameraCanvas.hidden = source !== "camera" || !state.cameraStream;
  elements.uploadPreview.hidden = source !== "upload" || !state.videoFile;
  elements.viewportEmpty.hidden = Boolean(state.cameraStream || (source === "upload" && state.videoFile));
  if (!state.cameraStream && !state.videoFile) {
    elements.sourceMeta.textContent = source === "camera" ? "Kamera belum aktif" : "Video belum dipilih";
  }
  if (source === "upload" && !state.videoFile) {
    setResultState("empty", "Pilih video untuk melihat hasil pengujian.");
  } else if (source === "camera" && !state.cameraStream) {
    setResultState("empty", "Pilih model dan mulai kamera untuk menguji gestur secara langsung.");
  }
}

document.querySelectorAll("[data-source]").forEach((button) => {
  button.addEventListener("click", () => setSource(button.dataset.source));
});

elements.startCamera.addEventListener("click", startCamera);
elements.stopCamera.addEventListener("click", stopCamera);
elements.videoInput.addEventListener("change", () => acceptVideo(elements.videoInput.files[0]));
elements.analyzeVideo.addEventListener("click", analyzeVideo);
elements.clearVideo.addEventListener("click", clearUploadedVideo);

elements.dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  elements.dropzone.classList.add("is-dragover");
});
elements.dropzone.addEventListener("dragleave", () => {
  elements.dropzone.classList.remove("is-dragover");
});
elements.dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  elements.dropzone.classList.remove("is-dragover");
  acceptVideo(event.dataTransfer.files[0]);
});

window.addEventListener("pagehide", () => {
  stopCamera();
  if (state.videoUrl) URL.revokeObjectURL(state.videoUrl);
});

loadModels();
