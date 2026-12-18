document.addEventListener("DOMContentLoaded", () => {
  if (window.lucide) lucide.createIcons();

  const statusDot = document.getElementById("status-dot");
  const statusText = document.getElementById("status-text");
  const deviceIndicator = document.getElementById("device-indicator");
  const modelSelect = document.getElementById("model-select");

  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const selectedBar = document.getElementById("selected-bar");
  const previewThumb = document.getElementById("preview-thumb");
  const fileNameEl = document.getElementById("file-name");
  const fileSizeEl = document.getElementById("file-size");
  const removeBtn = document.getElementById("remove-btn");
  const canopyGate = document.getElementById("canopy-gate");
  const alreadyHsie = document.getElementById("already-hsie");
  const confMode = document.getElementById("conf-mode");
  const predictBtn = document.getElementById("predict-btn");
  const predictBtnText = document.getElementById("predict-btn-text");

  const toggleWebcamBtn = document.getElementById("toggle-webcam-btn");
  const webcamContainer = document.getElementById("webcam-container");
  const webcamVideo = document.getElementById("webcam-video");
  const snapWebcamBtn = document.getElementById("snap-webcam-btn");

  const emptyResultCard = document.getElementById("empty-result-card");
  const resultCard = document.getElementById("result-card");
  const resultTitle = document.getElementById("result-title");
  const timingText = document.getElementById("timing-text");
  const totalBadge = document.getElementById("total-badge");
  const countsGrid = document.getElementById("counts-grid");
  const canopyGateBanner = document.getElementById("canopy-gate-banner");
  const canopyGateMsg = document.getElementById("canopy-gate-msg");
  const outputImg = document.getElementById("output-img");
  const outputWrapper = document.getElementById("output-wrapper");
  const detectionsTbody = document.getElementById("detections-tbody");
  const viewButtons = document.querySelectorAll(".view-btn");

  const historyList = document.getElementById("history-list");
  const historyCount = document.getElementById("history-count");

  const modal = document.getElementById("comparison-modal");
  const modalCloseBtn = document.getElementById("modal-close-btn");
  const modalTitle = document.getElementById("modal-title");
  const modalRawImg = document.getElementById("modal-raw-img");
  const modalProcessedImg = document.getElementById("modal-processed-img");
  const modalProcessedLabel = document.getElementById("modal-processed-label");

  let selectedFile = null;
  let webcamStream = null;
  let activeResult = null;
  let activeView = "segmented_raw";

  const CLASS_META = [
    { key: "leaf", label: "Leaf", color: "text-emerald-400 border-emerald-500/30 bg-emerald-500/10" },
    { key: "flower", label: "Flower", color: "text-pink-400 border-pink-500/30 bg-pink-500/10" },
    { key: "bud", label: "Bud", color: "text-amber-400 border-amber-500/30 bg-amber-500/10" },
    { key: "pre_mature_pod", label: "Pre-Mat Pod", color: "text-orange-400 border-orange-500/30 bg-orange-500/10" },
    { key: "mature_pod", label: "Mature Pod", color: "text-red-400 border-red-500/30 bg-red-500/10" },
    { key: "post_mature_pod", label: "Post-Mat Pod", color: "text-purple-400 border-purple-500/30 bg-purple-500/10" },
  ];

  async function refreshStatus() {
    try {
      const resp = await fetch("/api/model/status");
      if (!resp.ok) return;
      const info = await resp.json();
      deviceIndicator.textContent = (info.device || "cpu").toUpperCase();

      const m1 = info.models?.model1;
      const base = info.models?.baseline;
      if (m1?.available || base?.available) {
        statusDot.className = "w-2 h-2 rounded-full bg-emerald-400 animate-pulse";
        const availNames = [];
        if (m1?.available) availNames.push("Model 1");
        if (base?.available) availNames.push("Baseline");
        statusText.innerHTML = `Ready: <strong>${availNames.join(" + ")}</strong>`;
      } else {
        statusDot.className = "w-2 h-2 rounded-full bg-red-400";
        statusText.textContent = "No .pth weights found";
      }

      Array.from(modelSelect.options).forEach((opt) => {
        const m = info.models?.[opt.value];
        if (m && !m.available) opt.textContent = `${m.display_name} (weights missing)`;
      });
    } catch (e) {
      statusText.textContent = "Backend unreachable";
    }
  }
  refreshStatus();

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("border-emerald-500", "bg-slate-900");
  });
  dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("border-emerald-500", "bg-slate-900");
  });
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("border-emerald-500", "bg-slate-900");
    if (e.dataTransfer.files?.length > 0) handleFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", (e) => {
    if (e.target.files?.length > 0) handleFile(e.target.files[0]);
  });
  removeBtn.addEventListener("click", () => {
    selectedFile = null;
    fileInput.value = "";
    dropZone.classList.remove("hidden");
    selectedBar.classList.add("hidden");
    predictBtn.disabled = true;
  });

  function handleFile(file) {
    selectedFile = file;
    fileNameEl.textContent = file.name;
    fileSizeEl.textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB`;
    alreadyHsie.checked = file.name.toLowerCase().includes("_hsie");
    const reader = new FileReader();
    reader.onload = (ev) => { previewThumb.src = ev.target.result; };
    reader.readAsDataURL(file);
    dropZone.classList.add("hidden");
    selectedBar.classList.remove("hidden");
    predictBtn.disabled = false;
  }

  toggleWebcamBtn.addEventListener("click", async () => {
    if (webcamStream) {
      webcamStream.getTracks().forEach((t) => t.stop());
      webcamStream = null;
      webcamContainer.classList.add("hidden");
      toggleWebcamBtn.innerHTML = `<i data-lucide="video" class="w-3.5 h-3.5"></i><span>Use Camera</span>`;
      if (window.lucide) lucide.createIcons();
      return;
    }
    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
      webcamVideo.srcObject = webcamStream;
      webcamContainer.classList.remove("hidden");
      toggleWebcamBtn.innerHTML = `<i data-lucide="video-off" class="w-3.5 h-3.5"></i><span>Close Camera</span>`;
      if (window.lucide) lucide.createIcons();
    } catch (err) {
      alert("Could not access camera: " + err.message);
    }
  });

  snapWebcamBtn.addEventListener("click", () => {
    if (!webcamStream) return;
    const canvas = document.createElement("canvas");
    canvas.width = webcamVideo.videoWidth || 1280;
    canvas.height = webcamVideo.videoHeight || 720;
    canvas.getContext("2d").drawImage(webcamVideo, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const file = new File([blob], `webcam_${Date.now()}.jpg`, { type: "image/jpeg" });
      handleFile(file);
      runPredict(file);
    }, "image/jpeg", 0.95);
  });

  predictBtn.addEventListener("click", () => {
    if (selectedFile) runPredict(selectedFile);
  });

  async function runPredict(file) {
    predictBtn.disabled = true;
    predictBtnText.textContent = alreadyHsie.checked ? "Segmenting..." : "HSIE + Segmenting...";

    const formData = new FormData();
    formData.append("file", file);
    formData.append("model_key", modelSelect.value);
    formData.append("already_hsie", alreadyHsie.checked ? "true" : "false");
    formData.append("canopy_gate", canopyGate.checked ? "true" : "false");
    const modeVal = confMode.value;
    if (["tta_field", "high_recall", "calibrated"].includes(modeVal)) {
      formData.append("conf_mode", modeVal);
    } else {
      formData.append("conf_mode", "tta_field");
      formData.append("conf_override", modeVal);
    }

    try {
      const resp = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok) {
        alert(data.detail || "Prediction failed.");
        return;
      }
      renderResult(data);
      fetchHistory();
      refreshStatus();
    } catch (err) {
      alert("Network error: " + err.message);
    } finally {
      predictBtn.disabled = false;
      predictBtnText.textContent = "Run Real-Time Inference";
    }
  }

  function renderResult(data) {
    activeResult = data;
    emptyResultCard.classList.add("hidden");
    resultCard.classList.remove("hidden");

    resultTitle.textContent = `${data.model_display_name || data.model_key} — ${data.filename}`;
    const t = data.timings_ms || {};
    timingText.textContent = `HSIE: ${t.hsie_ms ?? 0} ms | Model: ${t.seg_ms ?? 0} ms | Total: ${t.total_ms ?? 0} ms (${data.width}x${data.height})`;
    const n = data.counts?.total ?? 0;
    totalBadge.textContent = data.canopy_detected === false ? "Non-Canopy Blocked" : `${n} detection${n === 1 ? "" : "s"}`;

    if (data.canopy_detected === false) {
      canopyGateBanner.classList.remove("hidden");
      canopyGateMsg.textContent = `${data.canopy_check?.reason || "No plant canopy detected."} Uncheck "Plant Canopy Gate" to force segmentation anyway.`;
    } else {
      canopyGateBanner.classList.add("hidden");
    }

    countsGrid.innerHTML = "";
    CLASS_META.forEach((cm) => {
      const card = document.createElement("div");
      card.className = `p-2 rounded-xl border ${cm.color}`;
      card.innerHTML = `<div class="text-lg font-bold font-mono">${data.counts?.[cm.key] ?? 0}</div><div class="text-[10px] font-medium truncate">${cm.label}</div>`;
      countsGrid.appendChild(card);
    });

    detectionsTbody.innerHTML = "";
    if (!data.detections || data.detections.length === 0) {
      detectionsTbody.innerHTML = `<tr><td colspan="4" class="px-3 py-4 text-center text-slate-500">No organs detected above threshold.</td></tr>`;
    } else {
      data.detections.forEach((det) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td class="px-3 py-2 font-mono text-slate-400">${det.id}</td>
          <td class="px-3 py-2 font-semibold text-slate-200">${det.label}</td>
          <td class="px-3 py-2 font-mono text-emerald-400">${(det.confidence * 100).toFixed(1)}%</td>
          <td class="px-3 py-2 font-mono text-slate-400">[${det.box.join(", ")}]</td>
        `;
        detectionsTbody.appendChild(tr);
      });
    }
    updateOutputImage();
  }

  function updateOutputImage() {
    if (!activeResult?.urls) return;
    const u = activeResult.urls;
    const map = {
      segmented_raw: u.segmented_raw_url,
      segmented_hsie: u.segmented_hsie_url || u.segmented_raw_url,
      hsie: u.hsie_url || u.raw_url,
      depth: u.depth_url || u.hsie_url || u.raw_url,
      raw: u.raw_url,
    };
    outputImg.src = map[activeView] || u.segmented_raw_url;
  }

  viewButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      viewButtons.forEach((b) => { b.className = "view-btn flex-1 py-1.5 px-2 rounded-lg font-medium text-slate-400 hover:text-slate-200"; });
      btn.className = "view-btn flex-1 py-1.5 px-2 rounded-lg font-medium text-emerald-400 bg-slate-800 shadow";
      activeView = btn.dataset.view;
      updateOutputImage();
    });
  });

  outputWrapper.addEventListener("click", () => {
    if (!activeResult) return;
    modalTitle.textContent = `${activeResult.model_display_name} — ${activeResult.filename}`;
    modalRawImg.src = activeResult.urls.raw_url;
    modalProcessedImg.src = outputImg.src;
    modalProcessedLabel.textContent = activeView.replace("_", " ").toUpperCase();
    modal.classList.remove("hidden");
  });

  modalCloseBtn.addEventListener("click", () => modal.classList.add("hidden"));
  modal.addEventListener("click", (e) => { if (e.target === modal) modal.classList.add("hidden"); });

  async function fetchHistory() {
    try {
      const resp = await fetch("/api/realtime/history");
      if (!resp.ok) return;
      const data = await resp.json();
      const items = data.items || [];
      historyCount.textContent = `${items.length}`;
      if (items.length === 0) return;
      historyList.innerHTML = "";
      items.forEach((item) => {
        const row = document.createElement("div");
        row.className = "p-2.5 rounded-xl bg-slate-950/70 hover:bg-slate-800/80 border border-slate-800 cursor-pointer flex items-center justify-between gap-2 transition-colors";
        row.innerHTML = `
          <div class="flex items-center gap-2.5 truncate">
            <img src="${item.urls.segmented_raw_url}" class="w-10 h-10 rounded-lg object-cover border border-slate-700 bg-black">
            <div class="truncate">
              <div class="text-xs font-medium text-slate-200 truncate">${item.filename}</div>
              <div class="text-[11px] text-slate-400">${item.model_key} &bull; ${item.counts?.total ?? 0} organs &bull; ${item.timings_ms?.total_ms ?? 0} ms</div>
            </div>
          </div>
          <i data-lucide="chevron-right" class="w-4 h-4 text-slate-500"></i>
        `;
        row.addEventListener("click", () => renderResult(item));
        historyList.appendChild(row);
      });
      if (window.lucide) lucide.createIcons();
    } catch (e) {}
  }
  fetchHistory();
});
