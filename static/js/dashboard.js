/* Dashboard real-time controller: SSE streaming, thermal heatmap rendering, Chart.js & history */

(() => {
  "use strict";

  const PAGE_SIZE = 15;
  const CHART_LIMIT = 40;

  const state = {
    page: 0,
    totalRecords: 0,
    sseConnected: false,
    roi: {
      row_start: 6,
      row_end: 18,
      col_start: 8,
      col_end: 24,
      height: 12,
      width: 16,
      features: 192,
    },
    showRoi: true,
    lastFrame: null,
    charts: {
      distribution: null,
      timeline: null,
      temperature: null,
    },
    offscreenCanvas: document.createElement("canvas"),
  };
  state.offscreenCanvas.width = 32;
  state.offscreenCanvas.height = 24;

  const el = {
    piDot: document.getElementById("pi-status-dot"),
    piText: document.getElementById("pi-status-text"),
    camDot: document.getElementById("camera-status-dot"),
    camText: document.getElementById("camera-status-text"),
    modelDot: document.getElementById("model-status-dot"),
    modelText: document.getElementById("model-status-text"),
    clock: document.getElementById("current-datetime"),

    thermalCanvas: document.getElementById("thermal-canvas"),
    thermalOverlay: document.getElementById("thermal-overlay"),
    thermalOverlayTitle: document.getElementById("thermal-overlay-title"),
    thermalOverlayMsg: document.getElementById("thermal-overlay-message"),
    camRefreshStatus: document.getElementById("camera-refresh-status"),
    roiBadge: document.getElementById("roi-badge"),
    tempMin: document.getElementById("temp-min"),
    tempAvg: document.getElementById("temp-avg"),
    tempMax: document.getElementById("temp-max"),
    scaleMin: document.getElementById("scale-min"),
    scaleMid: document.getElementById("scale-mid"),
    scaleMax: document.getElementById("scale-max"),

    modelBadge: document.getElementById("model-badge"),
    predictionStage: document.getElementById("prediction-stage"),
    predictionClass: document.getElementById("prediction-class"),
    predictionConfidence: document.getElementById("prediction-confidence"),
    confidenceBar: document.getElementById("confidence-bar"),
    modelNotice: document.getElementById("model-notice"),
    modelNoticeTitle: document.getElementById("model-notice-title"),
    modelNoticeBody: document.getElementById("model-notice-body"),
    detailModelStatus: document.getElementById("detail-model-status"),
    detailLastTimestamp: document.getElementById("detail-last-timestamp"),
    detailInferenceTime: document.getElementById("detail-inference-time"),

    statTotal: document.getElementById("stat-total"),
    statWetCount: document.getElementById("stat-wet-count"),
    statDryCount: document.getElementById("stat-dry-count"),
    statWetPct: document.getElementById("stat-wet-pct"),
    statDryPct: document.getElementById("stat-dry-pct"),

    historySummary: document.getElementById("history-summary"),
    historyTbody: document.getElementById("history-tbody"),
    paginationInfo: document.getElementById("pagination-info"),
    prevPageBtn: document.getElementById("prev-page-btn"),
    nextPageBtn: document.getElementById("next-page-btn"),
    refreshHistoryBtn: document.getElementById("refresh-history-btn"),
    clearHistoryBtn: document.getElementById("clear-history-btn"),

    clearModal: document.getElementById("clear-modal"),
    cancelClearBtn: document.getElementById("cancel-clear-btn"),
    confirmClearBtn: document.getElementById("confirm-clear-btn"),
  };

  function updateClock() {
    const now = new Date();
    el.clock.textContent = now.toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  function formatTimestamp(isoString) {
    if (!isoString) return "--";
    const dt = new Date(isoString);
    if (Number.isNaN(dt.getTime())) return isoString;
    return dt.toLocaleString(undefined, {
      month: "short",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  function setDotClass(dotEl, level) {
    dotEl.className = `status-dot dot-${level}`;
  }

  function updatePiStatus(connected) {
    if (connected) {
      setDotClass(el.piDot, "ok");
      el.piText.textContent = "Online";
    } else {
      setDotClass(el.piDot, "warn");
      el.piText.textContent = "Reconnecting";
    }
  }

  function updateCameraStatus(camera) {
    if (!camera) return;
    const stateName = camera.state || "UNKNOWN";
    if (stateName === "CONNECTED" && camera.connected) {
      setDotClass(el.camDot, "ok");
      el.camText.textContent = "Connected";
      el.thermalOverlay.classList.add("hidden");
      const rate = camera.refresh_rate_hz ? `${camera.refresh_rate_hz} Hz` : "Active";
      el.camRefreshStatus.textContent = `Live · ${rate}`;
    } else if (stateName === "CONNECTING") {
      setDotClass(el.camDot, "warn");
      el.camText.textContent = "Connecting";
      el.camRefreshStatus.textContent = "Connecting...";
      el.thermalOverlay.classList.remove("hidden");
      el.thermalOverlayTitle.textContent = "Connecting to Camera";
      el.thermalOverlayMsg.textContent = "Initializing the thermal camera sensor...";
    } else {
      setDotClass(el.camDot, "error");
      el.camText.textContent = "Disconnected";
      el.camRefreshStatus.textContent = "Offline";
      el.thermalOverlay.classList.remove("hidden");
      el.thermalOverlayTitle.textContent = "Thermal Camera Not Connected";
      el.thermalOverlayMsg.textContent =
        "No thermal camera detected. Connect the MLX90640 sensor to view the live heat feed.";
    }
  }

  function updateModelStatus(model) {
    if (!model) return;
    if (model.state === "READY") {
      setDotClass(el.modelDot, "ok");
      el.modelText.textContent = "Ready";
      el.modelBadge.textContent = "READY";
      el.modelBadge.className = "model-state-badge badge-ok";
      el.detailModelStatus.textContent = "Ready";
      el.modelNotice.classList.add("hidden");
    } else if (model.state === "NOT_INSTALLED") {
      setDotClass(el.modelDot, "warn");
      el.modelText.textContent = "Not Loaded";
      el.modelBadge.textContent = "NOT LOADED";
      el.modelBadge.className = "model-state-badge badge-warn";
      el.detailModelStatus.textContent = "Model not loaded – camera monitoring available.";
      el.modelNotice.className = "model-notice notice-warn";
      el.modelNotice.classList.remove("hidden");
      el.modelNoticeTitle.textContent = "Model not loaded – camera monitoring available.";
      el.modelNoticeBody.textContent =
        model.instructions ||
        "Place your trained model file at models/waste_classifier.pkl or models/testmodel.pkl and restart the application to enable predictions.";
      renderWaitingPrediction("Model not loaded – camera monitoring available.");
    } else {
      setDotClass(el.modelDot, "error");
      el.modelText.textContent = "Error";
      el.modelBadge.textContent = "MODEL ERROR";
      el.modelBadge.className = "model-state-badge badge-error";
      el.detailModelStatus.textContent = "Error";
      el.modelNotice.className = "model-notice notice-error";
      el.modelNoticeTitle.textContent = "Model Could Not Be Loaded";
      el.modelNoticeBody.textContent =
        model.message ||
        "Check that models/waste_classifier.pkl or models/testmodel.pkl is a valid compatible model file, then restart the app.";
      renderWaitingPrediction("Model unavailable");
    }
  }

  function renderWaitingPrediction(confidenceLabel) {
    el.predictionStage.className = "prediction-stage state-waiting";
    el.predictionClass.textContent = "WAITING";
    el.predictionConfidence.textContent = confidenceLabel;
    el.confidenceBar.style.width = "0%";
    el.detailLastTimestamp.textContent = "--";
    el.detailInferenceTime.textContent = "--";
  }

  function updatePrediction(payload) {
    if (!payload) return;
    if (payload.model_status) {
      updateModelStatus(payload.model_status);
    }

    if (!payload.available || !payload.prediction) {
      const msg = payload.model_status && payload.model_status.state === "READY"
        ? "Waiting for frame"
        : "Model not loaded – camera monitoring available.";
      renderWaitingPrediction(msg);
      return;
    }

    const pred = payload.prediction;
    const label = String(pred.predicted_class || "WAITING").toUpperCase();
    el.predictionClass.textContent = label;
    if (label === "WET") {
      el.predictionStage.className = "prediction-stage state-wet";
    } else if (label === "DRY") {
      el.predictionStage.className = "prediction-stage state-dry";
    } else {
      el.predictionStage.className = "prediction-stage state-waiting";
    }

    if (pred.confidence_available && pred.confidence !== null && pred.confidence !== undefined) {
      const pct = Math.max(0, Math.min(100, Number(pred.confidence)));
      el.predictionConfidence.textContent = `${pct.toFixed(1)}%`;
      el.confidenceBar.style.width = `${pct.toFixed(1)}%`;
    } else {
      el.predictionConfidence.textContent = "Confidence unavailable";
      el.confidenceBar.style.width = "0%";
    }

    el.detailLastTimestamp.textContent = formatTimestamp(pred.timestamp);
    el.detailInferenceTime.textContent = `${Number(pred.inference_time_ms).toFixed(1)} ms`;
  }

  function temperatureToRgb(norm) {
    const t = Math.max(0, Math.min(1, norm));
    const stops = [
      [0.0, [30, 58, 138]],
      [0.25, [2, 132, 199]],
      [0.5, [16, 185, 129]],
      [0.75, [250, 204, 21]],
      [0.92, [239, 68, 68]],
      [1.0, [255, 247, 237]],
    ];
    for (let i = 0; i < stops.length - 1; i++) {
      const [p0, c0] = stops[i];
      const [p1, c1] = stops[i + 1];
      if (t >= p0 && t <= p1) {
        const f = (t - p0) / (p1 - p0);
        return [
          Math.round(c0[0] + f * (c1[0] - c0[0])),
          Math.round(c0[1] + f * (c1[1] - c0[1])),
          Math.round(c0[2] + f * (c1[2] - c0[2])),
        ];
      }
    }
    return [255, 247, 237];
  }

  function renderThermalFrame(frame) {
    if (!frame || !Array.isArray(frame.matrix) || frame.matrix.length === 0) return;

    state.lastFrame = frame;
    el.thermalOverlay.classList.add("hidden");
    const minT = Number(frame.min_temp);
    const maxT = Number(frame.max_temp);
    const avgT = Number(frame.avg_temp);
    const span = Math.max(0.5, maxT - minT);

    el.tempMin.textContent = `${minT.toFixed(1)} °C`;
    el.tempAvg.textContent = `${avgT.toFixed(1)} °C`;
    el.tempMax.textContent = `${maxT.toFixed(1)} °C`;

    el.scaleMin.textContent = `${minT.toFixed(1)}°C`;
    el.scaleMid.textContent = `${((minT + maxT) / 2).toFixed(1)}°C`;
    el.scaleMax.textContent = `${maxT.toFixed(1)}°C`;

    const offCtx = state.offscreenCanvas.getContext("2d");
    const imgData = offCtx.createImageData(32, 24);
    const data = imgData.data;

    for (let y = 0; y < 24; y++) {
      const row = frame.matrix[y];
      for (let x = 0; x < 32; x++) {
        const temp = Number(row[x]);
        const norm = (temp - minT) / span;
        const [r, g, b] = temperatureToRgb(norm);
        const idx = (y * 32 + x) * 4;
        data[idx] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
        data[idx + 3] = 255;
      }
    }
    offCtx.putImageData(imgData, 0, 0);

    // Smooth interpolation for visualization only (never fed to ML model)
    const displayCtx = el.thermalCanvas.getContext("2d");
    displayCtx.imageSmoothingEnabled = true;
    displayCtx.imageSmoothingQuality = "high";
    displayCtx.clearRect(0, 0, el.thermalCanvas.width, el.thermalCanvas.height);
    displayCtx.drawImage(
      state.offscreenCanvas,
      0,
      0,
      el.thermalCanvas.width,
      el.thermalCanvas.height
    );

    // Draw central ROI bounding box
    drawRoiOverlay(displayCtx);
  }

  function updateRoiBadge() {
    if (!el.roiBadge || !state.roi) return;
    el.roiBadge.textContent = `ROI: ${state.roi.width}×${state.roi.height} (${state.roi.features} px)`;
  }

  function drawRoiOverlay(ctx) {
    if (!state.showRoi || !state.roi) return;

    const scaleX = el.thermalCanvas.width / 32;
    const scaleY = el.thermalCanvas.height / 24;

    const x = state.roi.col_start * scaleX;
    const y = state.roi.row_start * scaleY;
    const w = (state.roi.col_end - state.roi.col_start) * scaleX;
    const h = (state.roi.row_end - state.roi.row_start) * scaleY;

    ctx.save();

    // High-visibility dashed cyan bounding box with dark shadow
    ctx.shadowColor = "rgba(0, 0, 0, 0.6)";
    ctx.shadowBlur = 4;
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(x, y, w, h);

    // Precision corner brackets
    ctx.setLineDash([]);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2.5;
    const bracketLen = 12;

    // Top-left
    ctx.beginPath();
    ctx.moveTo(x, y + bracketLen);
    ctx.lineTo(x, y);
    ctx.lineTo(x + bracketLen, y);
    ctx.stroke();

    // Top-right
    ctx.beginPath();
    ctx.moveTo(x + w - bracketLen, y);
    ctx.lineTo(x + w, y);
    ctx.lineTo(x + w, y + bracketLen);
    ctx.stroke();

    // Bottom-left
    ctx.beginPath();
    ctx.moveTo(x, y + h - bracketLen);
    ctx.lineTo(x, y + h);
    ctx.lineTo(x + bracketLen, y + h);
    ctx.stroke();

    // Bottom-right
    ctx.beginPath();
    ctx.moveTo(x + w - bracketLen, y + h);
    ctx.lineTo(x + w, y + h);
    ctx.lineTo(x + w, y + h - bracketLen);
    ctx.stroke();

    // Label tag at top-left of box
    const label = `Specimen ROI ${state.roi.width}×${state.roi.height}`;
    ctx.font = "bold 11px -apple-system, BlinkMacSystemFont, sans-serif";
    const textWidth = ctx.measureText(label).width;

    ctx.fillStyle = "rgba(15, 23, 42, 0.75)";
    ctx.fillRect(x + 2, y + 2, textWidth + 10, 18);

    ctx.fillStyle = "#38bdf8";
    ctx.fillText(label, x + 7, y + 15);

    ctx.restore();
  }

  function updateStatistics(stats) {
    if (!stats) return;
    el.statTotal.textContent = String(stats.total_predictions ?? 0);
    el.statWetCount.textContent = String(stats.wet_count ?? 0);
    el.statDryCount.textContent = String(stats.dry_count ?? 0);
    el.statWetPct.textContent = `${Number(stats.wet_percentage ?? 0).toFixed(1)}%`;
    el.statDryPct.textContent = `${Number(stats.dry_percentage ?? 0).toFixed(1)}%`;
  }

  function initCharts() {
    if (typeof window.Chart === "undefined") return;

    const distCtx = document.getElementById("distribution-chart").getContext("2d");
    state.charts.distribution = new window.Chart(distCtx, {
      type: "doughnut",
      data: {
        labels: ["WET", "DRY"],
        datasets: [
          {
            data: [0, 0],
            backgroundColor: ["#0284c7", "#d97706"],
            borderColor: "#ffffff",
            borderWidth: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom" },
        },
        cutout: "62%",
      },
    });

    const timelineCtx = document.getElementById("timeline-chart").getContext("2d");
    state.charts.timeline = new window.Chart(timelineCtx, {
      type: "bar",
      data: {
        labels: [],
        datasets: [
          {
            label: "WET",
            data: [],
            backgroundColor: "#0284c7",
            borderRadius: 4,
          },
          {
            label: "DRY",
            data: [],
            backgroundColor: "#d97706",
            borderRadius: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { stacked: true, ticks: { maxTicksLimit: 8 } },
          y: { stacked: true, beginAtZero: true, max: 1, ticks: { stepSize: 1 } },
        },
        plugins: {
          legend: { position: "bottom" },
        },
      },
    });

    const tempCtx = document.getElementById("temperature-chart").getContext("2d");
    state.charts.temperature = new window.Chart(tempCtx, {
      type: "line",
      data: {
        labels: [],
        datasets: [
          {
            label: "Max °C",
            data: [],
            borderColor: "#dc2626",
            backgroundColor: "rgba(220, 38, 38, 0.08)",
            tension: 0.25,
            pointRadius: 2,
          },
          {
            label: "Avg °C",
            data: [],
            borderColor: "#2563eb",
            backgroundColor: "rgba(37, 99, 235, 0.08)",
            tension: 0.25,
            pointRadius: 2,
          },
          {
            label: "Min °C",
            data: [],
            borderColor: "#0284c7",
            backgroundColor: "rgba(2, 132, 199, 0.08)",
            tension: 0.25,
            pointRadius: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { maxTicksLimit: 8 } },
          y: { title: { display: true, text: "°C" } },
        },
        plugins: {
          legend: { position: "bottom" },
        },
      },
    });
  }

  function updateCharts(chartData) {
    if (!chartData || !state.charts.distribution) return;

    const wet = Number(chartData.distribution?.wet ?? 0);
    const dry = Number(chartData.distribution?.dry ?? 0);
    state.charts.distribution.data.datasets[0].data = [wet, dry];
    state.charts.distribution.update("none");

    const timeline = Array.isArray(chartData.timeline) ? chartData.timeline : [];
    const labels = timeline.map((row) => `#${row.id}`);
    const wetSeries = timeline.map((row) => (row.predicted_class === "WET" ? 1 : 0));
    const drySeries = timeline.map((row) => (row.predicted_class === "DRY" ? 1 : 0));

    state.charts.timeline.data.labels = labels;
    state.charts.timeline.data.datasets[0].data = wetSeries;
    state.charts.timeline.data.datasets[1].data = drySeries;
    state.charts.timeline.update("none");

    state.charts.temperature.data.labels = labels;
    state.charts.temperature.data.datasets[0].data = timeline.map((r) => r.max_temperature);
    state.charts.temperature.data.datasets[1].data = timeline.map((r) => r.average_temperature);
    state.charts.temperature.data.datasets[2].data = timeline.map((r) => r.min_temperature);
    state.charts.temperature.update("none");
  }

  function renderHistoryTable(historyPayload) {
    const items = historyPayload.items || [];
    const total = Number(historyPayload.total || 0);
    state.totalRecords = total;

    el.historySummary.textContent = `${total} prediction${total === 1 ? "" : "s"} recorded`;

    const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
    const currentPage = Math.min(state.page, totalPages - 1);
    state.page = currentPage;
    el.paginationInfo.textContent = `Page ${currentPage + 1} of ${totalPages}`;
    el.prevPageBtn.disabled = currentPage <= 0;
    el.nextPageBtn.disabled = currentPage >= totalPages - 1;

    if (items.length === 0) {
      el.historyTbody.innerHTML = `<tr class="empty-row"><td colspan="8">No predictions recorded yet.</td></tr>`;
      return;
    }

    el.historyTbody.innerHTML = items
      .map((item) => {
        const cls = String(item.predicted_class || "").toUpperCase();
        const pillClass = cls === "WET" ? "class-pill-wet" : "class-pill-dry";
        const confText =
          item.confidence !== null && item.confidence !== undefined
            ? `${Number(item.confidence).toFixed(1)}%`
            : "Unavailable";
        return `
          <tr>
            <td>#${item.id}</td>
            <td>${formatTimestamp(item.timestamp)}</td>
            <td><span class="class-pill ${pillClass}">${cls}</span></td>
            <td>${confText}</td>
            <td>${Number(item.min_temperature).toFixed(1)} °C</td>
            <td>${Number(item.max_temperature).toFixed(1)} °C</td>
            <td>${Number(item.average_temperature).toFixed(1)} °C</td>
            <td>${Number(item.inference_time_ms).toFixed(1)} ms</td>
          </tr>
        `;
      })
      .join("");
  }

  async function fetchJson(url, options) {
    const response = await fetch(url, options);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    return response.json();
  }

  async function refreshHistoryAndCharts() {
    try {
      const offset = state.page * PAGE_SIZE;
      const [historyData, chartsData] = await Promise.all([
        fetchJson(`/api/history?limit=${PAGE_SIZE}&offset=${offset}`),
        fetchJson(`/api/charts?limit=${CHART_LIMIT}`),
      ]);
      renderHistoryTable(historyData);
      updateCharts(chartsData);
    } catch (err) {
      console.error("Failed to load history/charts:", err);
    }
  }

  async function loadInitialState() {
    try {
      const [statusData, thermalData, predData, statsData] = await Promise.all([
        fetchJson("/api/status"),
        fetchJson("/api/thermal"),
        fetchJson("/api/prediction"),
        fetchJson("/api/statistics"),
      ]);
      updatePiStatus(true);
      if (statusData.roi) {
        state.roi = statusData.roi;
        updateRoiBadge();
      }
      updateCameraStatus(statusData.camera);
      updateModelStatus(statusData.model);
      if (thermalData.available && thermalData.frame) {
        renderThermalFrame(thermalData.frame);
      }
      updatePrediction(predData);
      updateStatistics(statsData);
    } catch (err) {
      console.error("Failed to fetch initial dashboard state:", err);
      updatePiStatus(false);
    }
    await refreshHistoryAndCharts();
  }

  function connectStream() {
    if (typeof window.EventSource === "undefined") return;
    const source = new window.EventSource("/api/stream");

    source.addEventListener("open", () => {
      state.sseConnected = true;
      updatePiStatus(true);
    });

    source.addEventListener("snapshot", (event) => {
      const data = JSON.parse(event.data);
      if (data.roi) {
        state.roi = data.roi;
        updateRoiBadge();
      }
      updateCameraStatus(data.camera);
      updateModelStatus(data.model);
      if (data.thermal) renderThermalFrame(data.thermal);
      if (data.prediction) updatePrediction(data.prediction);
      if (data.statistics) updateStatistics(data.statistics);
    });

    source.addEventListener("thermal", (event) => {
      const frame = JSON.parse(event.data);
      renderThermalFrame(frame);
    });

    source.addEventListener("camera_status", (event) => {
      const camera = JSON.parse(event.data);
      updateCameraStatus(camera);
    });

    source.addEventListener("prediction", (event) => {
      const data = JSON.parse(event.data);
      if (data.prediction) {
        updatePrediction({
          available: true,
          classification: data.prediction.predicted_class,
          prediction: data.prediction,
        });
      }
      if (data.statistics) {
        updateStatistics(data.statistics);
      }
      refreshHistoryAndCharts();
    });

    source.addEventListener("history_cleared", (event) => {
      const data = JSON.parse(event.data);
      state.page = 0;
      if (data.statistics) updateStatistics(data.statistics);
      refreshHistoryAndCharts();
    });

    source.addEventListener("heartbeat", (event) => {
      const data = JSON.parse(event.data);
      updatePiStatus(true);
      if (data.camera) updateCameraStatus(data.camera);
    });

    source.onerror = () => {
      state.sseConnected = false;
      updatePiStatus(false);
    };
  }

  function bindEvents() {
    if (el.roiBadge) {
      el.roiBadge.style.cursor = "pointer";
      el.roiBadge.title = "Click to toggle specimen ROI box overlay";
      el.roiBadge.addEventListener("click", () => {
        state.showRoi = !state.showRoi;
        el.roiBadge.style.opacity = state.showRoi ? "1" : "0.5";
        if (state.lastFrame) {
          renderThermalFrame(state.lastFrame);
        }
      });
    }

    el.refreshHistoryBtn.addEventListener("click", () => {
      refreshHistoryAndCharts();
    });

    el.prevPageBtn.addEventListener("click", () => {
      if (state.page > 0) {
        state.page -= 1;
        refreshHistoryAndCharts();
      }
    });

    el.nextPageBtn.addEventListener("click", () => {
      const totalPages = Math.max(1, Math.ceil(state.totalRecords / PAGE_SIZE));
      if (state.page < totalPages - 1) {
        state.page += 1;
        refreshHistoryAndCharts();
      }
    });

    el.clearHistoryBtn.addEventListener("click", () => {
      el.clearModal.classList.remove("hidden");
    });

    el.cancelClearBtn.addEventListener("click", () => {
      el.clearModal.classList.add("hidden");
    });

    el.clearModal.addEventListener("click", (event) => {
      if (event.target === el.clearModal) {
        el.clearModal.classList.add("hidden");
      }
    });

    el.confirmClearBtn.addEventListener("click", async () => {
      el.confirmClearBtn.disabled = true;
      try {
        await fetchJson("/api/history/clear", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ confirmed: true }),
        });
        state.page = 0;
        el.clearModal.classList.add("hidden");
        await loadInitialState();
      } catch (err) {
        console.error("Failed to clear history:", err);
      } finally {
        el.confirmClearBtn.disabled = false;
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    updateClock();
    setInterval(updateClock, 1000);
    initCharts();
    bindEvents();
    loadInitialState();
    connectStream();
  });
})();
