/* Non-Ideal Audio Filter Studio — Web Canvas & Web Audio Engine */

(() => {
  "use strict";

  const FAMILY_COLORS = {
    butterworth: "#5d63c4",
    cheby1: "#ea580c",
    cheby2: "#9333ea",
    elliptic: "#e11d48",
    bessel: "#16a34a",
    ideal: "#d97706",
  };

  const AUDIO_TICKS = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000];

  const PRESETS = {
    warm_lpf: { band: "lowpass", family: "butterworth", cutoff_hz: 750, low_cut_hz: 300, high_cut_hz: 3000, order: 4, rp_db: 1.0, rs_db: 40.0, zero_phase: false },
    bass_cut: { band: "highpass", family: "cheby1", cutoff_hz: 500, low_cut_hz: 300, high_cut_hz: 3000, order: 4, rp_db: 1.0, rs_db: 40.0, zero_phase: false },
    radio_bpf: { band: "bandpass", family: "elliptic", cutoff_hz: 1000, low_cut_hz: 350, high_cut_hz: 3200, order: 4, rp_db: 1.0, rs_db: 45.0, zero_phase: false },
    mid_scoop: { band: "bandstop", family: "cheby2", cutoff_hz: 1000, low_cut_hz: 600, high_cut_hz: 2400, order: 4, rp_db: 1.0, rs_db: 40.0, zero_phase: false },
    default: { band: "lowpass", family: "butterworth", cutoff_hz: 1200, low_cut_hz: 300, high_cut_hz: 3200, order: 4, rp_db: 1.0, rs_db: 40.0, zero_phase: false },
  };

  // Magma-inspired 256-color LUT for crisp spectrogram rendering
  const MAGMA_LUT = (() => {
    const stops = [
      [0.0, [14, 15, 32]],
      [0.2, [58, 30, 106]],
      [0.45, [136, 48, 128]],
      [0.7, [219, 86, 98]],
      [0.88, [250, 166, 92]],
      [1.0, [252, 246, 191]],
    ];
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let s0 = stops[0];
      let s1 = stops[stops.length - 1];
      for (let j = 0; j < stops.length - 1; j++) {
        if (t >= stops[j][0] && t <= stops[j + 1][0]) {
          s0 = stops[j];
          s1 = stops[j + 1];
          break;
        }
      }
      const f = s1[0] === s0[0] ? 0 : (t - s0[0]) / (s1[0] - s0[0]);
      lut[i * 3] = Math.round(s0[1][0] + (s1[1][0] - s0[1][0]) * f);
      lut[i * 3 + 1] = Math.round(s0[1][1] + (s1[1][1] - s0[1][1]) * f);
      lut[i * 3 + 2] = Math.round(s0[1][2] + (s1[1][2] - s0[1][2]) * f);
    }
    return lut;
  })();

  // ==================== APP STATE ====================
  let appState = null;
  let specData = null;
  let activeView = "bode";
  let abMode = "filtered";
  let loopEnabled = true;
  let volumePct = 100;
  let isMuted = false;
  let hoverBodeX = null;
  let hoverBarIdx = -1;
  let filterDebounce = null;
  let pendingReqId = 0;
  let specLoading = false;
  let rafId = null;
  let lastFrameTs = 0;
  let activeModalId = null;
  let lastFocusedBeforeModal = null;
  let retryHandler = null;
  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

  // ==================== WEB AUDIO ENGINE ====================
  const audio = {
    ctx: null,
    origBuf: null,
    filtBuf: null,
    srcOrig: null,
    srcFilt: null,
    gainOrig: null,
    gainFilt: null,
    gainMaster: null,
    isPlaying: false,
    offsetSec: 0,
    startedAt: 0,
    loadedVersion: -1,
    origVersion: -1,

    ensureCtx() {
      if (!this.ctx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        this.ctx = new AC();
        this.gainOrig = this.ctx.createGain();
        this.gainFilt = this.ctx.createGain();
        this.gainMaster = this.ctx.createGain();
        this.gainOrig.connect(this.gainMaster);
        this.gainFilt.connect(this.gainMaster);
        this.gainMaster.connect(this.ctx.destination);
        this.applyGains(true);
      }
      return this.ctx;
    },

    applyGains(immediate = false) {
      if (!this.ctx) return;
      const now = this.ctx.currentTime;
      const gO = abMode === "original" ? 1.0 : 0.0;
      const gF = abMode === "filtered" ? 1.0 : 0.0;
      const gM = isMuted ? 0.0 : volumePct / 100.0;
      if (immediate) {
        this.gainOrig.gain.setValueAtTime(gO, now);
        this.gainFilt.gain.setValueAtTime(gF, now);
        this.gainMaster.gain.setValueAtTime(gM, now);
      } else {
        this.gainOrig.gain.cancelScheduledValues(now);
        this.gainFilt.gain.cancelScheduledValues(now);
        this.gainOrig.gain.setValueAtTime(this.gainOrig.gain.value, now);
        this.gainFilt.gain.setValueAtTime(this.gainFilt.gain.value, now);
        this.gainOrig.gain.linearRampToValueAtTime(gO, now + 0.006);
        this.gainFilt.gain.linearRampToValueAtTime(gF, now + 0.006);
        this.gainMaster.gain.setTargetAtTime(gM, now, 0.015);
      }
    },

    async loadBuffers(version, reloadOrig = false) {
      const ctx = this.ensureCtx();
      const tasks = [];
      if (reloadOrig || !this.origBuf) {
        tasks.push(
          fetch(`/api/audio/original.wav?v=${version}`)
            .then((r) => r.arrayBuffer())
            .then((ab) => ctx.decodeAudioData(ab))
            .then((buf) => {
              this.origBuf = buf;
              this.origVersion = version;
            })
        );
      }
      tasks.push(
        fetch(`/api/audio/filtered.wav?v=${version}`)
          .then((r) => r.arrayBuffer())
          .then((ab) => ctx.decodeAudioData(ab))
          .then((buf) => {
            this.filtBuf = buf;
            this.loadedVersion = version;
          })
      );
      await Promise.all(tasks);
      if (this.isPlaying) {
        const cur = this.getCurrentTime();
        this.stopNodes();
        this.startNodes(cur);
      }
    },

    stopNodes() {
      for (const s of [this.srcOrig, this.srcFilt]) {
        if (s) {
          try {
            s.onended = null;
            s.stop();
            s.disconnect();
          } catch (_) {
            /* ignore */
          }
        }
      }
      this.srcOrig = null;
      this.srcFilt = null;
    },

    startNodes(fromSec) {
      if (!this.origBuf || !this.filtBuf) return;
      const ctx = this.ensureCtx();
      const dur = this.origBuf.duration || 1;
      const offset = ((fromSec % dur) + dur) % dur;

      const sO = ctx.createBufferSource();
      const sF = ctx.createBufferSource();
      sO.buffer = this.origBuf;
      sF.buffer = this.filtBuf;
      sO.loop = loopEnabled;
      sF.loop = loopEnabled;
      sO.connect(this.gainOrig);
      sF.connect(this.gainFilt);

      sF.onended = () => {
        if (this.isPlaying && !loopEnabled && this.srcFilt === sF) {
          this.isPlaying = false;
          this.offsetSec = 0;
          stopAnimLoop();
          updatePlayButtons();
          updateTimeUI();
          drawPlayheads();
          setStatus("Playback finished.");
        }
      };

      const startTime = ctx.currentTime + 0.01;
      sO.start(startTime, offset);
      sF.start(startTime, offset);
      this.srcOrig = sO;
      this.srcFilt = sF;
      this.offsetSec = offset;
      this.startedAt = startTime;
      this.applyGains(true);
    },

    async togglePlay() {
      if (!appState) return;
      const ctx = this.ensureCtx();
      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      if (this.isPlaying) {
        this.offsetSec = this.getCurrentTime();
        this.stopNodes();
        this.isPlaying = false;
        stopAnimLoop();
        updatePlayButtons();
        setStatus("Playback paused.");
      } else {
        try {
          if (!this.origBuf || this.loadedVersion !== appState.audio_version) {
            setStatus("Buffering audio...");
            await this.loadBuffers(appState.audio_version, !this.origBuf);
          }
          clearAlert();
          this.isPlaying = true;
          this.startNodes(this.offsetSec);
          startAnimLoop();
          updatePlayButtons();
          setStatus(abMode === "original" ? "Playing: Original (A)" : "Playing: Filtered (B)");
        } catch (err) {
          this.isPlaying = false;
          stopAnimLoop();
          updatePlayButtons();
          setStatus(`Playback error: ${err.message}`);
          showAlert(`Could not load audio buffers: ${err.message}`, () => this.togglePlay());
        }
      }
    },

    stop() {
      this.stopNodes();
      this.isPlaying = false;
      this.offsetSec = 0;
      stopAnimLoop();
      updatePlayButtons();
      updateTimeUI();
      setStatus("Playback stopped.");
      drawPlayheads();
    },

    seekFraction(frac) {
      const dur = this.getDuration();
      const target = Math.max(0, Math.min(dur, frac * dur));
      this.offsetSec = target;
      if (this.isPlaying) {
        this.stopNodes();
        this.startNodes(target);
      }
      updateTimeUI();
      drawPlayheads();
    },

    getDuration() {
      if (this.origBuf) return this.origBuf.duration;
      return appState ? appState.track.duration_sec : 6.0;
    },

    getCurrentTime() {
      const dur = this.getDuration();
      if (!this.isPlaying || !this.ctx) return this.offsetSec;
      const elapsed = Math.max(0, this.ctx.currentTime - this.startedAt);
      const pos = this.offsetSec + elapsed;
      if (loopEnabled && dur > 0) return pos % dur;
      return Math.min(dur, pos);
    },

    setLoop(enabled) {
      loopEnabled = enabled;
      if (this.srcOrig) this.srcOrig.loop = enabled;
      if (this.srcFilt) this.srcFilt.loop = enabled;
    },
  };

  // ==================== HELPERS ====================
  const $ = (id) => document.getElementById(id);

  function hzToSlider(hz, fmin, fmax) {
    const c = Math.max(fmin, Math.min(fmax, hz));
    return (Math.log10(c) - Math.log10(fmin)) / (Math.log10(fmax) - Math.log10(fmin));
  }

  function sliderToHz(pos, fmin, fmax) {
    const p = Math.max(0, Math.min(1, pos));
    return Math.pow(10, Math.log10(fmin) + p * (Math.log10(fmax) - Math.log10(fmin)));
  }

  function fmtFreq(hz) {
    if (hz >= 1000) return `${(hz / 1000).toFixed(2)} kHz`;
    return `${Math.round(hz)} Hz`;
  }

  function fmtTickHz(hz) {
    if (hz >= 1000) {
      const k = hz / 1000;
      return Math.abs(k - Math.round(k)) < 0.01 ? `${Math.round(k)}k` : `${k.toFixed(1)}k`;
    }
    return `${Math.round(hz)}`;
  }

  function fmtTime(sec) {
    const s = Math.max(0, Math.round(sec));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function parseFreqHz(raw) {
    const m = raw.trim().toLowerCase().replace(",", ".").match(/^([0-9]+(?:\.[0-9]+)?)\s*(khz|k|hz)?$/);
    if (!m) return null;
    let v = parseFloat(m[1]);
    if (m[2] === "k" || m[2] === "khz") v *= 1000;
    return v;
  }

  function setStatus(msg) {
    $("statusBanner").textContent = msg;
  }

  function setBusy(busy) {
    const area = $("canvasArea");
    if (area) area.setAttribute("aria-busy", String(Boolean(busy)));
  }

  function showAlert(msg, onRetry = null) {
    retryHandler = onRetry;
    $("studioAlertText").textContent = msg;
    $("retryBootBtn").hidden = !onRetry;
    $("studioAlertBanner").hidden = false;
  }

  function clearAlert() {
    retryHandler = null;
    $("studioAlertBanner").hidden = true;
    $("studioAlertText").textContent = "";
  }

  function drawCanvasMessage(canvasId, message) {
    const el = $(canvasId);
    if (!el) return;
    const { ctx, w, h } = prepCanvas(el);
    ctx.fillStyle = "#fafbfd";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#556175";
    ctx.font = "12px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(message, w / 2, h / 2);
  }

  function prepCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(10, Math.round(rect.width));
    const h = Math.max(10, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  // ==================== API CALLS ====================
  async function apiGet(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }

  async function apiPost(url, payload) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Request failed");
    return data;
  }

  async function syncFilterToServer(immediate = false) {
    if (!appState) return;
    const run = async () => {
      const reqId = ++pendingReqId;
      const body = {
        config: appState.config,
        show_ideal: appState.view_options.show_ideal,
        compare_all: appState.view_options.compare_all,
        phase_mode: appState.view_options.phase_mode,
        spec_scale: appState.view_options.spec_scale,
      };
      setStatus("Filtering...");
      try {
        const next = await apiPost("/api/filter", body);
        if (reqId !== pendingReqId) return;
        appState = next;
        specData = null;
        clearAlert();
        renderAllUI();
        if (activeView === "spectrogram") {
          await loadSpectrogram();
        }
        if (audio.isPlaying) {
          audio.loadBuffers(appState.audio_version, false).catch((err) => {
            setStatus(`Buffer update failed: ${err.message}`);
            showAlert(`Audio buffer refresh failed: ${err.message}`, () => syncFilterToServer(true));
          });
        }
        setStatus(`Updated · ${appState.metrics.cutoff_summary}`);
      } catch (err) {
        setStatus(`Error: ${err.message}`);
        showAlert(`Filter update failed: ${err.message}`, () => syncFilterToServer(true));
      }
    };

    if (filterDebounce) clearTimeout(filterDebounce);
    if (immediate) {
      run();
    } else {
      filterDebounce = setTimeout(run, 45);
    }
  }

  async function loadSpectrogram() {
    if (!appState) return;
    const scale = appState.view_options.spec_scale || "log";
    specLoading = true;
    setBusy(true);
    setStatus("Computing spectrogram...");
    drawSpectrograms();
    try {
      specData = await apiGet(`/api/spectrogram?scale=${encodeURIComponent(scale)}&v=${appState.audio_version}`);
      specLoading = false;
      setBusy(false);
      clearAlert();
      drawSpectrograms();
      setStatus("Ready");
    } catch (err) {
      specLoading = false;
      setBusy(false);
      setStatus(`Spectrogram error: ${err.message}`);
      showAlert(`Could not compute spectrogram: ${err.message}`, () => loadSpectrogram());
      drawSpectrograms();
    }
  }

  // ==================== UI RENDERING ====================
  function populateCatalogOnce() {
    const demoSel = $("demoSelect");
    if (demoSel.options.length === 0) {
      for (const d of appState.catalog.demos) {
        const opt = document.createElement("option");
        opt.value = d.key;
        opt.textContent = d.label;
        demoSel.appendChild(opt);
      }
      const localOpt = document.createElement("option");
      localOpt.value = "__local__";
      localOpt.textContent = "Local Audio File";
      demoSel.appendChild(localOpt);
    }

    const famSel = $("familySelect");
    if (famSel.options.length === 0) {
      for (const f of appState.catalog.families) {
        const opt = document.createElement("option");
        opt.value = f.key;
        opt.textContent = f.label;
        famSel.appendChild(opt);
      }
    }
  }

  function updatePlayButtons() {
    const cta = $("playCtaBtn");
    const lbl = $("playCtaLabel");
    const icon = $("playCtaIcon");
    const dockBtn = $("dockPlayBtn");
    if (audio.isPlaying) {
      cta.classList.add("is-playing");
      lbl.textContent = "Pause Audio";
      icon.innerHTML = '<rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/>';
      dockBtn.textContent = "⏸";
      dockBtn.setAttribute("aria-label", "Pause audio");
    } else {
      cta.classList.remove("is-playing");
      lbl.textContent = "Play Audio";
      icon.innerHTML = '<polygon points="6 4 20 12 6 20 6 4"/>';
      dockBtn.textContent = "▶";
      dockBtn.setAttribute("aria-label", "Play audio");
    }
  }

  function updateClipIndicators() {
    if (!appState) return;
    const m = appState.metrics;
    const activePeak = abMode === "original" ? m.peak_in : m.peak_out;
    const livePeak = isMuted ? 0 : activePeak * (volumePct / 100);
    const liveClip = livePeak > 1.0;

    const pill = $("clipBadge");
    pill.textContent = liveClip ? "CLIP" : "SAFE";
    pill.classList.toggle("is-clip", liveClip);

    const card = $("mPeakCard");
    const dot = $("mClipDot");
    const sub = $("mClipSub");
    card.classList.toggle("is-clip", m.clipping_risk);
    dot.classList.toggle("is-clip", m.clipping_risk);
    dot.textContent = m.clipping_risk ? "!" : "OK";
    sub.textContent = m.clipping_risk
      ? "Peak > 1.0: keep Normalize on Export"
      : "Stereo peak headroom safe";
  }

  function renderAllUI() {
    if (!appState) return;
    populateCatalogOnce();

    const { track, config, metrics, view_options, catalog } = appState;

    // Header
    $("demoSelect").value = track.demo_key || "__local__";
    const chStr = track.channels === 2 ? "Stereo" : `${track.channels} ch`;
    const metaCore = `${(track.sample_rate / 1000).toFixed(1)} kHz · ${chStr} · ${track.duration_sec.toFixed(1)} s`;
    $("trackMetaText").textContent = track.demo_key ? metaCore : `${track.name} · ${metaCore}`;

    // Sidebar Band & Family
    document.querySelectorAll(".band-btn").forEach((b) => {
      const isAct = b.dataset.band === config.band;
      b.classList.toggle("active", isAct);
      b.setAttribute("aria-checked", String(isAct));
    });
    $("familySelect").value = config.family;
    const famInfo = catalog.families.find((f) => f.key === config.family);
    $("familyDesc").textContent = famInfo ? famInfo.description : "";

    // Progressive disclosure of parameters
    const isSingle = config.band === "lowpass" || config.band === "highpass";
    $("cutoffBlock").hidden = !isSingle;
    $("bandBlock").hidden = isSingle;
    $("orderBlock").hidden = config.family === "ideal";
    $("rpBlock").hidden = !(config.family === "cheby1" || config.family === "elliptic");
    $("rsBlock").hidden = !(config.family === "cheby2" || config.family === "elliptic");

    // Sliders & numeric entries
    $("cutoffSlider").value = hzToSlider(config.cutoff_hz, track.fmin_hz, track.fmax_hz);
    $("lowSlider").value = hzToSlider(config.low_cut_hz, track.fmin_hz, track.fmax_hz);
    $("highSlider").value = hzToSlider(config.high_cut_hz, track.fmin_hz, track.fmax_hz);
    $("orderSlider").value = config.order;
    $("rpSlider").value = config.rp_db;
    $("rsSlider").value = config.rs_db;

    if (document.activeElement !== $("cutoffInput")) $("cutoffInput").value = fmtFreq(config.cutoff_hz);
    if (document.activeElement !== $("lowInput")) $("lowInput").value = fmtFreq(config.low_cut_hz);
    if (document.activeElement !== $("highInput")) $("highInput").value = fmtFreq(config.high_cut_hz);
    if (document.activeElement !== $("orderInput")) $("orderInput").value = String(config.order);
    if (document.activeElement !== $("rpInput")) $("rpInput").value = `${config.rp_db.toFixed(1)} dB`;
    if (document.activeElement !== $("rsInput")) $("rsInput").value = `${Math.round(config.rs_db)} dB`;

    // Toggles
    const isIdeal = config.family === "ideal";
    $("zeroPhaseToggle").checked = config.zero_phase;
    $("zeroPhaseToggle").disabled = isIdeal;
    $("zeroPhaseRow").classList.toggle("is-disabled", isIdeal);

    $("showIdealToggle").checked = view_options.show_ideal;
    $("showIdealToggle").disabled = isIdeal;
    $("showIdealRow").classList.toggle("is-disabled", isIdeal);

    $("compareAllToggle").checked = view_options.compare_all;
    $("loopToggle").checked = loopEnabled;

    // Nav badge & active pills
    const effOrd = metrics.effective_order == null ? "FFT" : `N=${metrics.effective_order}`;
    $("navOrderBadge").textContent = effOrd;

    const bandMap = { lowpass: "LPF", highpass: "HPF", bandpass: "BPF", bandstop: "BSF" };
    $("pillBand").textContent = bandMap[config.band] || config.band.toUpperCase();
    $("pillFamily").textContent = famInfo ? famInfo.label : config.family;
    $("pillCutoff").textContent = isSingle
      ? `fc = ${fmtFreq(config.cutoff_hz)}`
      : `${fmtFreq(config.low_cut_hz)} – ${fmtFreq(config.high_cut_hz)}`;
    $("pillMode").textContent = isIdeal ? "FFT Brick-Wall" : config.zero_phase ? "Zero-Phase (2×)" : "Causal";

    // Metric Cards
    $("mOrderDot").textContent = metrics.effective_order == null ? "∞" : String(metrics.effective_order);
    $("mCutoffVal").textContent = isSingle ? fmtFreq(config.cutoff_hz) : `${fmtFreq(config.low_cut_hz)}–${fmtFreq(config.high_cut_hz)}`;
    $("mOrderSub").textContent = isIdeal
      ? "FFT Brick-Wall · Zero-Phase"
      : `Effective Order: ${metrics.effective_order} · ${config.zero_phase ? "Zero-Phase" : "Causal"}`;

    $("mRmsVal").textContent = `${metrics.output_rms_db.toFixed(1)} dBFS`;
    const sign = metrics.energy_change_db >= 0 ? "+" : "";
    $("mRmsSub").textContent = `Input ${metrics.input_rms_db.toFixed(1)} dBFS (${sign}${metrics.energy_change_db.toFixed(1)} dB)`;

    $("mAttenVal").textContent = `${metrics.stopband_attenuation_db.toFixed(1)} dB Atten`;
    $("mRippleSub").textContent = `Passband Ripple: ${metrics.passband_ripple_db.toFixed(2)} dB`;

    $("mPeakVal").textContent = `${metrics.peak_in.toFixed(2)} → ${metrics.peak_out.toFixed(2)}`;
    updateClipIndicators();

    // Plot headers & pill switches
    const bandLabel = catalog.bands.find((b) => b.key === config.band)?.label || config.band;
    const ordTag = isIdeal
      ? "FFT Brick-Wall"
      : config.zero_phase
      ? `Order ${config.order}, Eff. ${config.order * 2} Zero-Phase`
      : `Order ${config.order}`;
    $("bodeTitle").textContent = `Frequency Response: ${bandLabel} | ${famInfo?.label || config.family} (${ordTag})`;
    if (hoverBodeX === null) {
      $("bodeReadout").textContent = "Hover curve to inspect exact magnitude and frequency";
    }
    $("spectrumTitle").textContent = `Frequency Spectrum: ${bandLabel}`;
    $("specFiltTitle").textContent = `Filtered Spectrogram: ${bandLabel} | ${famInfo?.label || config.family}`;
    $("specOrigTitle").textContent = `Original Signal Spectrogram (${view_options.spec_scale === "linear" ? "Linear Scale" : "Log Scale"})`;

    $("phaseTitle").textContent =
      view_options.phase_mode === "group_delay"
        ? "Group Delay: Passband & Transition (> -25 dB)"
        : "Unwrapped Phase Response";
    $("phaseReadout").textContent =
      view_options.phase_mode === "group_delay"
        ? "Flat group delay preserves musical transients"
        : isIdeal || config.zero_phase
        ? "0° linear / zero phase shift across all frequencies"
        : "Causal phase shift vs. frequency";

    document.querySelectorAll("[data-phase]").forEach((b) => {
      const isAct = b.dataset.phase === view_options.phase_mode;
      b.classList.toggle("active", isAct);
      b.setAttribute("aria-checked", String(isAct));
    });
    document.querySelectorAll("[data-specscale]").forEach((b) => {
      const isAct = b.dataset.specscale === view_options.spec_scale;
      b.classList.toggle("active", isAct);
      b.setAttribute("aria-checked", String(isAct));
    });

    // Bode Legend
    const leg = $("bodeLegend");
    leg.innerHTML = "";
    const addLeg = (color, label, dashed = false) => {
      const sp = document.createElement("span");
      sp.className = "leg-item";
      sp.innerHTML = `<i class="leg-swatch" style="background:${color};${dashed ? "border-top:2px dashed " + color + ";background:transparent;height:0" : ""}"></i>${label}`;
      leg.appendChild(sp);
    };
    if (view_options.show_ideal && !isIdeal) {
      addLeg(FAMILY_COLORS.ideal, "Ideal", true);
    }
    if (view_options.compare_all) {
      for (const f of catalog.families) {
        if (f.key !== "ideal") addLeg(FAMILY_COLORS[f.key], f.label.split(" ")[0]);
      }
    } else {
      addLeg(FAMILY_COLORS[config.family] || "#5d63c4", famInfo?.label || config.family);
    }

    updateTimeUI();
    drawActiveView();
    drawBarVisualizer();
  }

  function updateTimeUI() {
    const cur = audio.getCurrentTime();
    const dur = audio.getDuration();
    $("timeReadout").textContent = `${fmtTime(cur)} / ${fmtTime(dur)}`;
    const barWrap = $("barDockWrap");
    if (barWrap) {
      const pct = dur > 0 ? Math.round((cur / dur) * 100) : 0;
      barWrap.setAttribute("aria-valuenow", String(pct));
      barWrap.setAttribute("aria-valuetext", `${fmtTime(cur)} of ${fmtTime(dur)}`);
    }
  }

  // ==================== CANVAS DRAWING ====================
  function drawLogGrid(ctx, pad, plotW, plotH, fmin, fmax, yTicks, yMin, yMax, yFmt) {
    const logMin = Math.log10(fmin);
    const logMax = Math.log10(fmax);
    const xOf = (f) => pad.l + ((Math.log10(Math.max(fmin, f)) - logMin) / (logMax - logMin)) * plotW;
    const yOf = (y) => pad.t + (1 - (y - yMin) / (yMax - yMin)) * plotH;

    // Plot background
    ctx.fillStyle = "#fafbfd";
    ctx.fillRect(pad.l, pad.t, plotW, plotH);

    // Horizontal grid
    ctx.font = "11px Consolas, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const yt of yTicks) {
      const y = yOf(yt);
      if (y < pad.t - 1 || y > pad.t + plotH + 1) continue;
      ctx.strokeStyle = "#e8ecf5";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + plotW, y);
      ctx.stroke();
      ctx.fillStyle = "#556175";
      ctx.fillText(yFmt ? yFmt(yt) : String(yt), pad.l - 7, y);
    }

    // Vertical log frequency ticks
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const ft of AUDIO_TICKS) {
      if (ft < fmin * 0.99 || ft > fmax * 1.01) continue;
      const x = xOf(ft);
      ctx.strokeStyle = "#e8ecf5";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + plotH);
      ctx.stroke();
      ctx.fillStyle = "#556175";
      ctx.fillText(fmtTickHz(ft), x, pad.t + plotH + 6);
    }

    // Border frame
    ctx.strokeStyle = "#dfe5f0";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.l, pad.t, plotW, plotH);

    return { xOf, yOf };
  }

  function drawStopbandAndCutoffs(ctx, cfg, xOf, pad, plotW, plotH, fmin, fmax, drawPills = true) {
    const spans = [];
    if (cfg.band === "lowpass") spans.push([cfg.cutoff_hz, fmax]);
    else if (cfg.band === "highpass") spans.push([fmin, cfg.cutoff_hz]);
    else if (cfg.band === "bandpass") {
      spans.push([fmin, cfg.low_cut_hz]);
      spans.push([cfg.high_cut_hz, fmax]);
    } else if (cfg.band === "bandstop") {
      spans.push([cfg.low_cut_hz, cfg.high_cut_hz]);
    }

    ctx.fillStyle = "rgba(229, 72, 99, 0.085)";
    for (const [lo, hi] of spans) {
      const x0 = xOf(lo);
      const x1 = xOf(hi);
      if (x1 > x0) {
        ctx.fillRect(x0, pad.t, x1 - x0, plotH);
        if (x1 - x0 > 74) {
          ctx.fillStyle = "#a41d37";
          ctx.font = "bold 9.5px Segoe UI, sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          ctx.fillText("STOPBAND", (x0 + x1) * 0.5, pad.t + 6);
          ctx.fillStyle = "rgba(229, 72, 99, 0.085)";
        }
      }
    }

    const cutoffs = cfg.band === "lowpass" || cfg.band === "highpass" ? [cfg.cutoff_hz] : [cfg.low_cut_hz, cfg.high_cut_hz];
    for (const fc of cutoffs) {
      const x = xOf(fc);
      ctx.save();
      ctx.strokeStyle = "rgba(229, 72, 99, 0.78)";
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + plotH);
      ctx.stroke();
      ctx.restore();

      if (drawPills) {
        const label = fmtFreq(fc);
        ctx.font = "bold 10px Consolas, monospace";
        const tw = ctx.measureText(label).width + 10;
        const bx = Math.max(pad.l + 2, Math.min(pad.l + plotW - tw - 2, x - tw / 2));
        const by = pad.t + plotH - 22;
        ctx.fillStyle = "#2c323d";
        ctx.beginPath();
        ctx.roundRect(bx, by, tw, 18, 4);
        ctx.fill();
        ctx.fillStyle = "#ffffff";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, bx + tw / 2, by + 9);
      }
    }
  }

  function plotSeries(ctx, xs, ys, xOf, yOf, pad, plotH, color, width, dashed = false, alpha = 1.0) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, ctx.canvas.width, plotH);
    ctx.clip();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.globalAlpha = alpha;
    if (dashed) ctx.setLineDash([6, 4]);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < xs.length; i++) {
      const yv = ys[i];
      if (yv == null || !Number.isFinite(yv)) {
        started = false;
        continue;
      }
      const px = xOf(xs[i]);
      const py = yOf(yv);
      if (!started) {
        ctx.moveTo(px, py);
        started = true;
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawBode() {
    if (!appState) return;
    const { bode, config, view_options } = appState;
    const fmin = bode.freqs[0] || 20;
    const fmax = bode.freqs[bode.freqs.length - 1] || 20000;

    // 1. Magnitude Canvas
    const magC = prepCanvas($("bodeMagCanvas"));
    const pad = { l: 48, r: 16, t: 10, b: 24 };
    const plotW = magC.w - pad.l - pad.r;
    const plotH = magC.h - pad.t - pad.b;
    const { xOf, yOf } = drawLogGrid(magC.ctx, pad, plotW, plotH, fmin, fmax, [0, -20, -40, -60, -80], -85, 6);

    drawStopbandAndCutoffs(magC.ctx, config, xOf, pad, plotW, plotH, fmin, fmax, true);

    // -3 dB line
    const y3 = yOf(-3);
    magC.ctx.save();
    magC.ctx.strokeStyle = "#94a3b8";
    magC.ctx.setLineDash([4, 3]);
    magC.ctx.lineWidth = 1;
    magC.ctx.beginPath();
    magC.ctx.moveTo(pad.l, y3);
    magC.ctx.lineTo(pad.l + plotW, y3);
    magC.ctx.stroke();
    magC.ctx.restore();
    magC.ctx.fillStyle = "#5c677d";
    magC.ctx.font = "bold 10px Consolas, monospace";
    magC.ctx.textAlign = "left";
    magC.ctx.textBaseline = "top";
    magC.ctx.fillText("-3 dB", pad.l + 6, y3 + 4);

    if (view_options.show_ideal && config.family !== "ideal") {
      plotSeries(magC.ctx, bode.freqs, bode.ideal_db, xOf, yOf, pad, plotH, FAMILY_COLORS.ideal, 1.7, true, 0.9);
    }

    if (view_options.compare_all) {
      for (const [fam, data] of Object.entries(bode.compare)) {
        const isSel = fam === config.family;
        plotSeries(magC.ctx, bode.freqs, data.mag_db, xOf, yOf, pad, plotH, FAMILY_COLORS[fam], isSel ? 2.6 : 1.35, false, isSel ? 1.0 : 0.72);
      }
      if (config.family === "ideal") {
        plotSeries(magC.ctx, bode.freqs, bode.mag_db, xOf, yOf, pad, plotH, FAMILY_COLORS.ideal, 2.6, true, 1.0);
      }
    } else {
      plotSeries(magC.ctx, bode.freqs, bode.mag_db, xOf, yOf, pad, plotH, FAMILY_COLORS[config.family] || "#5d63c4", 2.5, config.family === "ideal", 1.0);
    }

    // Hover crosshair
    if (hoverBodeX !== null && hoverBodeX >= pad.l && hoverBodeX <= pad.l + plotW) {
      const frac = (hoverBodeX - pad.l) / plotW;
      const hz = sliderToHz(frac, fmin, fmax);
      let bestI = 0;
      let bestD = Infinity;
      for (let i = 0; i < bode.freqs.length; i++) {
        const d = Math.abs(bode.freqs[i] - hz);
        if (d < bestD) {
          bestD = d;
          bestI = i;
        }
      }
      const db = bode.mag_db[bestI];
      magC.ctx.strokeStyle = "rgba(93, 99, 196, 0.45)";
      magC.ctx.lineWidth = 1;
      magC.ctx.beginPath();
      magC.ctx.moveTo(hoverBodeX, pad.t);
      magC.ctx.lineTo(hoverBodeX, pad.t + plotH);
      magC.ctx.stroke();
      if (db != null) {
        const py = yOf(Math.max(-85, Math.min(6, db)));
        magC.ctx.fillStyle = "#5d63c4";
        magC.ctx.beginPath();
        magC.ctx.arc(hoverBodeX, py, 4, 0, Math.PI * 2);
        magC.ctx.fill();
        $("bodeReadout").textContent = `${fmtFreq(bode.freqs[bestI])}  ·  ${db.toFixed(1)} dB`;
      }
    }

    // 2. Phase / Group Delay Canvas
    const phC = prepCanvas($("bodePhaseCanvas"));
    const pPad = { l: 48, r: 16, t: 10, b: 24 };
    const pW = phC.w - pPad.l - pPad.r;
    const pH = phC.h - pPad.t - pPad.b;

    const isGd = view_options.phase_mode === "group_delay";
    const seriesList = [];
    if (view_options.compare_all) {
      for (const [fam, data] of Object.entries(bode.compare)) {
        seriesList.push({
          ys: isGd ? data.gd_ms : data.phase_deg,
          color: FAMILY_COLORS[fam],
          width: fam === config.family ? 2.4 : 1.25,
          alpha: fam === config.family ? 1.0 : 0.72,
        });
      }
    } else {
      seriesList.push({
        ys: isGd ? bode.gd_ms : bode.phase_deg,
        color: FAMILY_COLORS[config.family] || "#5d63c4",
        width: 2.3,
        alpha: 1.0,
      });
    }

    const vals = [];
    for (const s of seriesList) {
      for (const v of s.ys) if (v != null && Number.isFinite(v)) vals.push(v);
    }

    let yMin, yMax, yTicks;
    if (isGd) {
      const maxV = vals.length ? Math.max(...vals) : 4;
      const minV = vals.length ? Math.min(...vals) : 0;
      yMin = Math.min(-0.5, Math.max(-4, minV - 0.5));
      yMax = Math.max(3, Math.min(80, maxV * 1.15 + 0.5));
      const step = yMax > 25 ? 10 : yMax > 10 ? 5 : 1;
      yTicks = [];
      for (let v = 0; v <= yMax; v += step) yTicks.push(v);
    } else {
      const maxV = vals.length ? Math.max(...vals) : 0;
      const minV = vals.length ? Math.min(...vals) : 0;
      if (Math.abs(maxV - minV) < 1e-3) {
        yMin = -180;
        yMax = 180;
        yTicks = [-180, -90, 0, 90, 180];
      } else {
        yMin = Math.floor((minV - 15) / 90) * 90;
        yMax = Math.ceil((maxV + 15) / 90) * 90;
        const step = yMax - yMin > 540 ? 180 : 90;
        yTicks = [];
        for (let v = yMin; v <= yMax; v += step) yTicks.push(v);
      }
    }

    const pGrid = drawLogGrid(phC.ctx, pPad, pW, pH, fmin, fmax, yTicks, yMin, yMax);
    drawStopbandAndCutoffs(phC.ctx, config, pGrid.xOf, pPad, pW, pH, fmin, fmax, false);

    for (const s of seriesList) {
      plotSeries(phC.ctx, bode.freqs, s.ys, pGrid.xOf, pGrid.yOf, pPad, pH, s.color, s.width, false, s.alpha);
    }
  }

  function drawWaveformAndSpectrum() {
    if (!appState) return;
    const { waveform, spectrum, config, track } = appState;

    // 1. Waveform
    const wc = prepCanvas($("waveformCanvas"));
    const pad = { l: 48, r: 16, t: 10, b: 24 };
    const wW = wc.w - pad.l - pad.r;
    const wH = wc.h - pad.t - pad.b;
    const midY = pad.t + wH * 0.5;

    wc.ctx.fillStyle = "#fafbfd";
    wc.ctx.fillRect(pad.l, pad.t, wW, wH);

    // Grid & time ticks
    wc.ctx.strokeStyle = "#e8ecf5";
    wc.ctx.lineWidth = 1;
    for (const frac of [0, 0.25, 0.5, 0.75, 1]) {
      const y = pad.t + frac * wH;
      wc.ctx.beginPath();
      wc.ctx.moveTo(pad.l, y);
      wc.ctx.lineTo(pad.l + wW, y);
      wc.ctx.stroke();
    }
    const dur = track.duration_sec || 1;
    wc.ctx.font = "11px Consolas, monospace";
    wc.ctx.fillStyle = "#556175";
    wc.ctx.textAlign = "center";
    wc.ctx.textBaseline = "top";
    const steps = 6;
    for (let i = 0; i <= steps; i++) {
      const t = (dur * i) / steps;
      const x = pad.l + (wW * i) / steps;
      wc.ctx.fillText(`${t.toFixed(1)}s`, x, pad.t + wH + 6);
    }

    const peak = Math.max(
      0.1,
      ...waveform.orig_max.map(Math.abs),
      ...waveform.filt_max.map(Math.abs)
    ) * 1.1;

    const drawEnv = (mins, maxs, fill, stroke) => {
      const n = mins.length;
      if (!n) return;
      wc.ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = pad.l + (i / (n - 1)) * wW;
        const y = midY - (maxs[i] / peak) * (wH * 0.48);
        if (i === 0) wc.ctx.moveTo(x, y);
        else wc.ctx.lineTo(x, y);
      }
      for (let i = n - 1; i >= 0; i--) {
        const x = pad.l + (i / (n - 1)) * wW;
        const y = midY - (mins[i] / peak) * (wH * 0.48);
        wc.ctx.lineTo(x, y);
      }
      wc.ctx.closePath();
      wc.ctx.fillStyle = fill;
      wc.ctx.fill();
      wc.ctx.strokeStyle = stroke;
      wc.ctx.lineWidth = 0.8;
      wc.ctx.stroke();
    };

    drawEnv(waveform.orig_min, waveform.orig_max, "rgba(154, 164, 184, 0.30)", "rgba(130, 142, 165, 0.65)");
    drawEnv(waveform.filt_min, waveform.filt_max, "rgba(93, 99, 196, 0.42)", "#5d63c4");

    wc.ctx.strokeStyle = "#dfe5f0";
    wc.ctx.strokeRect(pad.l, pad.t, wW, wH);

    // Playhead
    const phX = pad.l + (audio.getCurrentTime() / dur) * wW;
    wc.ctx.strokeStyle = "#1c8d5d";
    wc.ctx.lineWidth = 2;
    wc.ctx.beginPath();
    wc.ctx.moveTo(phX, pad.t);
    wc.ctx.lineTo(phX, pad.t + wH);
    wc.ctx.stroke();

    // 2. Welch PSD Spectrum
    const sc = prepCanvas($("spectrumCanvas"));
    const sPad = { l: 48, r: 16, t: 10, b: 24 };
    const sW = sc.w - sPad.l - sPad.r;
    const sH = sc.h - sPad.t - sPad.b;
    const fmin = spectrum.freqs[0] || 20;
    const fmax = spectrum.freqs[spectrum.freqs.length - 1] || 20000;
    const sGrid = drawLogGrid(sc.ctx, sPad, sW, sH, fmin, fmax, [0, -20, -40, -60, -80], -95, 5);

    drawStopbandAndCutoffs(sc.ctx, config, sGrid.xOf, sPad, sW, sH, fmin, fmax, true);
    plotSeries(sc.ctx, spectrum.freqs, spectrum.orig_db, sGrid.xOf, sGrid.yOf, sPad, sH, "#94a3b8", 1.5, false, 0.85);

    // Filled filtered PSD
    if (spectrum.freqs.length > 1) {
      sc.ctx.save();
      sc.ctx.beginPath();
      sc.ctx.rect(sPad.l, sPad.t, sW, sH);
      sc.ctx.clip();
      sc.ctx.beginPath();
      sc.ctx.moveTo(sGrid.xOf(spectrum.freqs[0]), sGrid.yOf(-95));
      for (let i = 0; i < spectrum.freqs.length; i++) {
        sc.ctx.lineTo(sGrid.xOf(spectrum.freqs[i]), sGrid.yOf(Math.max(-95, spectrum.filt_db[i])));
      }
      sc.ctx.lineTo(sGrid.xOf(spectrum.freqs[spectrum.freqs.length - 1]), sGrid.yOf(-95));
      sc.ctx.closePath();
      sc.ctx.fillStyle = "rgba(93, 99, 196, 0.14)";
      sc.ctx.fill();
      sc.ctx.restore();
    }
    plotSeries(sc.ctx, spectrum.freqs, spectrum.filt_db, sGrid.xOf, sGrid.yOf, sPad, sH, "#5d63c4", 2.0, false, 1.0);
  }

  function drawSingleSpectrogram(canvas, flatData, isFiltered) {
    const { ctx, w, h } = prepCanvas(canvas);
    const pad = { l: 48, r: 16, t: 8, b: 22 };
    const pW = w - pad.l - pad.r;
    const pH = h - pad.t - pad.b;

    if (!specData || !specData.rows || !flatData.length) {
      ctx.fillStyle = "#fafbfd";
      ctx.fillRect(pad.l, pad.t, pW, pH);
      ctx.fillStyle = "#556175";
      ctx.font = "12px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const emptyMsg = specLoading
        ? "Loading spectrogram..."
        : "No spectrogram data available for this track. Load a longer audio signal.";
      ctx.fillText(emptyMsg, pad.l + pW / 2, pad.t + pH / 2);
      return;
    }

    const { rows, cols, fmin, fmax, scale, duration } = specData;
    const off = document.createElement("canvas");
    off.width = cols;
    off.height = rows;
    const octx = off.getContext("2d");
    const img = octx.createImageData(cols, rows);
    for (let r = 0; r < rows; r++) {
      const srcRow = rows - 1 - r; // High frequency on top
      for (let c = 0; c < cols; c++) {
        const v = flatData[srcRow * cols + c] || 0;
        const p = (r * cols + c) * 4;
        img.data[p] = MAGMA_LUT[v * 3];
        img.data[p + 1] = MAGMA_LUT[v * 3 + 1];
        img.data[p + 2] = MAGMA_LUT[v * 3 + 2];
        img.data[p + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);

    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, pad.l, pad.t, pW, pH);

    // Y-axis ticks
    const yOfFreq = (hz) => {
      if (scale === "log") {
        const l0 = Math.log10(Math.max(20, fmin));
        const l1 = Math.log10(fmax);
        return pad.t + (1 - (Math.log10(Math.max(fmin, hz)) - l0) / (l1 - l0)) * pH;
      }
      return pad.t + (1 - (hz - fmin) / (fmax - fmin)) * pH;
    };

    const yTicks = scale === "log" ? [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000] : [0, 4000, 8000, 12000, 16000, 20000];
    ctx.font = "10.5px Consolas, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const ft of yTicks) {
      if (ft < fmin * 0.99 || ft > fmax * 1.01) continue;
      const y = yOfFreq(ft);
      ctx.fillStyle = "#556175";
      ctx.fillText(fmtTickHz(ft), pad.l - 7, y);
      ctx.strokeStyle = "rgba(255,255,255,0.14)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pW, y);
      ctx.stroke();
    }

    // Time ticks
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= 6; i++) {
      const t = (duration * i) / 6;
      ctx.fillStyle = "#556175";
      ctx.fillText(`${t.toFixed(1)}s`, pad.l + (pW * i) / 6, pad.t + pH + 5);
    }

    // Cutoff markers on filtered spectrogram
    if (isFiltered && appState) {
      const cfg = appState.config;
      const cutoffs = cfg.band === "lowpass" || cfg.band === "highpass" ? [cfg.cutoff_hz] : [cfg.low_cut_hz, cfg.high_cut_hz];
      cutoffs.forEach((fc, idx) => {
        if (fc < fmin || fc > fmax) return;
        const y = yOfFreq(fc);
        ctx.save();
        ctx.strokeStyle = "#0b111b";
        ctx.lineWidth = 3.2;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(pad.l + pW, y);
        ctx.stroke();
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(pad.l + pW, y);
        ctx.stroke();
        ctx.restore();

        const label = fmtFreq(fc);
        ctx.font = "bold 10px Consolas, monospace";
        const tw = ctx.measureText(label).width + 10;
        const bx = pad.l + pW - tw - 6 - idx * 72;
        const by = y < pad.t + 22 ? y + 4 : y - 20;
        ctx.fillStyle = "rgba(18, 22, 34, 0.88)";
        ctx.beginPath();
        ctx.roundRect(bx, by, tw, 17, 4);
        ctx.fill();
        ctx.fillStyle = "#f8fafc";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, bx + tw / 2, by + 8.5);
      });
    }

    // Playhead
    const phX = pad.l + (audio.getCurrentTime() / Math.max(0.01, duration)) * pW;
    ctx.strokeStyle = "#3dd598";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(phX, pad.t);
    ctx.lineTo(phX, pad.t + pH);
    ctx.stroke();
  }

  function drawSpectrograms() {
    if (!specData) {
      drawSingleSpectrogram($("specOrigCanvas"), [], false);
      drawSingleSpectrogram($("specFiltCanvas"), [], true);
      return;
    }
    if (specData.vmin != null && specData.vmax != null) {
      $("specDbRange").textContent = `${specData.vmin} dB → ${specData.vmax} dB`;
    } else {
      $("specDbRange").textContent = "-- dB";
    }
    drawSingleSpectrogram($("specOrigCanvas"), specData.orig || [], false);
    drawSingleSpectrogram($("specFiltCanvas"), specData.filt || [], true);
  }

  // Bottom 'Project Pushes'-inspired Vertical Bar Visualizer
  function drawBarVisualizer() {
    if (!appState) return;
    const { ctx, w, h } = prepCanvas($("barVisualizerCanvas"));
    const bars = abMode === "original" ? appState.waveform.bars_orig : appState.waveform.bars_filt;
    const n = bars.length;
    if (!n) return;

    const dur = audio.getDuration();
    const frac = dur > 0 ? audio.getCurrentTime() / dur : 0;
    const gap = 3;
    const barW = Math.max(2, (w - gap * (n - 1)) / n);
    const maxH = Math.max(10, h - 6);

    for (let i = 0; i < n; i++) {
      const val = Math.max(0.1, bars[i]);
      const bh = Math.round(val * maxH);
      const x = i * (barW + gap);
      const y = h - bh;
      const barFrac = (i + 0.5) / n;

      if (i === hoverBarIdx) {
        ctx.fillStyle = "#1c8d5d";
      } else if (barFrac <= frac) {
        ctx.fillStyle = "#5d63c4";
      } else {
        ctx.fillStyle = "#9fa6e8";
      }

      ctx.beginPath();
      ctx.roundRect(x, y, barW, bh, [2.5, 2.5, 0, 0]);
      ctx.fill();
    }
  }

  function drawActiveView() {
    if (activeView === "bode") drawBode();
    else if (activeView === "waveform") drawWaveformAndSpectrum();
    else if (activeView === "spectrogram") drawSpectrograms();
  }

  function drawPlayheads() {
    drawBarVisualizer();
    if (activeView === "waveform") drawWaveformAndSpectrum();
    else if (activeView === "spectrogram" && specData) drawSpectrograms();
  }

  // ==================== ANIMATION LOOP ====================
  function tick(ts) {
    if (!audio.isPlaying) {
      rafId = null;
      return;
    }
    if (!reducedMotionQuery.matches || ts - lastFrameTs >= 250) {
      lastFrameTs = ts;
      updateTimeUI();
      drawPlayheads();
    }
    rafId = requestAnimationFrame(tick);
  }

  function startAnimLoop() {
    if (rafId !== null) return;
    lastFrameTs = 0;
    rafId = requestAnimationFrame(tick);
  }

  function stopAnimLoop() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  // ==================== MODAL FOCUS MANAGEMENT ====================
  function getModalFocusables(modalEl) {
    return Array.from(
      modalEl.querySelectorAll(
        'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
      )
    ).filter((el) => !el.hidden && el.offsetParent !== null);
  }

  function openModal(id) {
    const modal = $(id);
    if (!modal) return;
    lastFocusedBeforeModal = document.activeElement;
    modal.hidden = false;
    activeModalId = id;
    const focusables = getModalFocusables(modal);
    if (focusables.length) focusables[0].focus();
  }

  function closeModal(id) {
    const modal = $(id);
    if (!modal || modal.hidden) return;
    modal.hidden = true;
    if (activeModalId === id) activeModalId = null;
    if (lastFocusedBeforeModal && typeof lastFocusedBeforeModal.focus === "function") {
      lastFocusedBeforeModal.focus();
    }
    lastFocusedBeforeModal = null;
  }

  // ==================== EVENT WIRING ====================
  function wireEvents() {
    // View navigation
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    // Band mode
    document.querySelectorAll(".band-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!appState) return;
        appState.config.band = btn.dataset.band;
        renderAllUI();
        syncFilterToServer(true);
      });
    });

    // Family select
    $("familySelect").addEventListener("change", (e) => {
      appState.config.family = e.target.value;
      renderAllUI();
      syncFilterToServer(true);
    });

    // Demo select & File Upload
    $("demoSelect").addEventListener("change", async (e) => {
      const key = e.target.value;
      if (key === "__local__") {
        $("demoSelect").value = appState?.track?.demo_key || "__local__";
        $("fileInput").click();
        return;
      }
      audio.stop();
      setBusy(true);
      setStatus("Loading demo signal...");
      try {
        appState = await apiPost("/api/demo", { preset: key });
        specData = null;
        audio.origBuf = null;
        clearAlert();
        renderAllUI();
        if (activeView === "spectrogram") await loadSpectrogram();
        setStatus(`Loaded: ${appState.track.name}`);
      } catch (err) {
        if (appState) $("demoSelect").value = appState.track.demo_key || "__local__";
        setStatus(`Demo load failed: ${err.message}`);
        showAlert(`Failed to load demo signal: ${err.message}`, () => {
          $("demoSelect").value = key;
          $("demoSelect").dispatchEvent(new Event("change"));
        });
      } finally {
        setBusy(false);
      }
    });

    $("retryBootBtn").addEventListener("click", () => {
      if (typeof retryHandler === "function") retryHandler();
      else boot();
    });

    $("openFileBtn").addEventListener("click", () => $("fileInput").click());
    $("fileInput").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      audio.stop();
      setBusy(true);
      setStatus(`Uploading ${file.name}...`);
      try {
        const res = await fetch("/api/upload", {
          method: "POST",
          headers: { "X-Filename": file.name },
          body: await file.arrayBuffer(),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Unsupported audio format");
        appState = data;
        specData = null;
        audio.origBuf = null;
        clearAlert();
        renderAllUI();
        if (activeView === "spectrogram") await loadSpectrogram();
        setStatus(`Loaded: ${appState.track.name}`);
      } catch (err) {
        setStatus(`Load failed: ${err.message}`);
        showAlert(`Audio upload failed: ${err.message}`, () => $("fileInput").click());
      } finally {
        setBusy(false);
      }
      e.target.value = "";
    });

    // Sliders
    $("cutoffSlider").addEventListener("input", (e) => {
      const { fmin_hz, fmax_hz } = appState.track;
      appState.config.cutoff_hz = sliderToHz(parseFloat(e.target.value), fmin_hz, fmax_hz);
      $("cutoffInput").value = fmtFreq(appState.config.cutoff_hz);
      syncFilterToServer(false);
    });

    $("lowSlider").addEventListener("input", (e) => {
      const { fmin_hz, fmax_hz } = appState.track;
      let lo = parseFloat(e.target.value);
      const hi = parseFloat($("highSlider").value);
      if (lo >= hi - 0.03) lo = Math.max(0, hi - 0.03);
      appState.config.low_cut_hz = sliderToHz(lo, fmin_hz, fmax_hz);
      $("lowInput").value = fmtFreq(appState.config.low_cut_hz);
      syncFilterToServer(false);
    });

    $("highSlider").addEventListener("input", (e) => {
      const { fmin_hz, fmax_hz } = appState.track;
      let hi = parseFloat(e.target.value);
      const lo = parseFloat($("lowSlider").value);
      if (hi <= lo + 0.03) hi = Math.min(1, lo + 0.03);
      appState.config.high_cut_hz = sliderToHz(hi, fmin_hz, fmax_hz);
      $("highInput").value = fmtFreq(appState.config.high_cut_hz);
      syncFilterToServer(false);
    });

    $("orderSlider").addEventListener("input", (e) => {
      appState.config.order = parseInt(e.target.value, 10);
      $("orderInput").value = String(appState.config.order);
      syncFilterToServer(false);
    });

    $("rpSlider").addEventListener("input", (e) => {
      appState.config.rp_db = parseFloat(e.target.value);
      $("rpInput").value = `${appState.config.rp_db.toFixed(1)} dB`;
      syncFilterToServer(false);
    });

    $("rsSlider").addEventListener("input", (e) => {
      appState.config.rs_db = parseFloat(e.target.value);
      $("rsInput").value = `${Math.round(appState.config.rs_db)} dB`;
      syncFilterToServer(false);
    });

    // Editable Numeric Inputs
    const bindNumeric = (id, apply) => {
      const el = $(id);
      const commit = () => {
        apply(el.value);
        renderAllUI();
        syncFilterToServer(true);
      };
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          commit();
          el.blur();
        }
      });
      el.addEventListener("blur", commit);
    };

    bindNumeric("cutoffInput", (raw) => {
      const v = parseFreqHz(raw);
      if (v != null) appState.config.cutoff_hz = Math.max(appState.track.fmin_hz, Math.min(appState.track.fmax_hz, v));
    });
    bindNumeric("lowInput", (raw) => {
      const v = parseFreqHz(raw);
      if (v != null) appState.config.low_cut_hz = Math.max(appState.track.fmin_hz, Math.min(appState.config.high_cut_hz * 0.92, v));
    });
    bindNumeric("highInput", (raw) => {
      const v = parseFreqHz(raw);
      if (v != null) appState.config.high_cut_hz = Math.max(appState.config.low_cut_hz * 1.08, Math.min(appState.track.fmax_hz, v));
    });
    bindNumeric("orderInput", (raw) => {
      const v = parseInt(raw, 10);
      if (Number.isFinite(v)) appState.config.order = Math.max(1, Math.min(12, v));
    });
    bindNumeric("rpInput", (raw) => {
      const v = parseFloat(raw);
      if (Number.isFinite(v)) appState.config.rp_db = Math.max(0.1, Math.min(10, v));
    });
    bindNumeric("rsInput", (raw) => {
      const v = parseFloat(raw);
      if (Number.isFinite(v)) appState.config.rs_db = Math.max(10, Math.min(100, v));
    });

    // Sidebar Bottom Toggles
    $("zeroPhaseToggle").addEventListener("change", (e) => {
      appState.config.zero_phase = e.target.checked;
      syncFilterToServer(true);
    });
    $("showIdealToggle").addEventListener("change", (e) => {
      appState.view_options.show_ideal = e.target.checked;
      syncFilterToServer(true);
    });
    $("compareAllToggle").addEventListener("change", (e) => {
      appState.view_options.compare_all = e.target.checked;
      syncFilterToServer(true);
    });
    $("loopToggle").addEventListener("change", (e) => {
      audio.setLoop(e.target.checked);
    });

    // Presets & Reset
    document.querySelectorAll(".preset-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = PRESETS[btn.dataset.preset];
        if (!p) return;
        appState.config = { ...p };
        renderAllUI();
        syncFilterToServer(true);
      });
    });

    $("resetBtn").addEventListener("click", () => {
      appState.config = { ...PRESETS.default };
      renderAllUI();
      syncFilterToServer(true);
    });

    // Phase & Spectrogram pill switchers
    document.querySelectorAll("[data-phase]").forEach((btn) => {
      btn.addEventListener("click", () => {
        appState.view_options.phase_mode = btn.dataset.phase;
        renderAllUI();
        syncFilterToServer(true);
      });
    });

    document.querySelectorAll("[data-specscale]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        appState.view_options.spec_scale = btn.dataset.specscale;
        renderAllUI();
        await loadSpectrogram();
      });
    });

    // Transport & A/B
    $("playCtaBtn").addEventListener("click", () => audio.togglePlay());
    $("dockPlayBtn").addEventListener("click", () => audio.togglePlay());
    $("dockStopBtn").addEventListener("click", () => audio.stop());

    document.querySelectorAll("[data-ab]").forEach((btn) => {
      btn.addEventListener("click", () => setABMode(btn.dataset.ab));
    });

    $("volSlider").addEventListener("input", (e) => {
      volumePct = parseInt(e.target.value, 10);
      $("volText").textContent = `${volumePct}%`;
      audio.applyGains(false);
      updateClipIndicators();
    });

    $("muteBtn").addEventListener("click", () => {
      isMuted = !isMuted;
      $("muteBtn").classList.toggle("is-muted", isMuted);
      $("muteBtn").setAttribute("aria-pressed", String(isMuted));
      $("muteBtn").textContent = isMuted ? "Muted" : "Vol";
      audio.applyGains(false);
      updateClipIndicators();
    });

    // Bottom Bar Visualizer scrubbing + floating tooltip
    const barWrap = $("barDockWrap");
    const barTip = $("barTooltip");
    let scrubbing = false;

    const fracFromBarEvent = (e) => {
      const rect = barWrap.getBoundingClientRect();
      return Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    };

    barWrap.addEventListener("mousemove", (e) => {
      const f = fracFromBarEvent(e);
      const n = appState ? appState.waveform.bars_filt.length : 84;
      hoverBarIdx = Math.min(n - 1, Math.floor(f * n));
      const rect = barWrap.getBoundingClientRect();
      barTip.hidden = false;
      barTip.style.left = `${Math.max(58, Math.min(rect.width - 58, e.clientX - rect.left))}px`;
      const sec = f * audio.getDuration();
      barTip.textContent = `${sec.toFixed(1)}s · ${abMode === "original" ? "Original (A)" : "Filtered (B)"}`;
      if (scrubbing) audio.seekFraction(f);
      else drawBarVisualizer();
    });

    barWrap.addEventListener("mouseleave", () => {
      hoverBarIdx = -1;
      barTip.hidden = true;
      scrubbing = false;
      drawBarVisualizer();
    });

    barWrap.addEventListener("mousedown", (e) => {
      scrubbing = true;
      audio.seekFraction(fracFromBarEvent(e));
    });
    barWrap.addEventListener("keydown", (e) => {
      const dur = audio.getDuration();
      if (!dur) return;
      const curFrac = audio.getCurrentTime() / dur;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        audio.seekFraction(curFrac - 0.02);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        audio.seekFraction(curFrac + 0.02);
      } else if (e.key === "PageDown") {
        e.preventDefault();
        audio.seekFraction(curFrac - 0.1);
      } else if (e.key === "PageUp") {
        e.preventDefault();
        audio.seekFraction(curFrac + 0.1);
      } else if (e.key === "Home") {
        e.preventDefault();
        audio.seekFraction(0);
      } else if (e.key === "End") {
        e.preventDefault();
        audio.seekFraction(1);
      }
    });
    window.addEventListener("mouseup", () => {
      scrubbing = false;
    });

    // Bode hover crosshair
    $("bodeMagCanvas").addEventListener("mousemove", (e) => {
      const rect = e.target.getBoundingClientRect();
      hoverBodeX = e.clientX - rect.left;
      drawBode();
    });
    $("bodeMagCanvas").addEventListener("mouseleave", () => {
      hoverBodeX = null;
      $("bodeReadout").textContent = "Hover curve to inspect exact magnitude and frequency";
      drawBode();
    });

    // Click-to-seek on Waveform & Spectrograms
    for (const id of ["waveformCanvas", "specOrigCanvas", "specFiltCanvas"]) {
      $(id).addEventListener("click", (e) => {
        const rect = e.target.getBoundingClientRect();
        const padL = 48;
        const padR = 16;
        const frac = (e.clientX - rect.left - padL) / Math.max(1, rect.width - padL - padR);
        if (frac >= 0 && frac <= 1) audio.seekFraction(frac);
      });
    }

    // Modals (Export & Guide)
    $("openExportBtn").addEventListener("click", () => {
      $("exportClipAlert").hidden = !(appState && appState.metrics.clipping_risk);
      openModal("exportModal");
    });
    $("openGuideBtn").addEventListener("click", () => {
      openModal("guideModal");
    });

    document.querySelectorAll("[data-close-modal]").forEach((btn) => {
      btn.addEventListener("click", () => {
        closeModal(btn.dataset.closeModal);
      });
    });

    document.querySelectorAll(".modal-backdrop").forEach((bd) => {
      bd.addEventListener("click", (e) => {
        if (e.target === bd) closeModal(bd.id);
      });
    });

    $("confirmExportBtn").addEventListener("click", () => {
      const fmt = $("exportFormat").value;
      const norm = $("exportNormCheck").checked ? "1" : "0";
      window.location.href = `/api/export?format=${encodeURIComponent(fmt)}&normalize=${norm}`;
      closeModal("exportModal");
      setStatus(`Exporting filtered ${fmt.toUpperCase()}...`);
    });

    // Keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      if (activeModalId) {
        if (e.key === "Escape") {
          e.preventDefault();
          closeModal(activeModalId);
          return;
        }
        if (e.key === "Tab") {
          const modalEl = $(activeModalId);
          const focusables = modalEl ? getModalFocusables(modalEl) : [];
          if (focusables.length) {
            const first = focusables[0];
            const last = focusables[focusables.length - 1];
            if (e.shiftKey && document.activeElement === first) {
              e.preventDefault();
              last.focus();
            } else if (!e.shiftKey && document.activeElement === last) {
              e.preventDefault();
              first.focus();
            }
          }
          return;
        }
      }
      if (e.key === "Escape") {
        closeModal("exportModal");
        closeModal("guideModal");
        return;
      }
      if (e.key === "F1") {
        e.preventDefault();
        openModal("guideModal");
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "o") {
        e.preventDefault();
        $("fileInput").click();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "e") {
        e.preventDefault();
        $("openExportBtn").click();
        return;
      }

      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

      if (e.code === "Space") {
        if (tag === "BUTTON") return;
        e.preventDefault();
        audio.togglePlay();
      } else if (e.key.toLowerCase() === "a") {
        setABMode("original");
      } else if (e.key.toLowerCase() === "b") {
        setABMode("filtered");
      } else if (e.key.toLowerCase() === "l") {
        $("loopToggle").checked = !loopEnabled;
        audio.setLoop($("loopToggle").checked);
      } else if (e.key.toLowerCase() === "m") {
        $("muteBtn").click();
      } else if (e.key === "1") {
        switchView("bode");
      } else if (e.key === "2") {
        switchView("waveform");
      } else if (e.key === "3") {
        switchView("spectrogram");
      }
    });

    window.addEventListener("resize", () => {
      drawActiveView();
      drawBarVisualizer();
    });
  }

  function setABMode(mode) {
    abMode = mode;
    document.querySelectorAll("[data-ab]").forEach((b) => {
      const isAct = b.dataset.ab === mode;
      b.classList.toggle("active", isAct);
      b.setAttribute("aria-checked", String(isAct));
    });
    audio.applyGains(false);
    updateClipIndicators();
    drawBarVisualizer();
    if (audio.isPlaying) {
      setStatus(mode === "original" ? "Playing: Original (A)" : "Playing: Filtered (B)");
    }
  }

  async function switchView(view) {
    activeView = view;
    document.querySelectorAll(".nav-item").forEach((b) => {
      const isAct = b.dataset.view === view;
      b.classList.toggle("active", isAct);
      if (isAct) b.setAttribute("aria-current", "page");
      else b.removeAttribute("aria-current");
    });
    document.querySelectorAll(".view-pane").forEach((p) => {
      p.classList.toggle("active", p.id === `view-${view}`);
    });
    if (view === "spectrogram" && !specData) {
      await loadSpectrogram();
    } else {
      requestAnimationFrame(() => drawActiveView());
    }
  }

  // ==================== BOOT ====================
  let eventsWired = false;
  async function boot() {
    if (!eventsWired) {
      wireEvents();
      eventsWired = true;
    }
    setBusy(true);
    clearAlert();
    setStatus("Loading audio signal...");
    drawCanvasMessage("bodeMagCanvas", "Loading frequency response...");
    drawCanvasMessage("bodePhaseCanvas", "Loading phase response...");
    try {
      appState = await apiGet("/api/state");
      setBusy(false);
      renderAllUI();
      setStatus("Ready");
    } catch (err) {
      setBusy(false);
      setStatus(`Failed to connect to studio server: ${err.message}`);
      showAlert(`Failed to connect to studio server: ${err.message}. Check that the server is running and retry.`, boot);
      drawCanvasMessage("bodeMagCanvas", "Unable to load filter response.");
      drawCanvasMessage("bodePhaseCanvas", "Unable to load phase response.");
    }
  }

  boot();
})();
