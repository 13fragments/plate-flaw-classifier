/* Glass-Plate Blink Comparator — zero-dependency static observatory instrument. */
(() => {
  const $ = (id) => document.getElementById(id);
  const canvas = $("plateCanvas");
  const ctx = canvas.getContext("2d");
  const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const HIT_RADIUS_PX = 11.0; // Matches 9 px visible reticle closely

  const state = {
    cases: [],
    mode: "quiz", // quiz | failures | all
    caseId: null,
    epA: 0,
    epB: 1,
    showingB: false,
    blinking: !reducedMotion,
    viewMode: "blink", // blink | wipe | side
    wipePct: 50,
    negative: false,
    showOverlay: false,
    speedMs: 650,
    timer: null,
    imgCache: new Map(),
    revealed: new Set(),
    solved: new Map(), // id -> { hit: bool, distAs: number, clickXY: [x,y] }
    draggingWipe: false,
    loading: true,
    loadToken: 0,
    lastPointer: null, // { clientX, clientY }
  };

  function visibleCases() {
    if (state.mode === "quiz") return state.cases.filter((c) => c.quiz);
    if (state.mode === "failures") return state.cases.filter((c) => c.category.startsWith("failure"));
    return state.cases;
  }

  function currentCase() {
    return state.cases.find((c) => c.id === state.caseId) || visibleCases()[0];
  }

  function isRevealed(c) {
    return state.mode !== "quiz" || state.revealed.has(c.id);
  }

  function setStatus(msg, isError = false, retryFn = null) {
    const el = $("stageStatus");
    if (!msg) {
      el.className = "stage-status";
      el.innerHTML = "";
      return;
    }
    el.className = "stage-status visible" + (isError ? " error" : "");
    el.innerHTML = "";
    const span = document.createElement("div");
    span.textContent = msg;
    el.appendChild(span);
    if (retryFn) {
      const b = document.createElement("button");
      b.className = "btn primary";
      b.textContent = "Retry";
      b.onclick = retryFn;
      el.appendChild(b);
    }
  }

  function loadImg(src) {
    if (state.imgCache.has(src)) return state.imgCache.get(src);
    const p = new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => {
        state.imgCache.delete(src);
        reject(new Error("Failed to load plate cutout image. Retry or select another case."));
      };
      im.src = src;
    });
    state.imgCache.set(src, p);
    return p;
  }

  function restartTimer() {
    if (state.timer) clearInterval(state.timer);
    state.timer = null;
    if (state.blinking && state.viewMode === "blink" && !state.loading) {
      state.timer = setInterval(() => {
        state.showingB = !state.showingB;
        draw();
        refreshHover();
      }, state.speedMs);
    }
  }

  function updateScore() {
    const qCases = state.cases.filter((c) => c.quiz);
    const hits = qCases.filter((c) => state.solved.get(c.id)?.hit).length;
    $("scoreBadge").textContent = `${hits}/${qCases.length}`;
  }

  function renderStrip() {
    const strip = $("caseStrip");
    strip.innerHTML = "";
    visibleCases().forEach((c, idx) => {
      const btn = document.createElement("button");
      btn.className = "case-pill" + (c.id === state.caseId ? " active" : "");
      const sol = state.solved.get(c.id);
      const label = (state.mode === "quiz" && !state.revealed.has(c.id))
        ? `Plate #${idx + 1} (${c.archive.split(" ")[0]})`
        : c.name;
      const mk = sol ? `<span class="mark ${sol.hit ? "ok" : "miss"}">${sol.hit ? "✓" : "•"}</span>` : "";
      btn.innerHTML = `${mk}${label}`;
      btn.onclick = () => selectCase(c.id);
      strip.appendChild(btn);
    });
  }

  function populateEpochSelects(c) {
    const fill = (sel, val) => {
      sel.innerHTML = "";
      c.epochs.forEach((ep, i) => {
        const opt = document.createElement("option");
        opt.value = String(i);
        opt.textContent = `${ep.date} (${ep.plate_num})`;
        sel.appendChild(opt);
      });
      sel.value = String(val);
    };
    fill($("selEpochA"), state.epA);
    fill($("selEpochB"), state.epB);
  }

  function updateScaleBar(c) {
    if (!c) return;
    const rect = canvas.getBoundingClientRect();
    const cssScale = rect.width > 0 ? rect.width / 480 : 1;
    const cutoutToCanvas = state.viewMode === "side" ? 1 : 2;
    const pxPerArcsec = (cutoutToCanvas * cssScale) / c.scale_as;
    const steps = [120, 60, 30, 15, 10, 5];
    let targetAs = c.scale_as >= 2.0 ? 60 : 30;
    let widthCssPx = targetAs * pxPerArcsec;
    if (widthCssPx < 24 || widthCssPx > 120) {
      const pick = steps.find((s) => s * pxPerArcsec >= 24 && s * pxPerArcsec <= 120)
        || steps[steps.length - 1];
      targetAs = pick;
      widthCssPx = pick * pxPerArcsec;
    }
    $("scaleLine").style.width = `${Math.round(widthCssPx)}px`;
    $("scaleLabel").textContent = `${targetAs}"`;
  }

  async function selectCase(id) {
    const c = state.cases.find((x) => x.id === id) || visibleCases()[0];
    if (!c) return;
    const token = ++state.loadToken;
    try {
      state.caseId = c.id;
      state.epA = c.default_pair[0];
      state.epB = c.default_pair[1] === state.epA ? (state.epA + 1) % c.epochs.length : c.default_pair[1];
      state.showingB = false;
      state.loading = true;
      state.lastPointer = null;
      $("hoverTip").textContent = "";
      $("hoverTip").style.display = "none";
      if (state.mode !== "quiz") state.showOverlay = true;
      if (state.timer) { clearInterval(state.timer); state.timer = null; }
      populateEpochSelects(c);
      renderStrip();
      renderInfo(c);
      setStatus("Loading plate cutouts...");

      await Promise.all(c.epochs.map((e) => loadImg(e.image)));
      if (token !== state.loadToken) return;
      state.loading = false;
      setStatus(null);
      updateScaleBar(c);
      await draw(token);
      restartTimer();
    } catch (err) {
      if (token !== state.loadToken) return;
      state.loading = false;
      setStatus(err.message || "Could not load plate cutouts.", true, () => selectCase(c.id));
    }
  }

  function formatCall(ok, scoreStr, isRef) {
    if (isRef) return `<span class="pill ref">Ref plate</span>`;
    if (scoreStr == null) return `<span class="pill none">No catalog match</span>`;
    return `<span class="pill ${ok ? "keep" : "drop"}">${ok ? "KEEP" : "REJECT"} (${scoreStr})</span>`;
  }

  function buildLightCurveHtml(c) {
    const pts = c.epochs.map((e, idx) => ({
      idx, year: e.year || idx, date: e.date,
      mag: e.target_obs ? e.target_obs.mag : null,
      keepT2: e.target_obs ? e.target_obs.keep_t2 : null,
      keepApp: e.target_obs ? e.target_obs.keep_app : null,
      refOnly: e.ref_only,
    }));
    const valid = pts.filter((p) => p.mag != null);
    if (!valid.length) {
      return `<div style="color:var(--muted);font:12px var(--mono);padding:8px">No associated catalog detections on displayed epochs.</div>`;
    }
    const W = 440, H = 128, padL = 42, padR = 18, padT = 16, padB = 26;
    const minY = Math.min(...pts.map((p) => p.year));
    const maxY = Math.max(...pts.map((p) => p.year));
    const spanY = Math.max(maxY - minY, 0.05);
    const minM = Math.min(...valid.map((p) => p.mag)) - 0.5;
    const maxM = Math.max(...valid.map((p) => p.mag)) + 0.7;
    const spanM = Math.max(maxM - minM, 1.0);

    const xOf = (yr) => padL + ((yr - minY) / spanY) * (W - padL - padR);
    const yOf = (m) => padT + ((m - minM) / spanM) * (H - padT - padB);

    const linePts = valid.map((p) => `${xOf(p.year).toFixed(1)},${yOf(p.mag).toFixed(1)}`).join(" ");
    let dots = "";
    pts.forEach((p) => {
      const cx = xOf(p.year).toFixed(1);
      if (p.mag != null) {
        const cy = yOf(p.mag).toFixed(1);
        const col = p.keepT2 ? "#46b988" : "#e05d59";
        const ring = p.keepT2 && !p.keepApp ? `<circle cx="${cx}" cy="${cy}" r="7.5" fill="none" stroke="#e2a84b" stroke-width="1.5" stroke-dasharray="2.5 2"/>` : "";
        dots += `${ring}<circle cx="${cx}" cy="${cy}" r="4.2" fill="${col}" stroke="#0b0e0d" stroke-width="1.2"><title>${p.date}: instr. mag ${p.mag}</title></circle>`;
      } else {
        const cy = (H - padB - 4).toFixed(1);
        const lbl = p.refOnly ? "R" : "×";
        dots += `<text x="${cx}" y="${cy}" text-anchor="middle" fill="${p.refOnly ? "#6aa4d9" : "#7f8a82"}" font-size="11" font-family="IBM Plex Mono,monospace"><title>${p.date}: ${p.refOnly ? "Reference plate (uncalibrated)" : "No catalog match"}</title>${lbl}</text>`;
      }
    });

    return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Uncalibrated instrumental magnitude across epochs">
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="rgba(255,255,255,0.14)"/>
      <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="rgba(255,255,255,0.14)"/>
      <text x="${padL - 6}" y="${padT + 4}" text-anchor="end" fill="#7f8a82" font-size="10" font-family="IBM Plex Mono,monospace">${minM.toFixed(1)}</text>
      <text x="${padL - 6}" y="${H - padB}" text-anchor="end" fill="#7f8a82" font-size="10" font-family="IBM Plex Mono,monospace">${maxM.toFixed(1)}</text>
      <text x="${padL}" y="${H - 7}" fill="#7f8a82" font-size="10" font-family="IBM Plex Mono,monospace">${pts[0].date.slice(0, 7)}</text>
      <text x="${W - padR}" y="${H - 7}" text-anchor="end" fill="#7f8a82" font-size="10" font-family="IBM Plex Mono,monospace">${pts[pts.length - 1].date.slice(0, 7)}</text>
      ${valid.length >= 2 ? `<polyline fill="none" stroke="rgba(226,168,75,0.55)" stroke-width="1.6" points="${linePts}"/>` : ""}
      ${dots}
    </svg>`;
  }

  function renderInfo(c) {
    if (!c) return;
    const rev = isRevealed(c);
    const sol = state.solved.get(c.id);
    $("btnReveal").style.display = state.mode === "quiz" && !rev ? "inline-block" : "none";
    $("btnOverlay").classList.toggle("on", state.showOverlay);
    $("btnPolarity").classList.toggle("on", state.negative);
    $("viewportWrap").classList.toggle("light-table", state.negative);
    $("btnBlink").classList.toggle("on", state.blinking && state.viewMode === "blink");
    $("btnBlink").textContent = state.blinking ? "Pause [Space]" : "Blink [Space]";
    $("btnViewMode").textContent = state.viewMode === "blink" ? "Mode: Blink" : (state.viewMode === "wipe" ? "Mode: Wipe" : "Mode: Side-by-Side");
    $("speedWrap").style.display = state.viewMode === "blink" ? "inline-flex" : "none";
    $("wipeWrap").style.display = state.viewMode === "wipe" ? "inline-flex" : "none";

    const fb = $("feedbackBox");
    const body = $("revealBody");

    if (!rev) {
      fb.className = "feedback";
      if (state.viewMode === "wipe") {
        fb.textContent = "Wipe mode: drag the divider to compare A vs B. Switch to Blink or Side-by-Side mode to click your guess.";
        $("viewHint").textContent = "Drag wipe divider (guess in Blink/Side mode)";
      } else {
        fb.textContent = reducedMotion
          ? "Reduced motion active (paused). Press A or B to alternate exposures, then click the object that changed."
          : "Watch the plate blink (or press A / B). Click the star or suspected artifact that brightens, fades, or vanishes.";
        $("viewHint").textContent = "Click the object that changed";
      }
      $("infoKicker").textContent = `${c.archive} · Hidden Target`;
      $("infoTitle").textContent = "Click the glass plate to mark your call";
      // Never populate hidden answer DOM before reveal
      body.innerHTML = `
        <div class="mystery-box">
          <strong>Curated Blink Demonstration (${c.epochs.length} epochs loaded)</strong><br><br>
          Target name, coordinates, catalog predictions, and instrumental light curve stay hidden until you click the object on the plate or press <strong>Reveal</strong>.<br><br>
          <span style="color:var(--muted);font:11.5px var(--mono)">Keys: [Space] blink/pause &middot; [A]/[B] step epochs &middot; [&larr;]/[&rarr;] prev/next plate</span>
        </div>`;
      return;
    }

    $("viewHint").textContent = state.viewMode === "side"
      ? "Hover either panel with Overlay on"
      : "Hover detections with Overlay on (tap on touch)";
    $("infoKicker").textContent = `${c.archive} · ${c.field}`;
    $("infoTitle").textContent = c.name;

    if (c.category.startsWith("failure")) {
      fb.className = "feedback fail";
      fb.textContent = c.category === "failure_fn"
        ? "Documented Failure (False Negative): T2 predicted REJECT on all 4 epochs of V1111 Cep while APPLAUSE predicted KEEP on all 4."
        : "Documented Failure (False Positive): This compact suspected artifact on GS05117 scores +2.75 (KEEP) on a single plate, requiring multi-epoch confirmation.";
    } else if (sol) {
      fb.className = sol.hit ? "feedback hit" : "feedback miss";
      const qList = visibleCases();
      const nextIdx = (qList.findIndex((x) => x.id === c.id) + 1) % qList.length;
      const nextId = qList[nextIdx]?.id;
      const msg = sol.hit
        ? `Within reticle (${sol.distAs.toFixed(1)}" from ${c.name}). ${c.category === "flaw_caught" ? "Trick case: suspected single-plate artifact, absent 11 days earlier." : "Compare classifier predictions on the right."}`
        : `Offset by ${sol.distAs.toFixed(1)}". Target ${c.name} is marked with the dashed reticle.`;
      fb.innerHTML = `${msg} <button class="btn primary" style="margin-left:8px;padding:4px 9px" id="btnNextCase">Next plate &rarr;</button>`;
      const nb = $("btnNextCase");
      if (nb && nextId) nb.onclick = () => selectCase(nextId);
    } else {
      fb.className = "feedback";
      fb.textContent = `Revealed ${c.name}. Toggle Catalog Overlay or use Wipe / Side-by-Side mode to inspect both epochs.`;
    }

    const rowsHtml = c.epochs.map((ep, i) => {
      const o = ep.target_obs;
      const mStr = ep.ref_only ? "ref" : (o ? o.mag.toFixed(2) : "—");
      const expStr = ep.exptime_s ? `${ep.exptime_s}s` : "n/a";
      const tauStr = ep.tau_rs != null ? `τ=${ep.tau_rs >= 0 ? "+" : ""}${ep.tau_rs.toFixed(2)}` : "";
      return `<tr class="${i === state.epA || i === state.epB ? "active-ep" : ""}">
        <td><strong>${ep.plate_num}</strong><br><span style="color:var(--muted)">${ep.date} &middot; ${ep.emulsion} &middot; ${expStr}</span></td>
        <td>${mStr}</td>
        <td>${formatCall(o?.keep_app, o ? o.app.toFixed(2) : null, ep.ref_only)}</td>
        <td>${formatCall(o?.keep_t2, o ? (o.t2 >= 0 ? "+" : "") + o.t2.toFixed(2) : null, ep.ref_only)}${tauStr ? `<br><span style="color:var(--muted);font-size:10px">${tauStr}</span>` : ""}</td>
      </tr>`;
    }).join("");

    body.innerHTML = `
      <div class="meta-grid">
        <div class="meta-box"><span class="k">Classification</span><span class="v">${c.vsx_type}</span></div>
        <div class="meta-box"><span class="k">Catalog Range</span><span class="v">${c.vsx_range}</span></div>
        <div class="meta-box"><span class="k">Rank / Recovery</span><span class="v">${c.rank_note}</span></div>
        <div class="meta-box"><span class="k">Sky Coordinates</span><span class="v">${c.ra.toFixed(4)}°, ${c.dec >= 0 ? "+" : ""}${c.dec.toFixed(4)}°</span></div>
      </div>
      <p class="blurb">${c.blurb}</p>
      <div class="section-hdr">
        <span>Classifier Predictions Across Epochs</span>
        <span>APPLAUSE &ge; 0.90 vs T2 recall-safe (&ge; τ)</span>
      </div>
      <table class="epoch-table">
        <thead>
          <tr><th>Plate, Date, Emulsion, Exp</th><th>Instr. Mag</th><th>APPLAUSE</th><th>T2 Tabular</th></tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
      <div class="section-hdr">
        <span>Uncalibrated SExtractor mag_auto</span>
        <span>Brighter = Up (not calibrated across emulsions)</span>
      </div>
      <div class="lc-wrap">${buildLightCurveHtml(c)}</div>
      <div class="legend-row">
        <span class="legend-item" style="color:var(--green)"><span class="sw"></span>T2: KEEP</span>
        <span class="legend-item" style="color:var(--red)"><span class="sw"></span>T2: REJECT</span>
        <span class="legend-item" style="color:var(--amber)"><span class="sw" style="border-style:dashed"></span>Target / Model disagreement</span>
      </div>`;
  }

  function drawOverlayForEpoch(ep, c, offsetX, offsetY, scale) {
    const rev = isRevealed(c);
    if (state.showOverlay && rev && ep.overlays) {
      ep.overlays.forEach((d) => {
        const x = offsetX + d.x * scale;
        const y = offsetY + d.y * scale;
        const disagree = d.keep_t2 !== d.keep_app;
        const rad = 3.5 * scale;
        const arm = 2.3 * scale;
        ctx.save();
        if (d.keep_t2) {
          ctx.strokeStyle = disagree ? "#e2a84b" : "rgba(70, 185, 136, 0.72)";
          ctx.lineWidth = disagree ? 2 : 1.3;
          if (disagree) ctx.setLineDash([3, 2]);
          ctx.beginPath();
          ctx.arc(x, y, rad, 0, Math.PI * 2);
          ctx.stroke();
        } else {
          ctx.strokeStyle = disagree ? "#e2a84b" : "rgba(224, 93, 89, 0.78)";
          ctx.lineWidth = disagree ? 2 : 1.4;
          ctx.beginPath();
          ctx.moveTo(x - arm, y - arm); ctx.lineTo(x + arm, y + arm);
          ctx.moveTo(x + arm, y - arm); ctx.lineTo(x - arm, y + arm);
          ctx.stroke();
        }
        ctx.restore();
      });
    }
    if (rev) {
      const tx = offsetX + c.target_xy[0] * scale;
      const ty = offsetY + c.target_xy[1] * scale;
      ctx.save();
      ctx.strokeStyle = c.category.startsWith("failure") ? "#e05d59" : "#e2a84b";
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.arc(tx, ty, 9 * scale, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
    const sol = state.solved.get(c.id);
    if (sol && sol.clickXY) {
      const cx = offsetX + sol.clickXY[0] * scale;
      const cy = offsetY + sol.clickXY[1] * scale;
      const arm = 3.5 * scale;
      ctx.save();
      ctx.strokeStyle = sol.hit ? "#46b988" : "#6aa4d9";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(cx - arm, cy); ctx.lineTo(cx + arm, cy);
      ctx.moveTo(cx, cy - arm); ctx.lineTo(cx, cy + arm);
      ctx.stroke();
      ctx.restore();
    }
  }

  async function draw(expectedToken = state.loadToken) {
    const c = currentCase();
    if (!c) return;
    const epA = c.epochs[state.epA];
    const epB = c.epochs[state.epB];
    let imA, imB;
    try {
      [imA, imB] = await Promise.all([loadImg(epA.image), loadImg(epB.image)]);
    } catch (_) {
      return;
    }
    if (expectedToken !== state.loadToken) return;

    ctx.save();
    ctx.clearRect(0, 0, 480, 480);
    ctx.filter = state.negative ? "invert(1) sepia(0.18) contrast(1.06)" : "none";

    if (state.viewMode === "blink") {
      const active = state.showingB ? epB : epA;
      ctx.drawImage(state.showingB ? imB : imA, 0, 0, 480, 480);
      ctx.filter = "none";
      drawOverlayForEpoch(active, c, 0, 0, 2);
      $("activeEpochBadge").className = "epoch-badge" + (state.showingB ? " epoch-b" : "");
      $("activeEpochText").textContent = `${state.showingB ? "B" : "A"} · ${active.date} · ${active.plate_num}`;
    } else if (state.viewMode === "wipe") {
      const splitX = Math.round((state.wipePct / 100) * 480);
      ctx.drawImage(imB, 0, 0, 480, 480);
      ctx.save();
      ctx.beginPath(); ctx.rect(0, 0, splitX, 480); ctx.clip();
      ctx.drawImage(imA, 0, 0, 480, 480);
      ctx.restore();
      ctx.filter = "none";
      // Clip Epoch A overlays to [0, splitX] and Epoch B overlays to [splitX, 480]
      ctx.save();
      ctx.beginPath(); ctx.rect(0, 0, splitX, 480); ctx.clip();
      drawOverlayForEpoch(epA, c, 0, 0, 2);
      ctx.restore();
      ctx.save();
      ctx.beginPath(); ctx.rect(splitX, 0, 480 - splitX, 480); ctx.clip();
      drawOverlayForEpoch(epB, c, 0, 0, 2);
      ctx.restore();
      ctx.strokeStyle = "#e2a84b";
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(splitX, 0); ctx.lineTo(splitX, 480); ctx.stroke();
      $("activeEpochBadge").className = "epoch-badge";
      $("activeEpochText").textContent = `Left A (${epA.date}) | Right B (${epB.date})`;
    } else {
      ctx.drawImage(imA, 0, 0, 240, 240, 0, 120, 240, 240);
      ctx.drawImage(imB, 0, 0, 240, 240, 240, 120, 240, 240);
      ctx.filter = "none";
      ctx.strokeStyle = "#e2a84b";
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(240, 120); ctx.lineTo(240, 360); ctx.stroke();
      drawOverlayForEpoch(epA, c, 0, 120, 1);
      drawOverlayForEpoch(epB, c, 240, 120, 1);
      $("activeEpochBadge").className = "epoch-badge";
      $("activeEpochText").textContent = `A ${epA.date}  |  B ${epB.date}`;
    }
    ctx.restore();
  }

  function pointerToCutoutAndEpoch(clientX, clientY, c) {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const cx = ((clientX - rect.left) / rect.width) * 480;
    const cy = ((clientY - rect.top) / rect.height) * 480;
    if (state.viewMode === "blink") {
      return { x240: cx / 2, y240: cy / 2, ep: state.showingB ? c.epochs[state.epB] : c.epochs[state.epA], tag: state.showingB ? "B" : "A" };
    }
    if (state.viewMode === "wipe") {
      const splitX = Math.round((state.wipePct / 100) * 480);
      const isA = cx < splitX;
      return { x240: cx / 2, y240: cy / 2, ep: isA ? c.epochs[state.epA] : c.epochs[state.epB], tag: isA ? "A" : "B" };
    }
    if (cy < 120 || cy > 360) return null;
    const isA = cx < 240;
    return { x240: isA ? cx : cx - 240, y240: cy - 120, ep: isA ? c.epochs[state.epA] : c.epochs[state.epB], tag: isA ? "A" : "B" };
  }

  function refreshHover() {
    const c = currentCase();
    const tip = $("hoverTip");
    if (!c || state.loading || !isRevealed(c) || !state.showOverlay || !state.lastPointer) {
      tip.style.display = "none";
      return;
    }
    const mapped = pointerToCutoutAndEpoch(state.lastPointer.clientX, state.lastPointer.clientY, c);
    if (!mapped || !mapped.ep.overlays || !mapped.ep.overlays.length) {
      tip.style.display = "none";
      return;
    }
    let best = null, bd = 12;
    for (const d of mapped.ep.overlays) {
      const dist = Math.hypot(d.x - mapped.x240, d.y - mapped.y240);
      if (dist < bd) { bd = dist; best = d; }
    }
    if (!best) { tip.style.display = "none"; return; }
    tip.style.display = "block";
    tip.textContent = `[${mapped.tag}] ${best.is_target ? "[TARGET] " : ""}mag=${best.mag} | T2=${best.t2 >= 0 ? "+" : ""}${best.t2} (${best.keep_t2 ? "KEEP" : "REJECT"}) | APP=${best.app} (${best.keep_app ? "KEEP" : "REJECT"})`;
  }

  canvas.addEventListener("pointerdown", (ev) => {
    if (state.loading) return;
    if (state.viewMode === "wipe") {
      state.draggingWipe = true;
      const rect = canvas.getBoundingClientRect();
      state.wipePct = Math.max(5, Math.min(95, Math.round(((ev.clientX - rect.left) / rect.width) * 100)));
      $("rngWipe").value = String(state.wipePct);
      $("lblWipe").textContent = `${state.wipePct}%`;
      draw();
    } else if (ev.pointerType === "touch") {
      state.lastPointer = { clientX: ev.clientX, clientY: ev.clientY };
      refreshHover();
    }
  });
  window.addEventListener("pointerup", () => { state.draggingWipe = false; });

  canvas.addEventListener("click", (ev) => {
    const c = currentCase();
    if (!c || state.loading || isRevealed(c)) return;
    if (state.viewMode === "wipe") return; // Guessing disabled in Wipe mode to prevent drag misfires
    const mapped = pointerToCutoutAndEpoch(ev.clientX, ev.clientY, c);
    if (!mapped) return;
    const distPx = Math.hypot(mapped.x240 - c.target_xy[0], mapped.y240 - c.target_xy[1]);
    const distAs = distPx * c.scale_as;
    const hit = distPx <= HIT_RADIUS_PX;
    state.solved.set(c.id, { hit, distAs, clickXY: [mapped.x240, mapped.y240] });
    state.revealed.add(c.id);
    updateScore();
    renderStrip();
    renderInfo(c);
    draw();
  });

  canvas.addEventListener("pointermove", (ev) => {
    if (state.draggingWipe && state.viewMode === "wipe") {
      const rect = canvas.getBoundingClientRect();
      state.wipePct = Math.max(5, Math.min(95, Math.round(((ev.clientX - rect.left) / rect.width) * 100)));
      $("rngWipe").value = String(state.wipePct);
      $("lblWipe").textContent = `${state.wipePct}%`;
      draw();
      return;
    }
    state.lastPointer = { clientX: ev.clientX, clientY: ev.clientY };
    refreshHover();
  });

  canvas.addEventListener("pointerleave", () => {
    state.lastPointer = null;
    $("hoverTip").style.display = "none";
  });

  window.addEventListener("resize", () => updateScaleBar(currentCase()));

  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll(".tab-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.mode = b.dataset.mode;
      const list = visibleCases();
      if (list.length) selectCase(list[0].id);
    };
  });

  $("btnBlink").onclick = () => { state.blinking = !state.blinking; renderInfo(currentCase()); restartTimer(); };
  $("btnViewMode").onclick = () => {
    state.viewMode = state.viewMode === "blink" ? "wipe" : (state.viewMode === "wipe" ? "side" : "blink");
    const c = currentCase();
    renderInfo(c);
    updateScaleBar(c);
    draw();
    refreshHover();
    restartTimer();
  };
  $("btnPolarity").onclick = () => { state.negative = !state.negative; renderInfo(currentCase()); draw(); };
  $("btnOverlay").onclick = () => { state.showOverlay = !state.showOverlay; renderInfo(currentCase()); draw(); refreshHover(); };
  $("btnReveal").onclick = () => {
    const c = currentCase();
    if (!c) return;
    state.revealed.add(c.id);
    renderStrip();
    renderInfo(c);
    draw();
  };
  $("selEpochA").onchange = (e) => {
    const nxt = Number(e.target.value);
    if (nxt === state.epB) {
      state.epB = state.epA;
      $("selEpochB").value = String(state.epB);
    }
    state.epA = nxt;
    renderInfo(currentCase());
    draw();
    refreshHover();
  };
  $("selEpochB").onchange = (e) => {
    const nxt = Number(e.target.value);
    if (nxt === state.epA) {
      state.epA = state.epB;
      $("selEpochA").value = String(state.epA);
    }
    state.epB = nxt;
    renderInfo(currentCase());
    draw();
    refreshHover();
  };
  $("rngSpeed").oninput = (e) => { state.speedMs = Number(e.target.value); $("lblSpeed").textContent = `${(state.speedMs / 1000).toFixed(2)}s`; restartTimer(); };
  $("rngWipe").oninput = (e) => { state.wipePct = Number(e.target.value); $("lblWipe").textContent = `${state.wipePct}%`; draw(); refreshHover(); };

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
    if (e.code === "Space") { e.preventDefault(); $("btnBlink").click(); }
    if (e.key === "a" || e.key === "A") { state.blinking = false; state.showingB = false; renderInfo(currentCase()); draw(); refreshHover(); restartTimer(); }
    if (e.key === "b" || e.key === "B") { state.blinking = false; state.showingB = true; renderInfo(currentCase()); draw(); refreshHover(); restartTimer(); }
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const list = visibleCases();
      if (!list.length) return;
      const idx = list.findIndex((x) => x.id === state.caseId);
      const next = (idx + (e.key === "ArrowRight" ? 1 : list.length - 1)) % list.length;
      selectCase(list[next].id);
    }
  });

  function validateCases(list) {
    if (!Array.isArray(list) || !list.length) {
      throw new Error("Invalid cases.json format: expected non-empty cases array.");
    }
    for (const c of list) {
      if (!c || typeof c.id !== "string" || typeof c.category !== "string" || typeof c.archive !== "string" || !Array.isArray(c.epochs) || c.epochs.length < 2) {
        throw new Error("Invalid case schema: each case must include at least two epochs.");
      }
      for (const ep of c.epochs) {
        if (!ep || typeof ep.image !== "string" || !ep.image.trim() || typeof ep.date !== "string" || typeof ep.plate_num !== "string") {
          throw new Error("Invalid case schema: malformed epoch entry.");
        }
      }
      if (!Array.isArray(c.default_pair) || c.default_pair.length !== 2 ||
          !Number.isInteger(c.default_pair[0]) || !Number.isInteger(c.default_pair[1]) ||
          c.default_pair[0] < 0 || c.default_pair[0] >= c.epochs.length ||
          c.default_pair[1] < 0 || c.default_pair[1] >= c.epochs.length) {
        throw new Error("Invalid case schema: default_pair must contain in-bounds integer indices.");
      }
      if (!Array.isArray(c.target_xy) || c.target_xy.length !== 2 ||
          !Number.isFinite(c.target_xy[0]) || !Number.isFinite(c.target_xy[1]) ||
          !Number.isFinite(c.scale_as) || c.scale_as <= 0) {
        throw new Error("Invalid case schema: missing valid target_xy or scale_as.");
      }
    }
  }

  async function initLoad() {
    setStatus("Loading case catalog...");
    try {
      const r = await fetch("data/cases.json");
      if (!r.ok) throw new Error(`HTTP ${r.status} loading case catalog.`);
      const payload = await r.json();
      const list = Array.isArray(payload) ? payload : payload?.cases;
      validateCases(list);
      state.cases = list;
      updateScore();
      const vis = visibleCases();
      if (vis.length) await selectCase(vis[0].id);
    } catch (err) {
      state.loading = false;
      setStatus(err.message || "Failed to load Space data.", true, initLoad);
    }
  }

  initLoad();
})();
