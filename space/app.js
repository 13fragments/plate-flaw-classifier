/* Glass-Plate Blink Comparator — zero-dependency static observatory instrument. */
(() => {
  const $ = (id) => document.getElementById(id);
  const canvas = $("plateCanvas");
  const ctx = canvas.getContext("2d");

  const state = {
    cases: [],
    mode: "quiz", // quiz | failures | all
    caseId: null,
    epA: 0,
    epB: 1,
    showingB: false,
    blinking: true,
    viewMode: "blink", // blink | wipe | side
    wipePct: 50,
    negative: false,
    showOverlay: false,
    speedMs: 650,
    timer: null,
    imgCache: new Map(),
    revealed: new Set(),
    solved: new Map(), // id -> { hit: bool, distAs: number, clickXY: [x,y] }
    hoverDet: null,
    draggingWipe: false,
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

  function loadImg(src) {
    if (state.imgCache.has(src)) return state.imgCache.get(src);
    const p = new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = reject;
      im.src = src;
    });
    state.imgCache.set(src, p);
    return p;
  }

  function restartTimer() {
    if (state.timer) clearInterval(state.timer);
    state.timer = null;
    if (state.blinking && state.viewMode === "blink") {
      state.timer = setInterval(() => {
        state.showingB = !state.showingB;
        draw();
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
      let label = c.name;
      if (state.mode === "quiz" && !state.revealed.has(c.id)) {
        label = `Plate #${idx + 1} (${c.archive.split(" ")[0]})`;
      }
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

  async function selectCase(id) {
    const c = state.cases.find((x) => x.id === id) || visibleCases()[0];
    if (!c) return;
    state.caseId = c.id;
    state.epA = c.default_pair[0];
    state.epB = c.default_pair[1];
    state.showingB = false;
    state.hoverDet = null;
    if (state.mode !== "quiz") state.showOverlay = true;
    populateEpochSelects(c);
    renderStrip();
    renderInfo(c);
    await Promise.all(c.epochs.map((e) => loadImg(e.image)));
    updateScaleBar(c);
    draw();
    restartTimer();
  }

  function updateScaleBar(c) {
    // Choose a clean round arcsec bar (~40-65 canvas px on 480px canvas where 1 cutout px = 2 canvas px)
    const targetAs = c.scale_as >= 2.0 ? 60 : 30;
    const widthPx = Math.round((targetAs / c.scale_as) * 2);
    $("scaleLine").style.width = `${widthPx}px`;
    $("scaleLabel").textContent = `${targetAs}"`;
  }

  function formatCall(ok, scoreStr, isRef) {
    if (isRef) return `<span class="pill ref">Ref plate</span>`;
    if (scoreStr == null) return `<span class="pill none">Undetected</span>`;
    return `<span class="pill ${ok ? "keep" : "drop"}">${ok ? "STAR" : "FLAW"} (${scoreStr})</span>`;
  }

  function renderLightCurve(c) {
    const wrap = $("lcWrap");
    const pts = c.epochs.map((e, idx) => ({
      idx, year: e.year || idx, date: e.date,
      mag: e.target_obs ? e.target_obs.mag : null,
      keepT2: e.target_obs ? e.target_obs.keep_t2 : null,
      keepApp: e.target_obs ? e.target_obs.keep_app : null,
      refOnly: e.ref_only,
    }));
    const valid = pts.filter((p) => p.mag != null);
    if (!valid.length) {
      wrap.innerHTML = `<div style="color:var(--muted);font:12px var(--mono);padding:8px">Single-plate defect — absent on overlapping epochs.</div>`;
      return;
    }
    const W = 440, H = 128, padL = 42, padR = 18, padT = 16, padB = 26;
    const minY = Math.min(...pts.map((p) => p.year));
    const maxY = Math.max(...pts.map((p) => p.year));
    const spanY = Math.max(maxY - minY, 0.05);
    const minM = Math.min(...valid.map((p) => p.mag)) - 0.5;
    const maxM = Math.max(...valid.map((p) => p.mag)) + 0.7;
    const spanM = Math.max(maxM - minM, 1.0);

    const xOf = (yr) => padL + ((yr - minY) / spanY) * (W - padL - padR);
    const yOf = (m) => padT + ((m - minM) / spanM) * (H - padT - padB); // smaller mag = brighter = higher

    let linePts = valid.map((p) => `${xOf(p.year).toFixed(1)},${yOf(p.mag).toFixed(1)}`).join(" ");
    let dots = "";
    pts.forEach((p) => {
      const cx = xOf(p.year).toFixed(1);
      if (p.mag != null) {
        const cy = yOf(p.mag).toFixed(1);
        const col = p.keepT2 ? "#46b988" : "#e05d59";
        const ring = p.keepT2 && !p.keepApp ? `<circle cx="${cx}" cy="${cy}" r="7.5" fill="none" stroke="#e2a84b" stroke-width="1.5" stroke-dasharray="2.5 2"/>` : "";
        dots += `${ring}<circle cx="${cx}" cy="${cy}" r="4.2" fill="${col}" stroke="#0b0e0d" stroke-width="1.2"><title>${p.date}: mag ${p.mag}</title></circle>`;
      } else {
        const cy = (H - padB - 4).toFixed(1);
        const lbl = p.refOnly ? "R" : "↓";
        dots += `<text x="${cx}" y="${cy}" text-anchor="middle" fill="${p.refOnly ? "#6aa4d9" : "#7f8a82"}" font-size="11" font-family="IBM Plex Mono,monospace"><title>${p.date}: ${p.refOnly ? "Reference plate (detected)" : "Below plate limit"}</title>${lbl}</text>`;
      }
    });

    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Instrumental light curve">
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
    if (!rev) {
      fb.className = "feedback";
      fb.textContent = "Watch the plate blink. Every steady star stays locked in place. Click the star (or dust flaw) that brightens, fades, or vanishes.";
      $("viewHint").textContent = "Click the object that changed";
      $("infoKicker").textContent = `${c.archive} · Hidden Target`;
      $("infoTitle").textContent = "Click the glass plate to make your call";
      $("revealBody").classList.add("blur-hidden");
    } else {
      $("revealBody").classList.remove("blur-hidden");
      $("viewHint").textContent = "Hover detections with Overlay on";
      $("infoKicker").textContent = `${c.archive} · ${c.field}`;
      $("infoTitle").textContent = c.name;
      if (c.category.startsWith("failure")) {
        fb.className = "feedback fail";
        fb.textContent = c.category === "failure_fn"
          ? "Honest Failure (False Negative): T2 rejected all 4 epochs of this blended double star while APPLAUSE kept them."
          : "Honest Failure (False Positive): This round pinhole mimics a star PSF closely enough to score +2.75 on a single plate.";
      } else if (sol) {
        fb.className = sol.hit ? "feedback hit" : "feedback miss";
        const qList = visibleCases();
        const nextIdx = (qList.findIndex((x) => x.id === c.id) + 1) % qList.length;
        const nextId = qList[nextIdx]?.id;
        const msg = sol.hit
          ? `Direct hit (${sol.distAs.toFixed(1)}" from ${c.name}). ${c.category === "flaw_caught" ? "Trick case: that spot is a single-plate dust speck, not a star." : "Inspect the model verdicts on the right."}`
          : `Missed by ${sol.distAs.toFixed(1)}". Target ${c.name} is now marked with the amber dashed reticle.`;
        fb.innerHTML = `${msg} <button class="btn primary" style="margin-left:8px;padding:4px 9px" id="btnNextCase">Next plate &rarr;</button>`;
        const nb = $("btnNextCase");
        if (nb && nextId) nb.onclick = () => selectCase(nextId);
      } else {
        fb.className = "feedback";
        fb.textContent = `Revealed ${c.name}. Toggle Catalog Overlay or drag Wipe mode to compare both epochs pixel-by-pixel.`;
      }
    }

    $("metaGrid").innerHTML = `
      <div class="meta-box"><span class="k">Classification</span><span class="v">${c.vsx_type}</span></div>
      <div class="meta-box"><span class="k">Catalog Range</span><span class="v">${c.vsx_range}</span></div>
      <div class="meta-box"><span class="k">Rank / Recovery</span><span class="v">${c.rank_note}</span></div>
      <div class="meta-box"><span class="k">Sky Coordinates</span><span class="v">${c.ra.toFixed(4)}°, ${c.dec >= 0 ? "+" : ""}${c.dec.toFixed(4)}°</span></div>
    `;
    $("infoBlurb").textContent = c.blurb;

    const tb = $("epochRows");
    tb.innerHTML = "";
    c.epochs.forEach((ep, i) => {
      const tr = document.createElement("tr");
      if (i === state.epA || i === state.epB) tr.className = "active-ep";
      const o = ep.target_obs;
      const mStr = ep.ref_only ? "ref" : (o ? o.mag.toFixed(2) : "—");
      tr.innerHTML = `
        <td><strong>${ep.plate_num}</strong><br><span style="color:var(--muted)">${ep.date} (${ep.emulsion})</span></td>
        <td>${mStr}</td>
        <td>${formatCall(o?.keep_app, o ? o.app.toFixed(2) : null, ep.ref_only)}</td>
        <td>${formatCall(o?.keep_t2, o ? (o.t2 >= 0 ? "+" : "") + o.t2.toFixed(2) : null, ep.ref_only)}</td>
      `;
      tb.appendChild(tr);
    });
    renderLightCurve(c);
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

  async function draw() {
    const c = currentCase();
    if (!c) return;
    const epA = c.epochs[state.epA];
    const epB = c.epochs[state.epB];
    const [imA, imB] = await Promise.all([loadImg(epA.image), loadImg(epB.image)]);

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
      ctx.beginPath();
      ctx.rect(0, 0, splitX, 480);
      ctx.clip();
      ctx.drawImage(imA, 0, 0, 480, 480);
      ctx.restore();
      ctx.filter = "none";
      ctx.strokeStyle = "#e2a84b";
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(splitX, 0); ctx.lineTo(splitX, 480); ctx.stroke();
      drawOverlayForEpoch(epA, c, 0, 0, 2);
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

  canvas.addEventListener("pointerdown", (ev) => {
    if (state.viewMode === "wipe") {
      state.draggingWipe = true;
      const rect = canvas.getBoundingClientRect();
      state.wipePct = Math.max(5, Math.min(95, Math.round(((ev.clientX - rect.left) / rect.width) * 100)));
      $("rngWipe").value = String(state.wipePct);
      $("lblWipe").textContent = `${state.wipePct}%`;
      draw();
    }
  });
  window.addEventListener("pointerup", () => { state.draggingWipe = false; });

  canvas.addEventListener("click", (ev) => {
    const c = currentCase();
    if (!c || state.viewMode !== "blink") return;
    if (isRevealed(c)) return;
    const rect = canvas.getBoundingClientRect();
    const x240 = ((ev.clientX - rect.left) / rect.width) * 240;
    const y240 = ((ev.clientY - rect.top) / rect.height) * 240;
    const distPx = Math.hypot(x240 - c.target_xy[0], y240 - c.target_xy[1]);
    const distAs = distPx * c.scale_as;
    const hit = distPx <= 17.5;
    state.solved.set(c.id, { hit, distAs, clickXY: [x240, y240] });
    state.revealed.add(c.id);
    updateScore();
    renderStrip();
    renderInfo(c);
    draw();
  });

  canvas.addEventListener("mousemove", (ev) => {
    if (state.draggingWipe && state.viewMode === "wipe") {
      const rect = canvas.getBoundingClientRect();
      state.wipePct = Math.max(5, Math.min(95, Math.round(((ev.clientX - rect.left) / rect.width) * 100)));
      $("rngWipe").value = String(state.wipePct);
      $("lblWipe").textContent = `${state.wipePct}%`;
      draw();
      return;
    }
    const c = currentCase();
    const tip = $("hoverTip");
    if (!c || !isRevealed(c) || !state.showOverlay || state.viewMode === "side") {
      tip.style.display = "none";
      return;
    }
    const ep = (state.viewMode === "blink" && state.showingB) ? c.epochs[state.epB] : c.epochs[state.epA];
    if (!ep.overlays || !ep.overlays.length) { tip.style.display = "none"; return; }
    const rect = canvas.getBoundingClientRect();
    const x240 = ((ev.clientX - rect.left) / rect.width) * 240;
    const y240 = ((ev.clientY - rect.top) / rect.height) * 240;
    let best = null, bd = 12;
    for (const d of ep.overlays) {
      const dist = Math.hypot(d.x - x240, d.y - y240);
      if (dist < bd) { bd = dist; best = d; }
    }
    if (!best) { tip.style.display = "none"; return; }
    tip.style.display = "block";
    tip.textContent = `${best.is_target ? "[TARGET] " : ""}mag=${best.mag} | T2=${best.t2 >= 0 ? "+" : ""}${best.t2} (${best.keep_t2 ? "STAR" : "FLAW"}) | APP=${best.app}`;
  });

  canvas.addEventListener("mouseleave", () => { $("hoverTip").style.display = "none"; });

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
    renderInfo(currentCase());
    draw();
    restartTimer();
  };
  $("btnPolarity").onclick = () => { state.negative = !state.negative; renderInfo(currentCase()); draw(); };
  $("btnOverlay").onclick = () => { state.showOverlay = !state.showOverlay; renderInfo(currentCase()); draw(); };
  $("btnReveal").onclick = () => {
    const c = currentCase();
    state.revealed.add(c.id);
    renderStrip();
    renderInfo(c);
    draw();
  };
  $("selEpochA").onchange = (e) => { state.epA = Number(e.target.value); renderInfo(currentCase()); draw(); };
  $("selEpochB").onchange = (e) => { state.epB = Number(e.target.value); renderInfo(currentCase()); draw(); };
  $("rngSpeed").oninput = (e) => { state.speedMs = Number(e.target.value); $("lblSpeed").textContent = `${(state.speedMs / 1000).toFixed(2)}s`; restartTimer(); };
  $("rngWipe").oninput = (e) => { state.wipePct = Number(e.target.value); $("lblWipe").textContent = `${state.wipePct}%`; draw(); };

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
    if (e.code === "Space") { e.preventDefault(); $("btnBlink").click(); }
    if (e.key === "a" || e.key === "A") { state.blinking = false; state.showingB = false; renderInfo(currentCase()); draw(); restartTimer(); }
    if (e.key === "b" || e.key === "B") { state.blinking = false; state.showingB = true; renderInfo(currentCase()); draw(); restartTimer(); }
  });

  fetch("data/cases.json")
    .then((r) => r.json())
    .then((payload) => {
      state.cases = payload.cases;
      updateScore();
      selectCase(visibleCases()[0].id);
    });
})();
