const SVG_NS = 'http://www.w3.org/2000/svg';

function elSvg(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) node.setAttribute(k, String(v));
  }
  return node;
}

/**
 * Renders the continuous primary joint angle/excursion waveform across the video duration
 * with shaded Rep bands, turning-point dots, live playhead line, and click-to-seek / select rep.
 */
export function renderSignalTimeline({
  svgEl,
  frames,
  clipFeatures,
  reps,
  selectedRepIndex = -1,
  currentTimeSec = 0,
  onSeekTime = null,
  onSelectRep = null,
}) {
  if (!svgEl) return;
  svgEl.innerHTML = '';

  if (!frames || frames.length < 2 || !clipFeatures) return;

  const W = 760;
  const H = 165;
  const pad = { top: 20, right: 18, bottom: 26, left: 42 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  svgEl.setAttribute('viewBox', `0 0 ${W} ${H}`);

  const sig = clipFeatures.primarySignal;
  const validVals = sig.filter(Number.isFinite);
  const minV = validVals.length > 0 ? Math.min(...validVals) : 0;
  const maxV = validVals.length > 0 ? Math.max(...validVals) : 100;
  const spanV = Math.max(10, maxV - minV);
  const yMin = minV - 0.08 * spanV;
  const yMax = maxV + 0.10 * spanV;
  const dur = Math.max(0.5, frames[frames.length - 1].tSec);

  const xOf = (sec) => pad.left + (Math.max(0, Math.min(dur, sec)) / dur) * plotW;
  const yOf = (val) => pad.top + (1 - (val - yMin) / (yMax - yMin)) * plotH;

  // Grid lines & Y-axis ticks
  for (let g = 0; g <= 3; g++) {
    const v = yMin + (g / 3) * (yMax - yMin);
    const y = yOf(v);
    svgEl.appendChild(
      elSvg('line', {
        x1: pad.left,
        y1: y,
        x2: W - pad.right,
        y2: y,
        stroke: 'rgba(148, 163, 184, 0.14)',
        'stroke-width': 1,
      })
    );
    const txt = elSvg('text', {
      x: pad.left - 6,
      y: y + 4,
      fill: '#64748b',
      'font-size': 10,
      'text-anchor': 'end',
    });
    txt.textContent = `${Math.round(v)}${clipFeatures.signalUnit}`;
    svgEl.appendChild(txt);
  }

  // Time axis ticks
  const tickStep = dur <= 15 ? 2 : dur <= 40 ? 5 : 10;
  for (let t = 0; t <= dur; t += tickStep) {
    const x = xOf(t);
    const lbl = elSvg('text', {
      x,
      y: H - 7,
      fill: '#64748b',
      'font-size': 10,
      'text-anchor': 'middle',
    });
    lbl.textContent = `${t}s`;
    svgEl.appendChild(lbl);
  }

  // Rep shaded bands
  reps.forEach((rep, idx) => {
    const x0 = xOf(rep.startSec);
    const x1 = xOf(rep.endSec);
    const isSel = idx === selectedRepIndex;
    const hasWarn = rep.flags && rep.flags.length > 0;

    const fill = isSel
      ? 'rgba(56, 189, 248, 0.25)'
      : hasWarn
      ? 'rgba(255, 106, 26, 0.16)'
      : idx % 2 === 0
      ? 'rgba(14, 165, 233, 0.12)'
      : 'rgba(20, 184, 166, 0.12)';
    const stroke = isSel
      ? '#38bdf8'
      : hasWarn
      ? 'rgba(255, 140, 66, 0.55)'
      : 'rgba(56, 189, 248, 0.30)';

    const rect = elSvg('rect', {
      x: x0,
      y: pad.top,
      width: Math.max(3, x1 - x0),
      height: plotH,
      rx: 4,
      fill,
      stroke,
      'stroke-width': isSel ? 1.8 : 1,
      class: 'rep-band-rect',
    });
    rect.style.cursor = 'pointer';
    rect.addEventListener('click', (ev) => {
      ev.stopPropagation();
      if (onSelectRep) onSelectRep(idx);
    });
    svgEl.appendChild(rect);

    const badge = elSvg('text', {
      x: (x0 + x1) * 0.5,
      y: pad.top + 13,
      fill: isSel ? '#f8fafc' : hasWarn ? '#ffb07a' : '#94a3b8',
      'font-size': 10.5,
      'font-weight': '600',
      'text-anchor': 'middle',
      'pointer-events': 'none',
    });
    badge.textContent = `R${rep.repNumber}`;
    svgEl.appendChild(badge);
  });

  // Signal polyline (split across null gaps)
  let pathParts = [];
  for (let i = 0; i < frames.length; i++) {
    const v = sig[i];
    if (!Number.isFinite(v)) {
      if (pathParts.length > 1) {
        svgEl.appendChild(
          elSvg('path', {
            d: pathParts.join(' '),
            fill: 'none',
            stroke: '#38bdf8',
            'stroke-width': 2.2,
            'stroke-linejoin': 'round',
            'stroke-linecap': 'round',
            'pointer-events': 'none',
          })
        );
      }
      pathParts = [];
      continue;
    }
    const cmd = pathParts.length === 0 ? 'M' : 'L';
    pathParts.push(`${cmd}${xOf(frames[i].tSec).toFixed(1)},${yOf(v).toFixed(1)}`);
  }
  if (pathParts.length > 1) {
    svgEl.appendChild(
      elSvg('path', {
        d: pathParts.join(' '),
        fill: 'none',
        stroke: '#38bdf8',
        'stroke-width': 2.2,
        'stroke-linejoin': 'round',
        'stroke-linecap': 'round',
        'pointer-events': 'none',
      })
    );
  }

  // Rep turning-point dots
  reps.forEach((rep) => {
    const vTurn = sig[rep.turnFrame];
    if (Number.isFinite(vTurn)) {
      svgEl.appendChild(
        elSvg('circle', {
          cx: xOf(rep.turnSec),
          cy: yOf(vTurn),
          r: 4,
          fill: '#ff6a1a',
          stroke: '#09101f',
          'stroke-width': 1.4,
          'pointer-events': 'none',
        })
      );
    }
  });

  // Playhead vertical cursor
  const px = xOf(currentTimeSec);
  svgEl.appendChild(
    elSvg('line', {
      id: 'timelinePlayheadLine',
      x1: px,
      y1: pad.top - 4,
      x2: px,
      y2: pad.top + plotH + 4,
      stroke: '#f8fafc',
      'stroke-width': 2,
      'pointer-events': 'none',
    })
  );

  // Click anywhere on background to seek video
  svgEl.style.cursor = 'crosshair';
  svgEl.onclick = (ev) => {
    if (!onSeekTime) return;
    const box = svgEl.getBoundingClientRect();
    const relX = ((ev.clientX - box.left) / Math.max(1, box.width)) * W;
    const sec = ((relX - pad.left) / plotW) * dur;
    onSeekTime(Math.max(0, Math.min(dur, sec)));
  };
}

/**
 * Updates only the playhead line X position during 60fps video playback without rebuilding the SVG DOM.
 */
export function updateTimelinePlayhead(svgEl, frames, currentTimeSec) {
  if (!svgEl || !frames || frames.length < 2) return;
  const line = svgEl.querySelector('#timelinePlayheadLine');
  if (!line) return;
  const W = 760;
  const padLeft = 42;
  const plotW = W - padLeft - 18;
  const dur = Math.max(0.5, frames[frames.length - 1].tSec);
  const px = padLeft + (Math.max(0, Math.min(dur, currentTimeSec)) / dur) * plotW;
  line.setAttribute('x1', String(px));
  line.setAttribute('x2', String(px));
}

// ---------- Per-Rep Overview Trend Charts ----------

function createTrendCard({ title, legendItems, reps, seriesList, thresholdLines = [], yUnit = '' }) {
  const wrap = document.createElement('div');
  wrap.className = 'trend-chart-card';

  const head = document.createElement('div');
  head.className = 'trend-card-head';
  const h4 = document.createElement('h4');
  h4.textContent = title;
  head.appendChild(h4);

  const legend = document.createElement('div');
  legend.className = 'trend-legend';
  for (const item of legendItems) {
    const sp = document.createElement('span');
    sp.className = 'trend-legend-item';
    sp.innerHTML = `<i style="background:${item.color}"></i>${item.label}`;
    legend.appendChild(sp);
  }
  head.appendChild(legend);
  wrap.appendChild(head);

  const W = 460;
  const H = 185;
  const pad = { top: 18, right: 18, bottom: 28, left: 44 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const svg = elSvg('svg', { viewBox: `0 0 ${W} ${H}`, class: 'trend-svg' });

  // Collect all finite values across series + threshold lines
  const allVals = [];
  for (const s of seriesList) {
    for (const v of s.values) {
      if (Number.isFinite(v)) allVals.push(v);
    }
  }
  for (const th of thresholdLines) {
    if (Number.isFinite(th.value)) allVals.push(th.value);
  }

  if (reps.length === 0 || allVals.length === 0) {
    const empty = elSvg('text', {
      x: W / 2,
      y: H / 2,
      fill: '#64748b',
      'font-size': 12,
      'text-anchor': 'middle',
    });
    empty.textContent = '—';
    svg.appendChild(empty);
    wrap.appendChild(svg);
    return wrap;
  }

  let minV = Math.min(...allVals);
  let maxV = Math.max(...allVals);
  if (Math.abs(maxV - minV) < 4) {
    minV -= 2;
    maxV += 2;
  }
  const span = maxV - minV;
  const yMin = minV - 0.14 * span;
  const yMax = maxV + 0.16 * span;

  const xOfRep = (idx) =>
    reps.length === 1
      ? pad.left + plotW * 0.5
      : pad.left + (idx / (reps.length - 1)) * plotW;
  const yOf = (val) => pad.top + (1 - (val - yMin) / (yMax - yMin)) * plotH;

  // Horizontal grid
  for (let g = 0; g <= 3; g++) {
    const v = yMin + (g / 3) * (yMax - yMin);
    const y = yOf(v);
    svg.appendChild(
      elSvg('line', {
        x1: pad.left,
        y1: y,
        x2: W - pad.right,
        y2: y,
        stroke: 'rgba(148, 163, 184, 0.13)',
      })
    );
    const lbl = elSvg('text', {
      x: pad.left - 6,
      y: y + 3.5,
      fill: '#64748b',
      'font-size': 10,
      'text-anchor': 'end',
    });
    lbl.textContent = `${v.toFixed(Math.abs(v) < 10 ? 1 : 0)}${yUnit}`;
    svg.appendChild(lbl);
  }

  // X labels (R1, R2...)
  reps.forEach((rep, idx) => {
    const lbl = elSvg('text', {
      x: xOfRep(idx),
      y: H - 8,
      fill: '#94a3b8',
      'font-size': 10.5,
      'text-anchor': 'middle',
    });
    lbl.textContent = `R${rep.repNumber}`;
    svg.appendChild(lbl);
  });

  // Optional shaded range band between series[0] and series[1] (awesome for Triceps Top vs Bottom range!)
  if (seriesList.length === 2 && seriesList[0].bandWithNext) {
    const topPts = [];
    const botPts = [];
    for (let i = 0; i < reps.length; i++) {
      const v0 = seriesList[0].values[i];
      const v1 = seriesList[1].values[i];
      if (Number.isFinite(v0) && Number.isFinite(v1)) {
        topPts.push(`${xOfRep(i).toFixed(1)},${yOf(v0).toFixed(1)}`);
        botPts.unshift(`${xOfRep(i).toFixed(1)},${yOf(v1).toFixed(1)}`);
      }
    }
    if (topPts.length >= 2) {
      svg.appendChild(
        elSvg('polygon', {
          points: [...topPts, ...botPts].join(' '),
          fill: 'rgba(56, 189, 248, 0.13)',
        })
      );
    }
  }

  // Threshold dashed reference lines
  for (const th of thresholdLines) {
    if (!Number.isFinite(th.value)) continue;
    const y = yOf(th.value);
    svg.appendChild(
      elSvg('line', {
        x1: pad.left,
        y1: y,
        x2: W - pad.right,
        y2: y,
        stroke: th.color || 'rgba(251, 191, 36, 0.75)',
        'stroke-width': 1.3,
        'stroke-dasharray': '5 4',
      })
    );
    if (th.label) {
      const tl = elSvg('text', {
        x: W - pad.right - 2,
        y: y - 4,
        fill: th.color || '#fbbf24',
        'font-size': 9.5,
        'text-anchor': 'end',
      });
      tl.textContent = th.label;
      svg.appendChild(tl);
    }
  }

  // Plot lines & dots
  for (const s of seriesList) {
    const pts = [];
    for (let i = 0; i < reps.length; i++) {
      const v = s.values[i];
      if (Number.isFinite(v)) {
        pts.push(`${pts.length === 0 ? 'M' : 'L'}${xOfRep(i).toFixed(1)},${yOf(v).toFixed(1)}`);
      }
    }
    if (pts.length >= 2) {
      svg.appendChild(
        elSvg('path', {
          d: pts.join(' '),
          fill: 'none',
          stroke: s.color,
          'stroke-width': 2.4,
          'stroke-linecap': 'round',
          'stroke-linejoin': 'round',
        })
      );
    }
    for (let i = 0; i < reps.length; i++) {
      const v = s.values[i];
      if (!Number.isFinite(v)) continue;
      svg.appendChild(
        elSvg('circle', {
          cx: xOfRep(i),
          cy: yOf(v),
          r: 4.2,
          fill: s.color,
          stroke: '#09101f',
          'stroke-width': 1.4,
        })
      );
    }
  }

  wrap.appendChild(svg);
  return wrap;
}

export function renderOverviewTrendCharts({ containerEl, evaluation, settings, lang = 'zh-Hant' }) {
  if (!containerEl) return;
  containerEl.innerHTML = '';
  if (!evaluation || !evaluation.reps || evaluation.reps.length === 0) return;

  const { exerciseId, reps, intent } = evaluation;
  const en = lang === 'en';

  if (exerciseId === 'hip_hinge') {
    const th = settings.hip_hinge;
    const swayLim = intent === 'stability' ? th.maxHipSwaySdPct * 0.8 : th.maxHipSwaySdPct;

    containerEl.appendChild(
      createTrendCard({
        title: en ? 'Bottom Knee & Hip Angle Consistency (°)' : '逐 Rep 落底膝角與髖角一致性 (°)',
        legendItems: [
          { label: en ? 'Bottom Knee (°)' : '落底膝角 (°)', color: '#ff8c42' },
          { label: en ? 'Bottom Hip (°)' : '落底髖角 (°)', color: '#38bdf8' },
        ],
        reps,
        yUnit: '°',
        seriesList: [
          { color: '#ff8c42', values: reps.map((r) => r.kneeBottomDeg) },
          { color: '#38bdf8', values: reps.map((r) => r.hipBottomDeg) },
        ],
      })
    );

    containerEl.appendChild(
      createTrendCard({
        title: en ? 'Hip Midpoint Trajectory Sway SD (% Torso)' : '逐 Rep 髖中點軌跡浮動 SD (% 軀幹長)',
        legendItems: [
          { label: en ? 'Hip Sway SD (%)' : '軌跡浮動 SD (%)', color: '#14b8a6' },
        ],
        reps,
        yUnit: '%',
        thresholdLines: [
          {
            value: swayLim,
            color: '#fbbf24',
            label: en ? `Limit ${swayLim.toFixed(1)}%` : `門檻 ${swayLim.toFixed(1)}%`,
          },
        ],
        seriesList: [{ color: '#14b8a6', values: reps.map((r) => r.hipSwaySdPct) }],
      })
    );
  } else if (exerciseId === 'row') {
    const th = settings.row;
    containerEl.appendChild(
      createTrendCard({
        title: en
          ? 'Left (L) vs Right (R) Upper-Trap Comp Proxy (%)'
          : '左 (L) vs 右 (R) 上斜方代償代理指標 (%)',
        legendItems: [
          { label: en ? 'Left (L) Proxy' : '左邊 (L) 代償代理', color: '#38bdf8' },
          { label: en ? 'Right (R) Proxy' : '右邊 (R) 代償代理', color: '#ff6a1a' },
        ],
        reps,
        yUnit: '%',
        thresholdLines: [
          {
            value: th.maxTrapSinglePct,
            color: 'rgba(251, 191, 36, 0.7)',
            label: en ? `Max ${th.maxTrapSinglePct}%` : `單側上限 ${th.maxTrapSinglePct}%`,
          },
        ],
        seriesList: [
          { color: '#38bdf8', values: reps.map((r) => r.trapProxyLPct) },
          { color: '#ff6a1a', values: reps.map((r) => r.trapProxyRPct) },
        ],
      })
    );

    containerEl.appendChild(
      createTrendCard({
        title: en
          ? 'Left (L) vs Right (R) Scapular Retraction Proxy (%)'
          : '左 (L) vs 右 (R) 肩胛後收幅度代理 (%)',
        legendItems: [
          { label: en ? 'Left (L) Pull' : '左邊 (L) 後收代理', color: '#38bdf8' },
          { label: en ? 'Right (R) Pull' : '右邊 (R) 後收代理', color: '#ff6a1a' },
          { label: en ? 'Trunk Sway' : '軀幹搖晃 SD', color: '#14b8a6' },
        ],
        reps,
        yUnit: '%',
        seriesList: [
          { color: '#38bdf8', values: reps.map((r) => r.retractProxyLPct) },
          { color: '#ff6a1a', values: reps.map((r) => r.retractProxyRPct) },
          { color: '#14b8a6', values: reps.map((r) => r.trunkSwayPct) },
        ],
      })
    );
  } else if (exerciseId === 'triceps') {
    const th = settings.triceps;
    const tLines = [
      {
        value: th.maxBottomElbowDeg,
        color: '#14b8a6',
        label: en ? `Stretch Limit ≤${th.maxBottomElbowDeg}°` : `落底深度門檻 ≤${th.maxBottomElbowDeg}°`,
      },
    ];
    if (intent === 'standard') {
      tLines.push({
        value: th.minTopElbowDeg,
        color: '#fbbf24',
        label: en ? `Lockout ≥${th.minTopElbowDeg}°` : `頂端鎖定 ≥${th.minTopElbowDeg}°`,
      });
    }

    containerEl.appendChild(
      createTrendCard({
        title: en
          ? 'Top Extension vs Bottom Stretch Elbow Angle (°)'
          : '頂端伸展角 vs 落底拉長角趨勢 (°)',
        legendItems: [
          { label: en ? 'Top Angle (°)' : '頂端肘角 (°)', color: '#38bdf8' },
          { label: en ? 'Bottom Angle (°)' : '落底肘角 (°)', color: '#ff6a1a' },
        ],
        reps,
        yUnit: '°',
        thresholdLines: tLines,
        seriesList: [
          { color: '#38bdf8', values: reps.map((r) => r.topElbowDeg), bandWithNext: true },
          { color: '#ff6a1a', values: reps.map((r) => r.bottomElbowDeg) },
        ],
      })
    );

    containerEl.appendChild(
      createTrendCard({
        title: en
          ? 'Elbow Flare (°) & L−R Elbow Height Diff (%)'
          : '雙肘外張角 (°) 與左右肘高度差 (%)',
        legendItems: [
          { label: en ? 'Elbow Flare (°)' : '雙肘外張 (°)', color: '#fbbf24' },
          { label: en ? 'L−R Height (%)' : '左右高度差 (%)', color: '#14b8a6' },
        ],
        reps,
        yUnit: '',
        seriesList: [
          { color: '#fbbf24', values: reps.map((r) => r.elbowFlareDeg) },
          { color: '#14b8a6', values: reps.map((r) => r.elbowHeightDiffLRPct) },
        ],
      })
    );
  }
}
