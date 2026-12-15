import { LM, POSE_CONNECTIONS } from './config.js';

/**
 * Computes the exact rendered video content rectangle (accounting for object-fit: contain letterboxing)
 * in CSS pixels relative to the overlay canvas element's top-left origin.
 */
export function getVideoContainRect(videoEl, canvasEl) {
  const canvasRect = canvasEl.getBoundingClientRect();
  const videoRect = videoEl.getBoundingClientRect();

  const boxW = Math.max(1, videoRect.width || canvasRect.width || 1);
  const boxH = Math.max(1, videoRect.height || canvasRect.height || 1);
  const vw = videoEl.videoWidth || 720;
  const vh = videoEl.videoHeight || 1280;

  const boxAspect = boxW / boxH;
  const videoAspect = vw / Math.max(1, vh);

  let drawW, drawH, innerX, innerY;
  if (videoAspect > boxAspect) {
    drawW = boxW;
    drawH = boxW / videoAspect;
    innerX = 0;
    innerY = (boxH - drawH) * 0.5;
  } else {
    drawH = boxH;
    drawW = boxH * videoAspect;
    innerY = 0;
    innerX = (boxW - drawW) * 0.5;
  }

  const offsetX = (videoRect.left - canvasRect.left) + innerX;
  const offsetY = (videoRect.top - canvasRect.top) + innerY;

  return { drawW, drawH, offsetX, offsetY };
}

function drawPillTag(ctx, x, y, text, bgColor, textColor = '#f8fafc', borderColor = null, bounds = null) {
  ctx.save();
  ctx.font = '600 12px -apple-system, BlinkMacSystemFont, "PingFang TC", "Microsoft JhengHei", sans-serif';
  const padX = 7;
  const h = 21;
  const w = ctx.measureText(text).width + padX * 2;
  let cx = x;
  let cy = y;
  if (bounds) {
    cx = Math.max(bounds.minX + w * 0.5 + 2, Math.min(bounds.maxX - w * 0.5 - 2, cx));
    cy = Math.max(bounds.minY + h * 0.5 + 2, Math.min(bounds.maxY - h * 0.5 - 2, cy));
  }
  const rx = cx - w / 2;
  const ry = cy - h / 2;

  ctx.beginPath();
  if (ctx.roundRect) {
    ctx.roundRect(rx, ry, w, h, 6);
  } else {
    ctx.rect(rx, ry, w, h);
  }
  ctx.fillStyle = bgColor;
  ctx.fill();
  if (borderColor) {
    ctx.strokeStyle = borderColor;
    ctx.lineWidth = 1.25;
    ctx.stroke();
  }
  ctx.fillStyle = textColor;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, cx, cy + 0.5);
  ctx.restore();
}

export function findNearestFrameIndex(frames, timeSec) {
  if (!frames || frames.length === 0) return -1;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].tSec < timeSec) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(frames[lo - 1].tSec - timeSec) < Math.abs(frames[lo].tSec - timeSec)) {
    return lo - 1;
  }
  return lo;
}

export function renderPoseOverlay({
  canvas,
  videoEl,
  frames,
  clipFeatures,
  currentTimeSec,
  visThreshold = 0.5,
  options = {
    showSkeleton: true,
    showLRLabels: true,
    showAngles: true,
    showTrail: true,
  },
  lang = 'zh-Hant',
}) {
  if (!canvas || !videoEl) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 1 || rect.height < 1) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.max(1, Math.round(rect.width * dpr));
  const targetH = Math.max(1, Math.round(rect.height * dpr));

  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!frames || frames.length === 0) {
    ctx.restore();
    return;
  }

  const fIdx = findNearestFrameIndex(frames, currentTimeSec);
  if (fIdx < 0) {
    ctx.restore();
    return;
  }

  const frame = frames[fIdx];
  const lms = frame?.landmarks;
  if (!lms) {
    ctx.restore();
    return;
  }

  // Exact scale from CSS pixels of canvas bounding box to physical canvas buffer pixels
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  ctx.setTransform(scaleX, 0, 0, scaleY, 0, 0);

  const { drawW, drawH, offsetX, offsetY } = getVideoContainRect(videoEl, canvas);
  const pillBounds = {
    minX: offsetX,
    maxX: offsetX + drawW,
    minY: offsetY,
    maxY: offsetY + drawH,
  };
  const mapPt = (idx) => ({
    x: offsetX + lms[idx].x * drawW,
    y: offsetY + lms[idx].y * drawH,
    vis: lms[idx].visibility ?? 0,
  });

  // 1) Hip Midpoint Trajectory Trail (especially useful for Hip Hinge stability visualization!)
  if (options.showTrail && clipFeatures?.exerciseId === 'hip_hinge') {
    const startTrail = Math.max(0, fIdx - 42);
    ctx.save();
    ctx.beginPath();
    let started = false;
    for (let i = startTrail; i <= fIdx; i++) {
      const fl = frames[i]?.landmarks;
      if (!fl) continue;
      const lh = fl[LM.LEFT_HIP];
      const rh = fl[LM.RIGHT_HIP];
      if (Math.max(lh.visibility, rh.visibility) < visThreshold * 0.8) continue;
      const wL = Math.max(0.05, lh.visibility);
      const wR = Math.max(0.05, rh.visibility);
      const mx = offsetX + ((lh.x * wL + rh.x * wR) / (wL + wR)) * drawW;
      const my = offsetY + ((lh.y * wL + rh.y * wR) / (wL + wR)) * drawH;
      if (!started) {
        ctx.moveTo(mx, my);
        started = true;
      } else {
        ctx.lineTo(mx, my);
      }
    }
    ctx.strokeStyle = 'rgba(20, 184, 166, 0.9)';
    ctx.lineWidth = 3;
    ctx.stroke();

    // Current hip midpoint marker
    const lhNow = mapPt(LM.LEFT_HIP);
    const rhNow = mapPt(LM.RIGHT_HIP);
    const wL = Math.max(0.05, lhNow.vis);
    const wR = Math.max(0.05, rhNow.vis);
    const hmx = (lhNow.x * wL + rhNow.x * wR) / (wL + wR);
    const hmy = (lhNow.y * wL + rhNow.y * wR) / (wL + wR);
    ctx.beginPath();
    ctx.arc(hmx, hmy, 6, 0, Math.PI * 2);
    ctx.fillStyle = '#14b8a6';
    ctx.fill();
    ctx.strokeStyle = '#09101f';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.restore();
  }

  // 2) Skeleton Bones & 33 Landmarks
  if (options.showSkeleton) {
    for (const [aIdx, bIdx, side] of POSE_CONNECTIONS) {
      const pa = mapPt(aIdx);
      const pb = mapPt(bIdx);
      const bothVis = pa.vis >= visThreshold && pb.vis >= visThreshold;
      if (Math.min(pa.vis, pb.vis) < 0.15) continue;

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      if (!bothVis) {
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = 'rgba(251, 191, 36, 0.45)';
        ctx.lineWidth = 1.6;
      } else if (side === 'L') {
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.90)'; // Cyan = Anatomical Left
        ctx.lineWidth = 2.8;
      } else if (side === 'R') {
        ctx.strokeStyle = 'rgba(255, 106, 26, 0.90)'; // Orange = Anatomical Right
        ctx.lineWidth = 2.8;
      } else {
        ctx.strokeStyle = 'rgba(226, 232, 240, 0.80)';
        ctx.lineWidth = 2.4;
      }
      ctx.lineCap = 'round';
      ctx.stroke();
      ctx.restore();
    }

    // Draw all 33 landmark joints
    for (let idx = 0; idx < 33; idx++) {
      const p = mapPt(idx);
      if (p.vis < 0.12) continue;
      const isClear = p.vis >= visThreshold;
      const isMajor = idx >= 7 && idx <= 28 && !(idx >= 17 && idx <= 22);
      const radius = isMajor ? 4.6 : 2.8;

      ctx.save();
      ctx.beginPath();
      ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
      if (!isClear) {
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = 1.5;
        ctx.stroke();
      } else {
        const isLeft =
          idx === 7 ||
          idx === 11 ||
          idx === 13 ||
          idx === 15 ||
          idx === 23 ||
          idx === 25 ||
          idx === 27;
        const isRight =
          idx === 8 ||
          idx === 12 ||
          idx === 14 ||
          idx === 16 ||
          idx === 24 ||
          idx === 26 ||
          idx === 28;
        ctx.fillStyle = isLeft ? '#38bdf8' : isRight ? '#ff6a1a' : '#f8fafc';
        ctx.fill();
        ctx.strokeStyle = '#09101f';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  // 3) Anatomical Left (L) / Right (R) Verification Badges
  if (options.showLRLabels) {
    const lSh = mapPt(LM.LEFT_SHOULDER);
    const rSh = mapPt(LM.RIGHT_SHOULDER);
    const lblL = lang === 'en' ? 'L (Left)' : 'L 左';
    const lblR = lang === 'en' ? 'R (Right)' : 'R 右';

    if (clipFeatures?.exerciseId === 'hip_hinge') {
      const side = clipFeatures.trackedSide;
      const activeSh = side === 'L' ? lSh : rSh;
      if (activeSh.vis >= 0.3) {
        drawPillTag(
          ctx,
          activeSh.x,
          activeSh.y - 22,
          side === 'L' ? lblL : lblR,
          side === 'L' ? 'rgba(14, 165, 233, 0.88)' : 'rgba(255, 106, 26, 0.88)',
          '#f8fafc',
          null,
          pillBounds
        );
      }
    } else {
      if (lSh.vis >= 0.3) {
        drawPillTag(ctx, lSh.x, lSh.y - 20, lblL, 'rgba(14, 165, 233, 0.90)', '#f8fafc', null, pillBounds);
      }
      if (rSh.vis >= 0.3) {
        drawPillTag(ctx, rSh.x, rSh.y - 20, lblR, 'rgba(255, 106, 26, 0.90)', '#f8fafc', null, pillBounds);
      }
    }
  }

  // 4) Exercise-specific Live Angle & Proxy Guides
  if (options.showAngles && clipFeatures?.perFrame?.[fIdx]) {
    const pf = clipFeatures.perFrame[fIdx];
    const occTxt = lang === 'en' ? 'Low Vis' : '睇唔清';

    if (clipFeatures.exerciseId === 'hip_hinge') {
      const IDX = clipFeatures.landmarkIndices;
      const hipP = mapPt(IDX.HIP);
      const kneeP = mapPt(IDX.KNEE);
      const shP = mapPt(IDX.SH);
      const ankP = mapPt(IDX.ANKLE);

      const hipOk = Math.min(shP.vis, hipP.vis, kneeP.vis) >= visThreshold;
      const kneeOk = Math.min(hipP.vis, kneeP.vis, ankP.vis) >= visThreshold;

      drawPillTag(
        ctx,
        hipP.x + 36,
        hipP.y - 8,
        hipOk && Number.isFinite(pf.hipAngle)
          ? `${lang === 'en' ? 'Hip' : '髖'} ${pf.hipAngle.toFixed(0)}°`
          : `${lang === 'en' ? 'Hip' : '髖'} ${occTxt}`,
        'rgba(9, 16, 31, 0.84)',
        hipOk ? '#38bdf8' : '#fbbf24',
        'rgba(56, 189, 248, 0.45)',
        pillBounds
      );

      drawPillTag(
        ctx,
        kneeP.x + 38,
        kneeP.y,
        kneeOk && Number.isFinite(pf.kneeAngle)
          ? `${lang === 'en' ? 'Knee' : '膝'} ${pf.kneeAngle.toFixed(0)}°`
          : `${lang === 'en' ? 'Knee' : '膝'} ${occTxt}`,
        'rgba(9, 16, 31, 0.84)',
        kneeOk ? '#ff8c42' : '#fbbf24',
        'rgba(255, 140, 66, 0.45)',
        pillBounds
      );
    } else if (clipFeatures.exerciseId === 'row') {
      // Draw Ear-to-Shoulder gauge segments on Left & Right + horizontal shoulder tilt guide
      const lEar = mapPt(LM.LEFT_EAR);
      const rEar = mapPt(LM.RIGHT_EAR);
      const lSh = mapPt(LM.LEFT_SHOULDER);
      const rSh = mapPt(LM.RIGHT_SHOULDER);

      // Horizontal reference through lower shoulder
      if (lSh.vis >= visThreshold && rSh.vis >= visThreshold) {
        ctx.save();
        ctx.beginPath();
        ctx.setLineDash([5, 5]);
        const refY = Math.max(lSh.y, rSh.y);
        ctx.moveTo(Math.min(lSh.x, rSh.x) - 18, refY);
        ctx.lineTo(Math.max(lSh.x, rSh.x) + 18, refY);
        ctx.strokeStyle = 'rgba(20, 184, 166, 0.75)';
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();
      }

      if (lEar.vis >= visThreshold && lSh.vis >= visThreshold) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(lEar.x, lEar.y);
        ctx.lineTo(lSh.x, lSh.y);
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2.4;
        ctx.stroke();
        ctx.restore();
        const trapL = Math.max(0, clipFeatures.earRefBasePct - pf.earShLPct);
        drawPillTag(
          ctx,
          lSh.x - 28,
          lSh.y + 22,
          `L ${trapL.toFixed(1)}%`,
          'rgba(9, 16, 31, 0.86)',
          '#38bdf8',
          'rgba(56, 189, 248, 0.5)',
          pillBounds
        );
      }

      if (rEar.vis >= visThreshold && rSh.vis >= visThreshold) {
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(rEar.x, rEar.y);
        ctx.lineTo(rSh.x, rSh.y);
        ctx.strokeStyle = '#ff6a1a';
        ctx.lineWidth = 2.4;
        ctx.stroke();
        ctx.restore();
        const trapR = Math.max(0, clipFeatures.earRefBasePct - pf.earShRPct);
        drawPillTag(
          ctx,
          rSh.x + 28,
          rSh.y + 22,
          `R ${trapR.toFixed(1)}%`,
          'rgba(9, 16, 31, 0.86)',
          '#ff8c42',
          'rgba(255, 106, 26, 0.5)',
          pillBounds
        );
      }
    } else if (clipFeatures.exerciseId === 'triceps') {
      const lEl = mapPt(LM.LEFT_ELBOW);
      const rEl = mapPt(LM.RIGHT_ELBOW);
      const lWr = mapPt(LM.LEFT_WRIST);
      const rWr = mapPt(LM.RIGHT_WRIST);

      if (lEl.vis >= visThreshold && rEl.vis >= visThreshold) {
        ctx.save();
        ctx.beginPath();
        ctx.setLineDash([4, 4]);
        ctx.moveTo(lEl.x, lEl.y);
        ctx.lineTo(rEl.x, rEl.y);
        ctx.strokeStyle = 'rgba(20, 184, 166, 0.7)';
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();
      }

      const lOk = lEl.vis >= visThreshold && lWr.vis >= visThreshold && Number.isFinite(pf.elbowDegL);
      const rOk = rEl.vis >= visThreshold && rWr.vis >= visThreshold && Number.isFinite(pf.elbowDegR);

      if (lEl.vis >= 0.3) {
        drawPillTag(
          ctx,
          lEl.x + 26,
          lEl.y - 16,
          lOk ? `L ${pf.elbowDegL.toFixed(0)}°` : `L ${occTxt}`,
          'rgba(9, 16, 31, 0.86)',
          lOk ? '#38bdf8' : '#fbbf24',
          'rgba(56, 189, 248, 0.45)',
          pillBounds
        );
      }
      if (rEl.vis >= 0.3) {
        drawPillTag(
          ctx,
          rEl.x - 26,
          rEl.y - 16,
          rOk ? `R ${pf.elbowDegR.toFixed(0)}°` : `R ${occTxt}`,
          'rgba(9, 16, 31, 0.86)',
          rOk ? '#ff8c42' : '#fbbf24',
          'rgba(255, 106, 26, 0.45)',
          pillBounds
        );
      }
    }
  }

  ctx.restore();
}
