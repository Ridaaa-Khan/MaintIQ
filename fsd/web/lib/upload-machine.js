function fmtShort(iso) {
  if (!iso) return "—";
  return new Date(iso).toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function fmtDay(iso) {
  if (!iso) return "—";
  return new Date(iso).toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

function round(value, digits = 4) {
  if (value == null || Number.isNaN(Number(value))) return null;
  return Number(Number(value).toFixed(digits));
}

function initials(name) {
  return String(name || "M")
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0])
    .join("")
    .toUpperCase();
}

export function deriveHealth(machine, threshold, ifBaseline) {
  const latest = machine.latest || {};
  const early = machine.earlyMean || {};
  const critical =
    latest.anomalyFlag === true ||
    latest.predictedFailure24h === 1 ||
    (latest.failureProbability != null && latest.failureProbability >= threshold);

  if (critical) {
    return { health: "Critical", healthClass: "critical" };
  }

  const elevatedAnomaly =
    latest.anomalyScore != null && ifBaseline != null && latest.anomalyScore > ifBaseline * 1.15;
  const elevatedRms =
    latest.rms != null && early.rms != null && early.rms > 0 && latest.rms > early.rms * 2;

  if (elevatedAnomaly || elevatedRms) {
    return { health: "Warning", healthClass: "warning" };
  }

  return { health: "Healthy", healthClass: "healthy" };
}

export function buildUploadMachine(row, payload) {
  const raw = payload.machine || {};
  const threshold = payload.meta?.classifierThreshold;
  const ifBaseline = payload.meta?.ifBaselineMean;
  const series = raw.series || [];
  const latest = raw.latest || {};
  const { health, healthClass } = deriveHealth(raw, threshold, ifBaseline);
  const failProb = latest.failureProbability == null ? null : round(latest.failureProbability, 4);
  const anomalyScore = latest.anomalyScore == null ? null : round(latest.anomalyScore, 4);
  const lastIso = latest.timestamp || raw.end || "";

  return {
    id: row.public_id,
    dbId: row.id,
    name: row.name,
    assetId: row.asset_id,
    type: row.machine_type,
    location: row.location || "—",
    description: row.description || "",
    health,
    healthClass,
    monitoring: "Active",
    monitoringClass: "active",
    anomalyScore: anomalyScore == null ? "—" : String(anomalyScore),
    anomalyScoreNum: anomalyScore,
    lastData: fmtShort(lastIso),
    lastIso,
    dataSource: "Uploaded file",
    dataset: row.dataset_name || "",
    rms: latest.rms == null ? "—" : `${round(latest.rms, 4)} g`,
    peak: latest.peak == null ? "—" : `${round(latest.peak, 4)} g`,
    failProb: failProb == null ? "Not stored" : String(failProb),
    failProbNum: failProb,
    rulHours: latest.predictedRulHours == null ? null : round(latest.predictedRulHours, 1),
    openAlerts: "0",
    openAlertsNum: 0,
    notes: row.notes || "",
    testId: null,
    bearingId: null,
    documentedDamage: null,
    nWindows: raw.nWindows ?? null,
    nBins: series.length,
    periodLabel: raw.start && raw.end ? `${fmtDay(raw.start)} – ${fmtDay(raw.end)}` : "",
    start: raw.start || null,
    end: raw.end || null,
    earlyMean: raw.earlyMean || null,
    lateMean: raw.lateMean || null,
    latest: raw.latest || null,
    latestBands: Array.isArray(raw.latestBands) ? raw.latestBands : [],
    latestFaultFreq: raw.latestFaultFreq || null,
    series,
    recentWindows: raw.recentWindows || [],
    thumb: initials(row.name),
    scoreSort: health === "Critical" ? 10 : health === "Warning" ? 50 : 90,
    runId: `SCORE-${row.public_id}`,
    source: row.source,
    createdAt: row.created_at || null,
    createdAtLabel: fmtShort(row.created_at),
    scoreKind: payload.kind || null,
    classifierThreshold: threshold ?? null,
    ifBaselineMean: ifBaseline ?? null,
  };
}

export function buildUploadAlerts(machine, threshold, ifBaseline) {
  const alerts = [];
  for (const point of machine.series || []) {
    if (point.flag) {
      const score = point.anomaly;
      alerts.push({
        key: `${machine.id}|if|${point.t}`.slice(0, 120),
        severity: score != null && score >= 0.7 ? "Critical" : "High",
        type: "Anomaly detection",
        title: "Isolation Forest anomaly flag",
        trigger: `Score ${score} · train early-life mean ${ifBaseline} (reference, not a cut)`,
        occurredAt: point.t,
        value: score == null ? "—" : String(score),
        threshold: String(ifBaseline),
        why: [
          `anomaly_flag = true on the 12-hour bin at ${fmtShort(point.t)}.`,
          `Isolation Forest score ${score}; dashed reference on charts is the train early-life mean (${ifBaseline}), not an investigation cut.`,
          "Flags mean the window looks unlike the early-life baseline — not a confirmed mechanical failure.",
        ].join(" "),
      });
    }
    if (point.failProb != null && point.failProb >= threshold) {
      alerts.push({
        key: `${machine.id}|clf|${point.t}`.slice(0, 120),
        severity: "Critical",
        type: "Failure prediction",
        title: "Failure-within-24h probability at or above threshold",
        trigger: `Probability ${point.failProb} · threshold ${threshold}`,
        occurredAt: point.t,
        value: String(point.failProb),
        threshold: String(threshold),
        why: [
          `Calibrated probability ${point.failProb} met or exceeded threshold ${threshold} at ${fmtShort(point.t)}.`,
          point.failPred === 1
            ? "Predicted class for this bin is risk (predicted_failure_within_24h = 1)."
            : "Probability crossed the configured operating point.",
          "This is a horizon flag from the stored classifier scores, not a confirmed failure.",
        ].join(" "),
      });
    }
  }
  return alerts;
}

export function analyticsMachine(machine) {
  return {
    name: machine.name,
    assetId: machine.assetId,
    testId: machine.testId,
    bearingId: machine.bearingId,
    documentedDamage: machine.documentedDamage,
    start: machine.start,
    end: machine.end,
    nWindows: machine.nWindows,
    earlyMean: machine.earlyMean,
    lateMean: machine.lateMean,
    latest: machine.latest,
    latestBands: machine.latestBands,
    latestFaultFreq: machine.latestFaultFreq,
    recentWindows: machine.recentWindows,
    series: machine.series,
  };
}
