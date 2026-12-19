(() => {
  const ready = async () => {
    try {
      if (document.fonts?.ready) await document.fonts.ready;
    } catch (_err) {
      /* continue without webfonts */
    }
    window.REPORT_CHARTS_READY = true;
  };

  const data = window.REPORT_CHARTS;
  if (!data || typeof Chart === "undefined" || !Array.isArray(data.labels) || !data.labels.length) {
    ready();
    return;
  }

  Chart.defaults.color = "#6b7285";
  Chart.defaults.borderColor = "#e4e8ee";
  Chart.defaults.font.family = "Manrope, Segoe UI, system-ui, sans-serif";
  Chart.defaults.font.size = 11;
  Chart.defaults.animation = false;
  Chart.defaults.devicePixelRatio = 2;

  const grid = { color: "rgba(26, 35, 50, 0.08)" };
  const ticks = {
    color: "#6b7285",
    maxRotation: 0,
    minRotation: 0,
    autoSkip: true,
    maxTicksLimit: 6,
    padding: 4,
  };
  const layout = { padding: { top: 6, right: 10, bottom: 2, left: 4 } };
  const baseOptions = {
    responsive: true,
    maintainAspectRatio: false,
    layout,
    plugins: {
      legend: {
        position: "top",
        align: "end",
        labels: { boxWidth: 10, boxHeight: 10, padding: 10 },
      },
    },
  };

  const rms = document.getElementById("reportRmsChart");
  if (rms) {
    new Chart(rms, {
      type: "line",
      data: {
        labels: data.labels,
        datasets: [
          {
            label: "RMS (g)",
            data: data.rms,
            borderColor: "#0dbaa8",
            backgroundColor: "#0dbaa8",
            tension: 0.25,
            borderWidth: 2,
            pointRadius: 0,
          },
          {
            label: "Peak (g)",
            data: data.peak,
            borderColor: "#3b82f6",
            backgroundColor: "#3b82f6",
            tension: 0.25,
            borderWidth: 2,
            pointRadius: 0,
          },
        ],
      },
      options: {
        ...baseOptions,
        scales: {
          x: { grid: { display: false }, ticks },
          y: { beginAtZero: true, title: { display: true, text: "Acceleration (g)" }, grid, ticks },
        },
      },
    });
  }

  const anomaly = document.getElementById("reportAnomalyChart");
  if (anomaly) {
    new Chart(anomaly, {
      type: "line",
      data: {
        labels: data.labels,
        datasets: [
          {
            label: "Isolation Forest score",
            data: data.anomaly,
            borderColor: "#0dbaa8",
            backgroundColor: "rgba(13, 186, 168, 0.18)",
            fill: true,
            tension: 0.25,
            borderWidth: 2,
            pointRadius: 0,
          },
          {
            label: "Train early-life mean",
            data: data.ifBaseline == null ? [] : data.labels.map(() => data.ifBaseline),
            borderColor: "#3b82f6",
            borderDash: [6, 4],
            pointRadius: 0,
            borderWidth: 1.5,
          },
        ],
      },
      options: {
        ...baseOptions,
        scales: {
          x: { grid: { display: false }, ticks },
          y: {
            beginAtZero: true,
            title: { display: true, text: "Anomaly score (−score_samples)" },
            grid,
            ticks,
          },
        },
      },
    });
  }

  const fail = document.getElementById("reportFailChart");
  if (fail) {
    new Chart(fail, {
      type: "line",
      data: {
        labels: data.labels,
        datasets: [
          {
            label: "Failure probability",
            data: data.failProb,
            borderColor: "#0dbaa8",
            spanGaps: true,
            tension: 0.25,
            borderWidth: 2,
            pointRadius: 0,
          },
          {
            label: `Threshold ${data.classifierThreshold}`,
            data: data.classifierThreshold == null ? [] : data.labels.map(() => data.classifierThreshold),
            borderColor: "#ef6b63",
            borderDash: [6, 4],
            pointRadius: 0,
            borderWidth: 1.5,
          },
        ],
      },
      options: {
        ...baseOptions,
        scales: {
          x: { grid: { display: false }, ticks },
          y: {
            min: 0,
            max: 1,
            title: { display: true, text: "Calibrated probability" },
            grid,
            ticks,
          },
        },
      },
    });
  }

  const shap = document.getElementById("reportShapChart");
  if (shap && data.shapLabels?.length) {
    new Chart(shap, {
      type: "bar",
      data: {
        labels: data.shapLabels,
        datasets: [
          {
            label: "Mean |SHAP|",
            data: data.shapValues,
            backgroundColor: "#0dbaa8",
            barThickness: 14,
          },
        ],
      },
      options: {
        ...baseOptions,
        indexAxis: "y",
        plugins: { legend: { display: false } },
        scales: {
          x: { beginAtZero: true, title: { display: true, text: "Mean |SHAP| (raw margin)" }, grid, ticks },
          y: { grid: { display: false }, ticks: { color: "#6b7285", font: { size: 10 } } },
        },
      },
    });
  }

  window.requestAnimationFrame(() => {
    window.setTimeout(ready, 250);
  });
})();
