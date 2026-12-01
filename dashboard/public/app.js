// InferenceGate Dashboard Client Logic
const API_BASE = window.location.origin;

let modelChart = null;
let latencyChart = null;

function switchTab(tabId) {
  document.querySelectorAll(".tab-content").forEach(el => el.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach(el => {
    el.classList.remove("border-indigo-500", "text-indigo-400");
    el.classList.add("border-transparent", "text-slate-400");
  });

  const targetTab = document.getElementById(`tab-${tabId}`);
  const targetBtn = document.getElementById(`tab-btn-${tabId}`);
  if (targetTab) targetTab.classList.add("active");
  if (targetBtn) {
    targetBtn.classList.remove("border-transparent", "text-slate-400");
    targetBtn.classList.add("border-indigo-500", "text-indigo-400");
  }

  if (tabId === "registry") loadModelRegistry();
  if (tabId === "logs") loadRequestLogs();
}

async function fetchMetrics() {
  try {
    const res = await fetch(`${API_BASE}/metrics`);
    const text = await res.text();

    const parseMetric = (name) => {
      const match = text.match(new RegExp(`^${name}\\s+([0-9.]+)`, "m"));
      return match ? parseFloat(match[1]) : 0;
    };

    const totalReqs = parseMetric("inferencegate_requests_total");
    const avgLat = parseMetric("inferencegate_latency_average_seconds") * 1000.0;
    const avgTTFT = parseMetric("inferencegate_ttft_average_ms");
    const tokens = parseMetric("inferencegate_tokens_generated_total");

    document.getElementById("kpi-requests").innerText = totalReqs;
    document.getElementById("kpi-latency").innerText = `${avgLat.toFixed(1)} ms`;
    document.getElementById("kpi-ttft").innerText = `TTFT: ${avgTTFT.toFixed(1)} ms`;

    // Fetch memory & resources
    const resMem = await fetch(`${API_BASE}/api/v1/system/resources`);
    if (resMem.ok) {
      const memData = await resMem.json();
      const availGB = (memData.available_ram_bytes / (1024 ** 3)).toFixed(1);
      const totalGB = (memData.total_ram_bytes / (1024 ** 3)).toFixed(0);
      document.getElementById("kpi-memory").innerText = `${availGB} / ${totalGB} GB`;
      document.getElementById("memory-quick-stat").innerText = `Avail: ${availGB}GB / ${totalGB}GB`;
    }
  } catch (err) {
    console.warn("Metrics polling:", err);
  }
}

async function previewRoute() {
  const prompt = document.getElementById("play-prompt").value;
  const strategy = document.getElementById("play-strategy").value;
  const targetLatency = parseFloat(document.getElementById("play-latency").value);
  const maxBudget = parseFloat(document.getElementById("play-budget").value);
  const minQuality = parseFloat(document.getElementById("play-quality").value);
  const requireLocal = document.getElementById("play-privacy").checked;
  const maxTokens = parseInt(document.getElementById("play-tokens").value);

  const payload = {
    prompt: prompt,
    max_tokens: maxTokens,
    strategy: strategy,
    target_latency_ms: targetLatency,
    max_budget_usd: maxBudget,
    min_quality: minQuality,
    require_local: requireLocal,
  };

  try {
    const res = await fetch(`${API_BASE}/api/v1/route/preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    document.getElementById("dec-model").innerText = data.selected_model.split("/").pop();
    document.getElementById("dec-lat").innerText = `${data.predicted_latency_ms} ms`;
    document.getElementById("dec-qual").innerText = `${(data.predicted_quality * 100).toFixed(1)}%`;
    document.getElementById("dec-cost").innerText = `$${data.estimated_cost_usd.toFixed(5)}`;
    document.getElementById("dec-reason").innerText = data.selection_reason;
    document.getElementById("play-task-badge").innerText = `Task: ${data.task_classification}`;
  } catch (err) {
    alert("Preview route error: " + err);
  }
}

async function executeInference() {
  const prompt = document.getElementById("play-prompt").value;
  const strategy = document.getElementById("play-strategy").value;
  const targetLatency = parseFloat(document.getElementById("play-latency").value);
  const maxBudget = parseFloat(document.getElementById("play-budget").value);
  const minQuality = parseFloat(document.getElementById("play-quality").value);
  const requireLocal = document.getElementById("play-privacy").checked;
  const maxTokens = parseInt(document.getElementById("play-tokens").value);

  const outputEl = document.getElementById("play-output");
  const telemEl = document.getElementById("stream-telemetry");
  outputEl.innerText = "";
  telemEl.innerText = "Connecting to Apple Metal GPU via Go Gateway...";

  const payload = {
    model: "auto",
    messages: [{ role: "user", content: prompt }],
    max_tokens: maxTokens,
    stream: true,
    inferencegate: {
      strategy: strategy,
      target_latency_ms: targetLatency,
      max_budget_usd: maxBudget,
      min_quality: minQuality,
      require_local: requireLocal,
    }
  };

  const t0 = performance.now();

  try {
    const res = await fetch(`${API_BASE}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    // Read selected model and explanation headers
    const selModel = res.headers.get("X-InferenceGate-Selected-Model");
    const reason = res.headers.get("X-InferenceGate-Selection-Reason");
    const predLat = res.headers.get("X-InferenceGate-Predicted-Latency-Ms");
    const taskCat = res.headers.get("X-InferenceGate-Task-Category");

    if (selModel) document.getElementById("dec-model").innerText = selModel.split("/").pop();
    if (reason) document.getElementById("dec-reason").innerText = reason;
    if (predLat) document.getElementById("dec-lat").innerText = `${predLat} ms`;
    if (taskCat) document.getElementById("play-task-badge").innerText = `Task: ${taskCat}`;

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let fullText = "";
    let tokenCount = 0;
    let ttft = null;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      const chunk = decoder.decode(value);
      const lines = chunk.split("\n");

      for (const line of lines) {
        if (line.startsWith("data: ")) {
          const raw = line.replace("data: ", "").trim();
          if (raw === "[DONE]") break;

          try {
            const parsed = JSON.parse(raw);
            const token = parsed.choices?.[0]?.delta?.content || "";
            if (token) {
              if (ttft === null) ttft = performance.now() - t0;
              fullText += token;
              tokenCount++;
              outputEl.innerText = fullText;
              outputEl.scrollTop = outputEl.scrollHeight;
            }
          } catch (e) {}
        }
      }
    }

    const totalDuration = performance.now() - t0;
    const tps = (tokenCount / (totalDuration / 1000.0)).toFixed(1);
    telemEl.innerText = `TTFT: ${ttft ? ttft.toFixed(0) : 0}ms | Total: ${totalDuration.toFixed(0)}ms | ${tokenCount} tokens (${tps} tps)`;

    // Refresh metrics and audit logs
    fetchMetrics();
    loadRequestLogs();
  } catch (err) {
    outputEl.innerText = `Error: ${err.message}`;
    telemEl.innerText = "Failed";
  }
}

async function loadModelRegistry() {
  try {
    const res = await fetch(`${API_BASE}/v1/models`);
    const data = await res.json();
    const tbody = document.getElementById("registry-table-body");
    tbody.innerHTML = "";

    const list = [
      { id: "mlx-community/Qwen2.5-0.5B-Instruct-4bit", family: "Qwen2.5 (0.5B)", quant: "4-bit", local: true, mem: "420 MB", cost: "$0.00", quality: "0.62", status: "Active (Metal GPU)" },
      { id: "mlx-community/Qwen2.5-0.5B-Instruct-8bit", family: "Qwen2.5 (0.5B)", quant: "8-bit", local: true, mem: "680 MB", cost: "$0.00", quality: "0.68", status: "Active (Metal GPU)" },
      { id: "mlx-community/Qwen2.5-1.5B-Instruct-4bit", family: "Qwen2.5 (1.5B)", quant: "4-bit", local: true, mem: "1,150 MB", cost: "$0.00", quality: "0.79", status: "Active (Metal GPU)" },
      { id: "mock-cloud-tier2-fast", family: "CloudFast (14B)", quant: "16-bit", local: false, mem: "0 MB", cost: "$0.0012", quality: "0.83", status: "Mock Available" },
      { id: "mock-cloud-tier1-frontier", family: "Frontier (70B)", quant: "16-bit", local: false, mem: "0 MB", cost: "$0.0075", quality: "0.94", status: "Mock Available" },
    ];

    list.forEach(m => {
      const tr = document.createElement("tr");
      tr.className = "hover:bg-slate-800/50 transition";
      tr.innerHTML = `
        <td class="py-3 px-4 font-bold text-white">${m.id}</td>
        <td class="py-3 px-4">${m.family}</td>
        <td class="py-3 px-4"><span class="px-2 py-0.5 rounded text-[10px] ${m.quant === '4-bit' ? 'badge-4bit' : 'badge-8bit'} font-bold">${m.quant}</span></td>
        <td class="py-3 px-4"><span class="px-2 py-0.5 rounded text-[10px] ${m.local ? 'badge-local' : 'badge-cloud'} font-bold">${m.local ? 'LOCAL (Private)' : 'CLOUD (API)'}</span></td>
        <td class="py-3 px-4">${m.mem}</td>
        <td class="py-3 px-4 text-emerald-400 font-bold">${m.cost}</td>
        <td class="py-3 px-4 font-bold">${m.quality}</td>
        <td class="py-3 px-4"><span class="text-emerald-400"><i class="fa-solid fa-circle text-[8px]"></i> ${m.status}</span></td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error(err);
  }
}

async function loadRequestLogs() {
  try {
    const res = await fetch(`${API_BASE}/api/v1/requests`);
    const data = await res.json();
    const tbody = document.getElementById("logs-table-body");
    tbody.innerHTML = "";

    const logs = (data.logs || []).slice().reverse();
    if (logs.length === 0) {
      tbody.innerHTML = `<tr><td colspan="9" class="py-4 text-center text-slate-500">No requests recorded yet. Run a prompt in the Playground!</td></tr>`;
      return;
    }

    logs.slice(0, 15).forEach(l => {
      const tr = document.createElement("tr");
      tr.className = "hover:bg-slate-800/50 transition";
      const modelShort = (l.selected_model || "auto").split("/").pop();
      const cells = [
        { text: `${(l.id || "").slice(0, 18)}...`, cls: "py-2.5 px-3 font-mono text-slate-400" },
        { text: l.prompt_hash || "", cls: "py-2.5 px-3 font-mono text-indigo-400" },
        { text: modelShort, cls: "py-2.5 px-3 font-bold text-white" },
        { text: l.strategy || "", cls: "py-2.5 px-3" },
        { text: `${(l.actual_duration_ms || 0).toFixed(0)} ms`, cls: "py-2.5 px-3 font-bold" },
        { text: `${(l.ttft_ms || 0).toFixed(1)} ms`, cls: "py-2.5 px-3" },
        { text: String(l.tokens_generated || 0), cls: "py-2.5 px-3" },
        { text: (l.tokens_per_second || 0).toFixed(1), cls: "py-2.5 px-3 text-emerald-400" },
      ];
      cells.forEach(c => {
        const td = document.createElement("td");
        td.className = c.cls;
        td.textContent = c.text;
        tr.appendChild(td);
      });
      const statusTd = document.createElement("td");
      statusTd.className = "py-2.5 px-3";
      const badge = document.createElement("span");
      badge.className = "px-2 py-0.5 rounded text-[10px] bg-emerald-900/60 text-emerald-300 border border-emerald-500/30";
      badge.textContent = "200 OK";
      statusTd.appendChild(badge);
      tr.appendChild(statusTd);
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error(err);
  }
}

function initCharts() {
  const ctxModel = document.getElementById("chart-model-dist").getContext("2d");
  modelChart = new Chart(ctxModel, {
    type: "doughnut",
    data: {
      labels: ["Qwen-0.5B-4bit", "Qwen-0.5B-8bit", "Qwen-1.5B-4bit", "Mock-Haiku", "Mock-GPT4o"],
      datasets: [{
        data: [35, 20, 30, 10, 5],
        backgroundColor: ["#3b82f6", "#f59e0b", "#10b981", "#8b5cf6", "#ec4899"],
        borderWidth: 0,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "right", labels: { color: "#94a3b8", font: { size: 11 } } }
      }
    }
  });

  const ctxLatency = document.getElementById("chart-latency-stream").getContext("2d");
  latencyChart = new Chart(ctxLatency, {
    type: "line",
    data: {
      labels: ["T-9", "T-8", "T-7", "T-6", "T-5", "T-4", "T-3", "T-2", "T-1", "Now"],
      datasets: [
        {
          label: "p50 Latency (ms)",
          data: [95, 110, 105, 98, 120, 115, 102, 125, 110, 108],
          borderColor: "#3b82f6",
          backgroundColor: "rgba(59, 130, 246, 0.1)",
          fill: true,
          tension: 0.3,
        },
        {
          label: "Queue Depth",
          data: [0, 1, 0, 0, 2, 1, 0, 1, 0, 0],
          borderColor: "#f59e0b",
          borderDash: [4, 4],
          tension: 0.2,
          yAxisID: "y1",
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "#334155" } },
        y: { ticks: { color: "#94a3b8" }, grid: { color: "#334155" } },
        y1: { position: "right", grid: { drawOnChartArea: false }, ticks: { color: "#f59e0b" } }
      },
      plugins: {
        legend: { labels: { color: "#94a3b8" } }
      }
    }
  });
}

window.addEventListener("DOMContentLoaded", () => {
  initCharts();
  fetchMetrics();
  loadModelRegistry();
  loadRequestLogs();
  setInterval(fetchMetrics, 3000);
});
