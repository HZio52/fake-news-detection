/**
 * Minimal client for Fake News Guard API — no build step, native fetch + FormData.
 */

const $ = (id) => document.getElementById(id);

const state = {
  imageFile: null,
  docFile: null,
};

function showTab(name) {
  document.querySelectorAll(".tab").forEach((t) => {
    const on = t.dataset.tab === name;
    t.classList.toggle("active", on);
    t.setAttribute("aria-selected", on ? "true" : "false");
  });
  ["text", "image", "file"].forEach((n) => {
    const panel = $(`panel-${n}`);
    const isActive = n === name;
    panel.hidden = !isActive;
    panel.classList.toggle("active", isActive);
  });
}

function setLoading(btn, loading) {
  btn.disabled = loading;
  btn.dataset.label ??= btn.textContent;
  btn.textContent = loading ? "Working…" : btn.dataset.label;
}

function showResult(data) {
  $("result-empty").classList.add("hidden");
  $("result-body").classList.remove("hidden");
  $("result-error").classList.add("hidden");

  const labelEl = $("verdict-label");
  labelEl.textContent = data.label;
  labelEl.className = `verdict ${data.label === "REAL" ? "real" : "fake"}`;
  $("verdict-confidence").textContent = `${data.confidence}%`;
  $("prob-fake").textContent = data.prob_fake;
  $("result-source").textContent = data.source;
  $("result-detail").textContent = JSON.stringify(data.detail ?? {}, null, 2);
}

function showError(msg) {
  $("result-error").textContent = msg;
  $("result-error").classList.remove("hidden");
  $("result-body").classList.add("hidden");
  $("result-empty").classList.remove("hidden");
}

async function postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = data.detail ?? res.statusText;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

async function postFile(url, file) {
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch(url, { method: "POST", body: fd });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = data.detail ?? res.statusText;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

document.querySelectorAll(".tab").forEach((t) => {
  t.addEventListener("click", () => showTab(t.dataset.tab));
});

$("drop-image").addEventListener("click", () => $("file-image").click());
$("file-image").addEventListener("change", (e) => {
  state.imageFile = e.target.files?.[0] ?? null;
});

$("drop-file").addEventListener("click", () => $("file-doc").click());
$("file-doc").addEventListener("change", (e) => {
  state.docFile = e.target.files?.[0] ?? null;
});

function wireDropzone(zoneId, inputId, key) {
  const z = $(zoneId);
  z.addEventListener("dragover", (e) => {
    e.preventDefault();
    z.classList.add("dragover");
  });
  z.addEventListener("dragleave", () => z.classList.remove("dragover"));
  z.addEventListener("drop", (e) => {
    e.preventDefault();
    z.classList.remove("dragover");
    const f = e.dataTransfer.files?.[0];
    if (f) state[key] = f;
  });
}

wireDropzone("drop-image", "file-image", "imageFile");
wireDropzone("drop-file", "file-doc", "docFile");

$("btn-text").addEventListener("click", async () => {
  const btn = $("btn-text");
  const text = $("news-text").value.trim();
  const title = $("news-title").value.trim() || null;
  if (!text) {
    showError("Please paste some text to analyze.");
    return;
  }
  setLoading(btn, true);
  try {
    const data = await postJson("/api/v1/predict/text", { text, title });
    showResult(data);
  } catch (e) {
    showError(e.message);
  } finally {
    setLoading(btn, false);
  }
});

$("btn-image").addEventListener("click", async () => {
  const btn = $("btn-image");
  if (!state.imageFile) {
    showError("Choose an image first.");
    return;
  }
  setLoading(btn, true);
  try {
    const data = await postFile("/api/v1/predict/image", state.imageFile);
    showResult(data);
  } catch (e) {
    showError(e.message);
  } finally {
    setLoading(btn, false);
  }
});

$("btn-file").addEventListener("click", async () => {
  const btn = $("btn-file");
  if (!state.docFile) {
    showError("Choose a file first.");
    return;
  }
  setLoading(btn, true);
  try {
    const data = await postFile("/api/v1/predict/file", state.docFile);
    showResult(data);
  } catch (e) {
    showError(e.message);
  } finally {
    setLoading(btn, false);
  }
});
