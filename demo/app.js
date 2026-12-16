const result = document.querySelector("#result");
const statusLine = document.querySelector("#status");
const drop = document.querySelector("#drop");
const fileInput = document.querySelector("#file");
const preview = document.querySelector("#preview");
const dropCopy = document.querySelector("#drop-copy");
const searchInput = document.querySelector("#search");
const cropHost = document.querySelector("#crops");
const listHost = document.querySelector("#list");
const detailHost = document.querySelector("#detail");
const guideCount = document.querySelector("#guide-count");

let busy = false;
let diseases = {};
let cropFilter = "All";
let query = "";
let selectedName = null;

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[character]));
}

function setStatus(text) {
  statusLine.textContent = text;
}

function cropOf(name) {
  if (name.endsWith("(healthy)")) return name.replace(" (healthy)", "");
  return name.split(" — ")[0];
}

function shortName(name) {
  if (name.endsWith("(healthy)")) return "Healthy leaf";
  return name.split(" — ").slice(1).join(" — ");
}

function kindLabel(kind) {
  if (kind === "healthy") return "Healthy";
  if (kind === "pest") return "Pest";
  return "Disease";
}

function entries() {
  return Object.keys(diseases).sort((left, right) => left.localeCompare(right));
}

function crops() {
  return ["All", ...new Set(entries().map(cropOf))].sort((left, right) => {
    if (left === "All") return -1;
    if (right === "All") return 1;
    return left.localeCompare(right);
  });
}

function filtered() {
  const text = query.trim().toLowerCase();
  return entries().filter((name) => {
    if (cropFilter !== "All" && cropOf(name) !== cropFilter) return false;
    if (!text) return true;
    const info = diseases[name];
    return [name, info.cause, info.summary, ...info.signs].join(" ").toLowerCase().includes(text);
  });
}

function renderCrops() {
  cropHost.innerHTML = crops().map((crop) => `
    <button type="button" role="tab" aria-selected="${crop === cropFilter}" class="${crop === cropFilter ? "on" : ""}" data-crop="${escapeHtml(crop)}">${escapeHtml(crop)}</button>
  `).join("");
  cropHost.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => {
      cropFilter = button.dataset.crop;
      renderCrops();
      renderList();
    });
  });
}

function renderList() {
  const rows = filtered();
  if (!rows.length) {
    listHost.innerHTML = `<p class="empty">No condition matches that search.</p>`;
    return;
  }
  listHost.innerHTML = rows.map((name) => {
    const info = diseases[name];
    const classes = ["disease-row"];
    if (name === selectedName) classes.push("on");
    return `
      <button type="button" class="${classes.join(" ")}" data-name="${escapeHtml(name)}">
        <span class="kind ${escapeHtml(info.kind)}">${kindLabel(info.kind)}</span>
        <strong>${escapeHtml(shortName(name))}</strong>
        <em>${escapeHtml(cropOf(name))}</em>
      </button>
    `;
  }).join("");
  listHost.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => openDisease(button.dataset.name, false));
  });
}

function renderDetail() {
  if (!selectedName || !diseases[selectedName]) {
    const cropCount = crops().length - 1;
    detailHost.innerHTML = `
      <h3>Read a condition</h3>
      <p>This guide covers ${entries().length} classes across ${cropCount} crops. Choose one to see the cause, the usual signs, and what to know next.</p>
      <ol class="steps">
        <li>Upload one leaf on the left.</li>
        <li>The condition opens in this panel.</li>
        <li>Read the cause, the usual signs, and what to know next.</li>
      </ol>
    `;
    return;
  }
  const info = diseases[selectedName];
  const signs = info.signs.map((sign) => `<li>${escapeHtml(sign)}</li>`).join("");
  detailHost.innerHTML = `
    <span class="kind ${escapeHtml(info.kind)}">${kindLabel(info.kind)}</span>
    <h2 class="diagnosis">${escapeHtml(selectedName)}</h2>
    <p>${escapeHtml(info.summary)}</p>
    <p class="cause">${escapeHtml(info.cause)}</p>
    <h3>What it usually looks like</h3>
    <ul>${signs}</ul>
    <h3>What to know next</h3>
    <p>${escapeHtml(info.next)}</p>
  `;
}

function openDisease(name, fromUpload) {
  selectedName = name;
  if (fromUpload) {
    cropFilter = cropOf(name);
    query = "";
    searchInput.value = "";
    renderCrops();
  }
  renderList();
  renderDetail();
  const row = listHost.querySelector(".disease-row.on");
  if (row) row.scrollIntoView({ block: "nearest" });
}

function showLoading() {
  result.hidden = true;
  result.replaceChildren();
}

function showResult(data) {
  const predicted = data.ranking[0];
  result.hidden = true;
  result.replaceChildren();
  openDisease(predicted.class, true);
  detailHost.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function classify(body) {
  if (busy) return;
  busy = true;
  drop.disabled = true;
  showLoading();
  setStatus("Reading the leaf.");
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The photograph could not be classified.");
    showResult(data);
    setStatus("The note for this leaf is open.");
  } catch (error) {
    result.hidden = true;
    result.replaceChildren();
    setStatus(error.message);
  } finally {
    busy = false;
    drop.disabled = false;
  }
}

function useFile(file) {
  if (!file || busy) return;
  const reader = new FileReader();
  reader.onload = () => {
    preview.src = reader.result;
    preview.alt = file.name;
    preview.hidden = false;
    dropCopy.hidden = true;
    drop.classList.add("has-file");
    setStatus(file.name);
    classify({ image: reader.result, model: "efficientnet_b0" });
  };
  reader.readAsDataURL(file);
}

function renderGuide() {
  const cropCount = new Set(entries().map(cropOf)).size;
  guideCount.textContent = `${cropCount} crops · ${entries().length} conditions`;
  renderCrops();
  renderList();
  renderDetail();
}

drop.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => useFile(fileInput.files[0]));
drop.addEventListener("dragover", (event) => {
  event.preventDefault();
  drop.classList.add("over");
});
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("over");
  useFile(event.dataTransfer.files[0]);
});

searchInput.addEventListener("input", () => {
  query = searchInput.value;
  renderList();
});

fetch("diseases.json").then((response) => response.json()).then((data) => {
  diseases = data;
  renderGuide();
});
