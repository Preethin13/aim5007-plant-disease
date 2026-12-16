function pct(stats) {
  if (!stats || stats.mean === undefined || stats.mean === null) return "—";
  const mean = (100 * stats.mean).toFixed(2);
  if (stats.std === undefined || stats.std === null) return mean + "%";
  return `${mean} ± ${(100 * stats.std).toFixed(2)}%`;
}

function millions(value) {
  if (!value) return "—";
  return (value / 1e6).toFixed(2) + " million";
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[character]));
}

fetch("/api/results")
  .then((response) => response.json())
  .then((data) => {
    const target = data.target_accuracy;
    document.querySelector("#hero").innerHTML = data.models.map((row) => {
      const meets = row.laboratory_accuracy.mean >= target;
      return `
        <div class="tile ${meets ? "" : "short"}">
          <h3>${escapeHtml(row.model)}</h3>
          <p class="acc">${(100 * row.laboratory_accuracy.mean).toFixed(2)}%</p>
          <p class="f1">Macro-F1 ${pct(row.laboratory_f1)}</p>
          <p class="tag">${meets ? "Meets the 98% target" : "Below the 98% target"}</p>
        </div>
      `;
    }).join("");

    document.querySelector("#scores tbody").innerHTML = data.models.map((row) => `
      <tr>
        <td>${escapeHtml(row.model)}</td>
        <td>${millions(row.parameters)}</td>
        <td>${pct(row.laboratory_accuracy)}</td>
        <td>${pct(row.laboratory_f1)}</td>
        <td>${pct(row.field_accuracy)}</td>
        <td>${pct(row.field_f1)}</td>
      </tr>
    `).join("");

    const fieldImages = data.models.find((row) => row.field_images)?.field_images;
    document.querySelector("#note").textContent =
      `Entries are the mean ± standard deviation over seeds ${data.seeds.join(", ")}. ` +
      `Laboratory scores use ${data.laboratory_images.toLocaleString()} test images and ${data.classes} classes. ` +
      `Field scores use ${fieldImages} PlantDoc test images.`;

    document.querySelector("#field").innerHTML = data.models.map((row) => `
      <div class="row">
        <span>${escapeHtml(row.model)}<br><small style="color:#5c6974">Macro-F1 ${pct(row.field_f1)}</small></span>
        <b>${(100 * row.field_accuracy.mean).toFixed(2)}%</b>
      </div>
    `).join("");

    const attention = data.attention;
    const attentionStats = (value) => (value === null || value === undefined ? "—" : (100 * value).toFixed(2) + "%");
    document.querySelector("#attention").innerHTML = `
      <div><strong>${attentionStats(attention.mean)}</strong><span>Mean, all ${attention.images} images</span></div>
      <div><strong>${attentionStats(attention.correct)}</strong><span>Correct predictions</span></div>
      <div><strong>${attentionStats(attention.incorrect)}</strong><span>Incorrect predictions</span></div>
    `;

    document.querySelector("#ablations tbody").innerHTML = data.ablations.map((row) => `
      <tr>
        <td>${escapeHtml(row.label)}</td>
        <td>${pct(row.accuracy)}</td>
        <td>${pct(row.macro_f1)}</td>
      </tr>
    `).join("");
    const strong = data.strong_field;
    document.querySelector("#strong-note").textContent =
      `With stronger augmentation, PlantDoc accuracy is ${pct(strong.accuracy)} and macro-F1 is ${pct(strong.macro_f1)}.`;
  });
