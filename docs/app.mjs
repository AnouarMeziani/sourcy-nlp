import { predict } from "./crf.mjs";
const input = document.querySelector("#request");
const button = document.querySelector("#extract");
const status = document.querySelector("#status");
const result = document.querySelector("#result");
let model;

function extract() {
  const text = input.value.trim();
  if (!text) {
    status.textContent = "Enter a request to extract fields.";
    result.hidden = true;
    return;
  }
  const spans = predict(text, model, true);
  const chars = Array.from(text);
  const evidence = document.querySelector("#evidence");
  const fields = document.querySelector("#fields");
  evidence.replaceChildren();
  fields.replaceChildren();
  let end = 0;
  const grouped = {};
  for (const span of spans) {
    evidence.append(document.createTextNode(chars.slice(end, span.start).join("")));
    const value = chars.slice(span.start, span.end).join("");
    const mark = document.createElement("mark");
    mark.textContent = value;
    mark.title = `${span.label} · model score ${Math.round(span.confidence * 100)}%`;
    evidence.append(mark);
    (grouped[span.label.toLowerCase()] ??= []).push(value);
    end = span.end;
  }
  evidence.append(document.createTextNode(chars.slice(end).join("")));
  for (const label of ["part", "make", "model", "year", "engine", "side", "condition"]) {
    if (!grouped[label]) continue;
    const card = document.createElement("div");
    card.className = "field";
    const name = document.createElement("b");
    name.textContent = label.toUpperCase();
    const value = document.createElement("span");
    value.dir = "auto";
    value.textContent = grouped[label].join(" · ");
    const scores = spans.filter(s => s.label.toLowerCase() === label)
      .map(s => `${Math.round(s.confidence * 100)}%`);
    const score = document.createElement("small");
    score.textContent = "Model score " + scores.join(" · ");
    card.append(name, value, score);
    fields.append(card);
  }
  document.querySelector("#json").textContent = JSON.stringify(grouped, null, 2);
  status.textContent = spans.length ? `${spans.length} text spans extracted. Review the predictions below.` :
    "No fields detected. Try a more explicit request.";
  result.hidden = false;
}

try {
  const response = await fetch("./model.json");
  if (!response.ok) throw new Error("Model unavailable");
  model = await response.json();
  button.disabled = false;
  button.addEventListener("click", extract);
  document.querySelectorAll(".example").forEach(el => el.addEventListener("click", () => {
    input.value = el.dataset.text;
    extract();
  }));
  extract();
} catch {
  status.textContent = "The model could not be loaded. Please reload the page.";
}
