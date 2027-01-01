// Browser implementation of the synthetic-data CRF. Offsets use Unicode code points.
const TOKEN = /\p{L}[\p{L}\p{M}]*|\p{N}+|[^\s]/gu;
const YEAR = /^(?:19[5-9]\d|20[0-3]\d)$/u;
const norm = s => s.normalize("NFKC").toLowerCase();
const digit = s => /^\p{N}+$/u.test(s);
function shape(s) {
  return Array.from(s, c => /\p{N}/u.test(c) ? "d" : /\p{Lu}/u.test(c) ? "X" :
    /\p{L}/u.test(c) ? "x" : c).join("");
}
function title(s) {
  const cased = Array.from(s).filter(c => /[\p{Lu}\p{Ll}]/u.test(c));
  return cased.length > 0 && /\p{Lu}/u.test(cased[0]) &&
    cased.slice(1).every(c => /\p{Ll}/u.test(c));
}
function tokenize(text) {
  return Array.from(text.matchAll(TOKEN), m => ({
    word: m[0], start: Array.from(text.slice(0, m.index)).length,
    end: Array.from(text.slice(0, m.index + m[0].length)).length
  }));
}
function attributes(tokens, i) {
  const raw = tokens[i].word, w = norm(raw), a = {};
  const add = (k,v) => { a[typeof v === "string" ? k + ":" + v : k] = typeof v === "string" ? 1 : Number(v); };
  add("bias", 1); add("word", w); add("prefix2", w.slice(0,2)); add("prefix3", w.slice(0,3));
  add("suffix2", w.slice(-2)); add("suffix3", w.slice(-3)); add("shape", shape(raw));
  add("upper", /\p{Lu}/u.test(raw) && !/\p{Ll}/u.test(raw));
  add("title", title(raw)); add("year", YEAR.test(raw)); add("digit", digit(raw));
  add("script", /\p{Script=Arabic}/u.test(raw) ? "arabic" : /\p{Script=Latin}/u.test(raw) ? "latin" : "other");
  for (const offset of [-2,-1,1,2]) {
    const j = i + offset, p = offset + ":";
    if (j < 0 || j >= tokens.length) { add(p+"boundary", true); continue; }
    const r = tokens[j].word, low = norm(r);
    add(p+"word", low); add(p+"prefix2", low.slice(0,2)); add(p+"suffix2", low.slice(-2)); add(p+"digit", digit(r));
  }
  return a;
}
export function predict(text, model) {
  const tokens = tokenize(text);
  if (!tokens.length) return [];
  const labels = model.labels, back = [];
  let previous = null;
  for (let i=0; i<tokens.length; i++) {
    const attrs = attributes(tokens, i), scores = [], links = [];
    for (let j=0; j<labels.length; j++) {
      const label = labels[j];
      let emission = 0;
      for (const [k,v] of Object.entries(attrs)) emission += (model.state[k]?.[label] || 0) * v;
      let best = -Infinity, bestIndex = 0;
      if (previous === null) best = 0;
      else for (let k=0; k<labels.length; k++) {
        const val = previous[k] + (model.transitions[labels[k]+"|"+label] || 0);
        if (val > best) { best = val; bestIndex = k; }
      }
      scores.push(best + emission); links.push(bestIndex);
    }
    previous = scores; back.push(links);
  }
  let j = previous.indexOf(Math.max(...previous)), tags = [];
  for (let i=tokens.length-1; i>=0; i--) { tags.unshift(labels[j]); j = back[i][j]; }
  const spans = []; let active = null;
  tags.forEach((tag,i) => {
    if (tag === "O" || !tag.includes("-")) { active = null; return; }
    const [prefix,label] = tag.split("-");
    if (prefix === "I" && active && active.label === label) active.end = tokens[i].end;
    else { active = {start:tokens[i].start, end:tokens[i].end, label}; spans.push(active); }
  });
  return spans;
}
