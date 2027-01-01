import { readFileSync } from "node:fs";
import { predict } from "../docs/crf.mjs";
const {model, texts} = JSON.parse(readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(texts.map(t => predict(t, model))));
