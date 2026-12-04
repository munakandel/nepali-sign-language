// Checks that the browser's feature + network code (web/app.js) gives the same
// answers as the Python model, on frames saved by check_web_model.py.
// Run: node scripts/check_web_model.mjs
import fs from "node:fs";

const model = JSON.parse(fs.readFileSync("web/model.json", "utf8"));
const src = fs.readFileSync("web/app.js", "utf8");
// pull featurize() and classify() out of app.js so the test runs the real code
const grab = (name) => src.slice(src.indexOf(`function ${name}`), src.indexOf("\n}\n", src.indexOf(`function ${name}`)) + 2);
const featurize = new Function("model", `${grab("featurize")}; return featurize;`)(model);
const classify = new Function("model", `${grab("classify")}; return classify;`)(model);

const cases = JSON.parse(fs.readFileSync("results/web_check_cases.json", "utf8"));
let same = 0, maxDiff = 0;
for (const c of cases) {
  const lm = c.points.map(([x, y, z]) => ({ x, y, z }));
  const p = classify(featurize(lm, c.left, c.aspect));
  const top = p.indexOf(Math.max(...p));
  same += model.classes[top].letter === c.python_letter;
  maxDiff = Math.max(maxDiff, Math.abs(p[top] - c.python_prob));
}
console.log(`${same}/${cases.length} predictions match Python; max probability difference ${maxDiff.toExponential(2)}`);
process.exit(same === cases.length ? 0 : 1);
