import assert from "node:assert/strict";
import katex from "katex";
import { labs, softmax } from "../src/labs/curriculum.ts";

assert.equal(new Set(labs.map(lab => lab.id)).size, 15);
for (const lab of labs) {
  const defaults = lab.controls.map(control => control.initial);
  const initial = lab.run(...defaults);
  assert.ok(lab.theory && lab.formula.length && lab.algorithm && lab.manual && lab.code && lab.exercise && lab.answer && lab.sources.length);
  for (const tex of [...lab.formula, ...(lab.manualFormula ?? [])]) {
    const html = katex.renderToString(tex, { displayMode: true, output: "htmlAndMathml", throwOnError: true, strict: "error", trust: false });
    assert.match(html, /<math\b/, `${lab.id}: MathML ausente`);
    assert.doesNotMatch(html, /class="katex-error"/, lab.id);
  }
  for (const [i, control] of lab.controls.entries()) {
    for (const value of [control.min, control.max]) {
      const inputs = defaults.map((old, j) => i === j ? value : old);
      const observation = lab.run(...inputs);
      assert.ok(observation.rows.length, lab.id);
      for (const row of observation.rows) {
        assert.equal(row.length, observation.columns.length, lab.id);
        assert.ok(row.every(cell => typeof cell !== "number" || Number.isFinite(cell)), lab.id);
      }
      assert.doesNotMatch(observation.summary, /NaN|Infinity|undefined/);
    }
  }
  assert.deepEqual(lab.run(...defaults), initial, lab.id);
}
const run = (id: string, ...values: number[]) => labs.find(lab => lab.id === id)!.run(...values);
assert.deepEqual(softmax([1, 1, 0]), softmax([1001, 1001, 1000]));
assert.equal(run("attention", 0, 0).summary, "Q = (1, 0) · Y = (1, 0)");
assert.deepEqual(run("heads", 1, 8, 4).rows.map(row => row[2]), [2048, 512, 256, 320]);
assert.equal(run("rope", 0, 1).summary, run("rope", 3, 4).summary);
assert.equal(run("transformer", 2, 0).rows[0][4], 2);
assert.match(run("moe", -2, 1).summary, /Salida = -6 /);
assert.equal(run("tokens", 1, 2).rows[2][1], "ab · a · b · ab");
assert.deepEqual(run("prefill", 3, 2, 4).rows.map(row => row[3]), [1, 1, 2]);
assert.equal(run("quantization", 3, -1).rows[1][2], -1);
for (let k=2; k<=4; k++) assert.equal(run("flash", k).summary, run("flash", 1).summary);
assert.match(run("cuda", 96, 48).summary, /0 hilos.*32 lanes/);
assert.deepEqual(run("rag", 1, 1).rows[0], [1,"cache memoria",1,"Sí"]);
assert.equal(run("multimodal", 32, 16, 8).rows[2][1], "12 × 2");
assert.equal(run("tools", 0, 11, 1).rows.length, 2);
assert.equal(run("tools", 0, 3, 1).rows[2][1], 5);
assert.match(run("evaluation", 1).summary, /Diferencia: 0 pp/);
console.log("15 laboratorios: determinismo, ejemplos manuales e invariantes de controles OK.");

// Oráculos independientes de las recurrencias por teselas y del softmax estable.
const dense = (Math.exp(0) + 3*Math.exp(1) + 2*Math.exp(4) - Math.exp(2))
  / (1 + Math.exp(1) + Math.exp(4) + Math.exp(2));
for (let tile = 1; tile <= 4; tile++) {
  const [, , denominator, accumulator] = run("flash", tile).rows.at(-1)!;
  assert.ok(Math.abs(Number(accumulator)/Number(denominator) - dense) < 2e-6);
}
for (const c of [0, 1000]) {
  const probabilities = run("softmax", 1, 0, c).rows.map(row => row[2]);
  assert.deepEqual(probabilities, [Math.E, Math.E, 1].map(x => Number((x/(2*Math.E+1)).toFixed(6))));
}
for (const lab of labs) {
  for (const [label] of lab.sources) assert.ok(!label.includes("·"), label);
}
