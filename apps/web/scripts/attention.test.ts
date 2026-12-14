// Pruebas de las funciones de análisis de atención sobre la captura distribuida.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { averageHeads, displayPiece, sentenceFromPieces, summarizeRow } from "../src/attention/analysis.ts";

assert.deepEqual(displayPiece("Ġmemoria"), { text: "memoria", wordStart: true });
assert.deepEqual(displayPiece("ce"), { text: "ce", wordStart: false });
assert.equal(displayPiece("Ċ").text, "↵");
assert.equal(sentenceFromPieces(["El", "Ġg", "ato", "Ġdu", "er", "me"]), "El gato duerme");

const row = [0.5, 0.1, 0.3, 0.1];
const s = summarizeRow(row, 3, 2);
assert.equal(s.top, 0);
assert.equal(s.topContent, 2);
assert.equal(s.sinkMass, 0.5);
assert.equal(s.windowStart, 2);
assert.ok(Math.abs(s.outsideWindow - 0.6) < 1e-12);
assert.equal(summarizeRow([1], 0, 4).topContent, null);
assert.equal(summarizeRow(row, 3, 99).outsideWindow, 0);

const capture = JSON.parse(readFileSync(new URL("../src/data/real-attention.json", import.meta.url), "utf-8"));
let rows = 0;
for (const example of capture.examples) {
  for (const layer of example.layers) {
    const avg = averageHeads(layer);
    avg.forEach((r: number[], i: number) => {
      assert.ok(Math.abs(r.reduce((a, b) => a + b, 0) - 1) < 1e-5);
      assert.ok(r.slice(i + 1).every((p) => p === 0));
      const sum = summarizeRow(r, i, 1);
      assert.ok(sum.outsideWindow >= 0 && sum.outsideWindow <= 1 + 1e-9);
      rows++;
    });
  }
}
console.log(`análisis de atención: ${rows} filas promediadas verificadas`);
