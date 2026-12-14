// Verifica que el núcleo TypeScript reproduce los resultados de Python.
// Ejecutar con: node --experimental-strip-types scripts/parity.ts
import { readFileSync } from "node:fs";
import { plan, specFromHfConfig } from "../src/capacity/core.ts";

type Case = {
  model_id: string;
  query: Parameters<typeof plan>[1];
  expected: Record<string, number | boolean | string>;
};

const catalog = JSON.parse(readFileSync(new URL("../src/data/model-catalog.json", import.meta.url), "utf-8"));
const cases: Case[] = JSON.parse(readFileSync(new URL("../src/data/parity-fixtures.json", import.meta.url), "utf-8"));
const byId = new Map(catalog.models.map((m: { id: string }) => [m.id, m]));

let failures = 0;
const close = (a: number, b: number, tol: number) => Math.abs(a - b) <= tol;

for (const c of cases) {
  const entry = byId.get(c.model_id) as { label: string; config: Record<string, unknown> };
  const r = plan(specFromHfConfig(entry.config, entry.label), c.query);
  const e = c.expected;
  const checks: Array<[string, boolean]> = [
    ["fits", r.fits === e.fits],
    ["status", r.status === e.status],
    ["memory_fits", r.memoryFits === e.memory_fits],
    ["max_context_memory_only", r.maxContextMemoryOnly === e.max_context_memory_only],
    ["weights_gib", close(r.weightsGib, e.weights_gib as number, 1e-4)],
    ["kv_gib", close(r.kvGib, e.kv_gib as number, 1e-4)],
    ["free_gib", close(r.freeGib, e.free_gib as number, 1e-4)],
    ["kv_bytes_per_token", close(r.kvBytesPerToken, e.kv_bytes_per_token as number, 1e-9)],
    ["max_context", r.maxContextAtConcurrency === e.max_context_at_concurrency],
    ["max_concurrency", r.maxConcurrencyAtContext === e.max_concurrency_at_context],
    ["params", close(r.totalParamsBillion, e.total_params_billion as number, 1e-4)]
  ];
  for (const [name, ok] of checks) {
    if (!ok) {
      failures++;
      console.error(`paridad falló: ${c.model_id} ${JSON.stringify(c.query)} campo ${name}`);
    }
  }
}

const base = (byId.get("llama-3.1-8b") as {config: Record<string,unknown>}).config;
const invalid: [string,unknown][] = [["num_hidden_layers",0],["hidden_size","abc"],["head_dim",-128],["num_key_value_heads",0],["layer_types",Array(32).fill("mamba")],["num_attention_heads",false],["max_position_embeddings",-1],["tie_word_embeddings","false"],["architectures",["LlamaForSequenceClassification"]],["vision_config",{}],["sliding_window",32],["text_config",base],["model_type",["llama"]]];
for (const [key,value] of invalid) {
  try { specFromHfConfig({...base,[key]:value}); failures++; console.error(`config inválido aceptado: ${key}`); } catch { /* esperado */ }
}
const invalidQueries = [{vram_gib:"8"}, {vram_gib:true}, {concurrency:1.5}, {weight_dtype:"toString"}, {kv_dtype:"__proto__"}];
for (const patch of invalidQueries) {
  try {
    plan(specFromHfConfig(base), {...cases[0].query,...patch} as Case["query"]);
    failures++;
  } catch { /* esperado */ }
}
console.log(`regresión adversarial TypeScript: ${invalid.length + invalidQueries.length} entradas verificadas`);
if (failures) {
  console.error(`${failures} diferencias entre TypeScript y Python`);
  process.exit(1);
}
console.log(`paridad TypeScript/Python: ${cases.length} casos OK`);
