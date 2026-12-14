// Copia en TypeScript de apps/api/app/core (model_spec.py + capacity.py).
// Python es la fuente de verdad; scripts/parity.ts verifica la equivalencia
// contra apps/web/src/data/parity-fixtures.json en cada `npm run check`.
// Este archivo no importa nada para poder ejecutarse con node --experimental-strip-types.

export type LayerKind = "full" | "sliding" | "mla";
export type HfConfig = Record<string, unknown>;

export interface LayerSpec {
  kind: LayerKind;
  window: number | null;
  cachedValuesPerToken: number;
}

export interface Params {
  embedding: number;
  lmHead: number;
  attention: number;
  mlp: number;
  norms: number;
  other: number;
}

export interface ModelSpec {
  name: string;
  modelType: string;
  numLayers: number;
  hiddenSize: number;
  numHeads: number;
  numKvHeads: number;
  headDim: number;
  mhaValuesPerLayer: number;
  layers: LayerSpec[];
  params: Params;
  notes: string[];
  maxPositionEmbeddings: number | null;
}

export const GIB = 2 ** 30;

export const KV_DTYPE_BYTES: Record<string, number> = {
  fp32: 4,
  fp16: 2,
  bf16: 2,
  fp8: 1,
  q8_0: 34 / 32,
  q4_0: 18 / 32
};

export const WEIGHT_DTYPE_BYTES: Record<string, number> = {
  fp32: 4,
  bf16: 2,
  fp16: 2,
  fp8: 1,
  int8: 1,
  int4_g128: 0.5 + 2 / 128 + 1 / (2 * 128)
};

export const NOT_MODELED = [
  "activaciones pico durante prefill",
  "CUDA graphs y workspace de kernels (cuBLAS, FlashAttention)",
  "contexto CUDA y memoria del driver",
  "fragmentación del asignador",
  "torre de visión en modelos multimodales"
];

const SUPPORTED = ["llama", "mistral", "qwen2", "qwen3", "gemma2", "gemma3", "gemma3_text", "deepseek_v2", "deepseek_v3"];

function num(cfg: HfConfig, key: string): number {
  const v = cfg[key];
  if (v === null || v === undefined) throw new Error(`falta el campo obligatorio "${key}" en config.json`);
  if (typeof v !== "number" || !Number.isSafeInteger(v) || v < 1) throw new Error(`${key}: entero positivo requerido`);
  return v;
}

function opt(cfg: HfConfig, key: string): number | null {
  const v = cfg[key];
  return v === null || v === undefined ? null : v as number;
}

function validateConfig(cfg: HfConfig, modelType: string) {
  const nonnegative = ["max_window_layers", "first_k_dense_replace", "n_shared_experts"];
  const bounds: Record<string, number> = {num_hidden_layers:512, max_position_embeddings:16777216, vocab_size:2000000, num_attention_heads:512, num_key_value_heads:512, head_dim:4096, sliding_window:16777216, n_routed_experts:1024, n_shared_experts:1024};
  const keys = [...Object.keys(bounds), ...nonnegative, "hidden_size", "intermediate_size", "kv_lora_rank", "q_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim", "moe_intermediate_size", "moe_layer_freq", "sliding_window_pattern"];
  for (const k of keys) {
    const v = cfg[k];
    if (v == null) continue;
    if (typeof v !== "number" || !Number.isSafeInteger(v) || v < (nonnegative.includes(k) ? 0 : 1) || v > (bounds[k] ?? 262144)) throw new Error(`${k}: entero fuera de rango o tipo inválido`);
  }
  for (const k of ["tie_word_embeddings", "attention_bias", "use_sliding_window", "mlp_bias"]) {
    if (k in cfg && typeof cfg[k] !== "boolean") throw new Error(`${k}: se requiere booleano`);
  }
  if (cfg.mlp_bias || (cfg.attention_bias && modelType !== "qwen2")) throw new Error("bias no modelado");
  if (cfg.layer_types != null) {
    const lt = cfg.layer_types;
    if (!Array.isArray(lt) || lt.length !== cfg.num_hidden_layers || lt.some(x => x !== "full_attention" && x !== "sliding_attention") || modelType.startsWith("deepseek")) throw new Error("layer_types inválido o no soportado");
    if (lt.includes("sliding_attention") && !cfg.sliding_window) throw new Error("falta sliding_window");
  }
  if (cfg.use_sliding_window && !cfg.sliding_window) throw new Error("falta sliding_window");
  for (const k of ["max_window_layers", "first_k_dense_replace"]) if ((k !== "max_window_layers" || cfg.use_sliding_window) && (opt(cfg,k) ?? 0) > (opt(cfg,"num_hidden_layers") ?? 0)) throw new Error(`${k} supera número de capas`);
}

export function specFromHfConfig(raw: HfConfig, name?: string): ModelSpec {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) throw new Error("config.json debe ser un objeto");
  if ("text_config" in raw && (!raw.text_config || typeof raw.text_config !== "object" || Array.isArray(raw.text_config))) throw new Error("text_config debe ser un objeto");
  let cfg = raw;
  const text = raw["text_config"];
  if (text && typeof text === "object") {
    const nested = text as HfConfig;
    if (raw.model_type !== "gemma3" || ("model_type" in nested && nested.model_type !== "gemma3" && nested.model_type !== "gemma3_text")) {
      throw new Error("solo se admite text_config de Gemma 3");
    }
    cfg = { ...nested, model_type: "gemma3" };
  }
  const modelType = cfg.model_type;
  if (typeof modelType !== "string" || !SUPPORTED.includes(modelType)) {
    throw new Error(`model_type "${modelType}" no soportado; soportados: ${SUPPORTED.join(", ")}`);
  }
  if ("vision_config" in cfg || "audio_config" in cfg) throw new Error("configuración multimodal fuera del alcance");
  const architectures: Record<string, string> = {
    llama: "LlamaForCausalLM", mistral: "MistralForCausalLM", qwen2: "Qwen2ForCausalLM",
    qwen3: "Qwen3ForCausalLM", gemma2: "Gemma2ForCausalLM", gemma3: "Gemma3ForCausalLM",
    gemma3_text: "Gemma3ForCausalLM", deepseek_v2: "DeepseekV2ForCausalLM", deepseek_v3: "DeepseekV3ForCausalLM"
  };
  const declared = cfg.architectures;
  if (declared != null && (!Array.isArray(declared) || declared.length !== 1 || declared[0] !== architectures[modelType])) {
    throw new Error("architectures no soportado para la familia declarada");
  }
  if (modelType === "llama" && (cfg.sliding_window || cfg.use_sliding_window ||
      (Array.isArray(cfg.layer_types) && cfg.layer_types.includes("sliding_attention")))) {
    throw new Error("ventana deslizante no soportada para llama");
  }
  validateConfig(cfg, modelType);
  const L = num(cfg, "num_hidden_layers");
  const h = num(cfg, "hidden_size");
  const nh = num(cfg, "num_attention_heads");
  const nkv = opt(cfg, "num_key_value_heads") ?? nh;
  if (nkv > nh || nh % nkv !== 0) throw new Error(`num_key_value_heads=${nkv} debe dividir a num_attention_heads=${nh}`);
  if (opt(cfg,"head_dim") === null && h % nh !== 0) throw new Error("hidden_size debe dividirse entre heads si no hay head_dim");
  const hd = opt(cfg, "head_dim") ?? Math.floor(h / nh);
  if (hd < 1) throw new Error("head_dim inválido");
  const notes: string[] = [];
  if ("text_config" in raw || modelType === "gemma3" || modelType === "gemma3_text") notes.push("Alcance textual: no incluye torre de visión ni proyector multimodal; no confirma el checkpoint completo.");
  if (cfg.rope_scaling != null) notes.push("RoPE scaling declarado: no se infiere una extensión adicional al límite de contexto publicado.");
  let mhaValuesPerLayer = 2 * nh * hd;
  let layers: LayerSpec[];
  let params: Params;

  if (modelType === "deepseek_v2" || modelType === "deepseek_v3") {
    const kvRank = num(cfg, "kv_lora_rank");
    const rope = num(cfg, "qk_rope_head_dim");
    mhaValuesPerLayer = nh * (num(cfg, "qk_nope_head_dim") + rope + num(cfg, "v_head_dim"));
    layers = Array.from({ length: L }, () => ({ kind: "mla" as const, window: null, cachedValuesPerToken: kvRank + rope }));
    params = deepseekParams(cfg, h, nh, L);
    notes.push(`MLA: se cachea c_KV (${kvRank}) y la clave RoPE (${rope}) por token y capa, sin factor 2.`);
  } else {
    const per = 2 * nkv * hd;
    layers = layerKinds(cfg, modelType, L).map(([kind, window]) => ({ kind, window, cachedValuesPerToken: per }));
    params = denseParams(cfg, modelType, h, nh, nkv, hd, L);
  }
  const nSliding = layers.filter((l) => l.kind === "sliding").length;
  if (nSliding) notes.push(`${nSliding} de ${L} capas usan ventana deslizante.`);

  if (totalParams(params) > 2**43) throw new Error("parámetros fuera de rango");
  return { maxPositionEmbeddings: opt(cfg,"max_position_embeddings"), name: name ?? modelType, modelType, numLayers: L, hiddenSize: h, numHeads: nh, numKvHeads: nkv, headDim: hd, mhaValuesPerLayer, layers, params, notes };
}

function layerKinds(cfg: HfConfig, modelType: string, L: number): Array<[LayerKind, number | null]> {
  const window = opt(cfg, "sliding_window");
  const layerTypes = cfg["layer_types"];
  if (Array.isArray(layerTypes) && layerTypes.length === L) {
    return layerTypes.map((t) => (t === "sliding_attention" ? ["sliding", window] : ["full", null]));
  }
  if (modelType === "gemma2") {
    const w = num(cfg, "sliding_window");
    return Array.from({ length: L }, (_, i) => (i % 2 === 0 ? ["sliding", w] : ["full", null]));
  }
  if (modelType === "gemma3" || modelType === "gemma3_text") {
    const w = num(cfg, "sliding_window");
    const pattern = opt(cfg, "sliding_window_pattern") ?? 6;
    return Array.from({ length: L }, (_, i) => ((i + 1) % pattern ? ["sliding", w] : ["full", null]));
  }
  if (modelType === "qwen2" || modelType === "qwen3") {
    if (cfg["use_sliding_window"] && window) {
      const mwl = opt(cfg, "max_window_layers") ?? L;
      return Array.from({ length: L }, (_, i) => (i >= mwl ? ["sliding", window] : ["full", null]));
    }
    return Array.from({ length: L }, () => ["full", null]);
  }
  if (window) return Array.from({ length: L }, () => ["sliding", window]);
  return Array.from({ length: L }, () => ["full", null]);
}

function denseParams(cfg: HfConfig, modelType: string, h: number, nh: number, nkv: number, hd: number, L: number): Params {
  const inter = num(cfg, "intermediate_size");
  const vocab = num(cfg, "vocab_size");
  const tiedRaw = cfg["tie_word_embeddings"];
  const tied = tiedRaw === undefined ? modelType.startsWith("gemma") : Boolean(tiedRaw);
  const q = h * nh * hd;
  const kv = 2 * h * nkv * hd;
  const o = nh * hd * h;
  const bias = modelType === "qwen2" || cfg["attention_bias"] ? nh * hd + 2 * nkv * hd : 0;
  const qkNorm = ["qwen3", "gemma3", "gemma3_text"].includes(modelType) ? 2 * hd : 0;
  const normsPerLayer = modelType.startsWith("gemma") ? 4 * h : 2 * h;
  return {
    embedding: vocab * h,
    lmHead: tied ? 0 : vocab * h,
    attention: L * (q + kv + o),
    mlp: L * 3 * h * inter,
    norms: L * (normsPerLayer + qkNorm) + h,
    other: L * bias
  };
}

function deepseekParams(cfg: HfConfig, h: number, nh: number, L: number): Params {
  const vocab = num(cfg, "vocab_size");
  const kvRank = num(cfg, "kv_lora_rank");
  const rope = num(cfg, "qk_rope_head_dim");
  const nope = num(cfg, "qk_nope_head_dim");
  const vDim = num(cfg, "v_head_dim");
  const qRank = opt(cfg, "q_lora_rank");
  const q = qRank ? h * qRank + qRank * nh * (nope + rope) : h * nh * (nope + rope);
  const kvA = h * (kvRank + rope);
  const kvB = kvRank * nh * (nope + vDim);
  const o = nh * vDim * h;
  const inter = num(cfg, "intermediate_size");
  const moeInter = num(cfg, "moe_intermediate_size");
  const nRouted = num(cfg, "n_routed_experts");
  const nShared = opt(cfg, "n_shared_experts") ?? 0;
  const firstDense = opt(cfg, "first_k_dense_replace") ?? 0;
  const freq = opt(cfg, "moe_layer_freq") ?? 1;
  let moeLayers = 0;
  for (let i = 0; i < L; i++) if (i >= firstDense && i % freq === 0) moeLayers++;
  const routerBias = cfg["topk_method"] === "noaux_tc" ? nRouted : 0;
  const perMoe = 3 * h * moeInter * (nRouted + nShared);
  return {
    embedding: vocab * h,
    lmHead: cfg["tie_word_embeddings"] ? 0 : vocab * h,
    attention: L * (q + kvA + kvB + o),
    mlp: (L - moeLayers) * 3 * h * inter + moeLayers * perMoe,
    norms: L * (2 * h + kvRank + (qRank ?? 0)) + h,
    other: moeLayers * (h * nRouted + routerBias)
  };
}

export const totalParams = (p: Params) => p.embedding + p.lmHead + p.attention + p.mlp + p.norms + p.other;

export interface CapacityQuery {
  context_length: number;
  concurrency: number;
  vram_gib: number;
  weight_dtype: string;
  kv_dtype: string;
  gpu_memory_utilization: number;
  runtime_reserve_gib: number;
  block_size: number;
}

export const DEFAULT_QUERY: CapacityQuery = {
  context_length: 32768,
  concurrency: 1,
  vram_gib: 16,
  weight_dtype: "bf16",
  kv_dtype: "bf16",
  gpu_memory_utilization: 0.9,
  runtime_reserve_gib: 0,
  block_size: 16
};

const ceilTo = (v: number, b: number) => Math.ceil(v / b) * b;

export function weightBytes(spec: ModelSpec, dtype: string): number {
  const p = spec.params;
  const linear = WEIGHT_DTYPE_BYTES[dtype];
  const rest = dtype === "int4_g128" || dtype === "int8" || dtype === "fp8" ? 2 : linear;
  return linear * (p.attention + p.mlp) + rest * (p.embedding + p.lmHead + p.norms + p.other);
}

export function kvBytesPerSequence(spec: ModelSpec, T: number, kvDtype: string, blockSize = 1): number {
  let total = 0;
  for (const layer of spec.layers) {
    const held = layer.kind === "sliding" && layer.window !== null ? Math.min(T, layer.window) : T;
    total += ceilTo(held, blockSize) * layer.cachedValuesPerToken;
  }
  return total * KV_DTYPE_BYTES[kvDtype];
}

export function kvBytesPerTokenFull(spec: ModelSpec, kvDtype: string): number {
  return KV_DTYPE_BYTES[kvDtype] * spec.layers.reduce((s, l) => s + l.cachedValuesPerToken, 0);
}

// Python usa Fraction sobre el decimal serializado. La comparación en ticks
// (1/256 B) conserva los límites discretos también en el navegador.
const ticksPerByte = 256n;
type Ratio = [numerator: bigint, denominator: bigint];

function decimal(value: number): Ratio {
  const [coefficient, exponent = "0"] = value.toString().split("e");
  const [integer, fraction = ""] = coefficient.split(".");
  const power = Number(exponent) - fraction.length;
  const digits = BigInt(integer + fraction);
  return power >= 0 ? [digits * 10n ** BigInt(power), 1n] : [digits, 10n ** BigInt(-power)];
}

function kvBudget(spec: ModelSpec, q: CapacityQuery): Ratio {
  const [vram, vramScale] = decimal(q.vram_gib);
  const [util, utilScale] = decimal(q.gpu_memory_utilization);
  const [reserve, reserveScale] = decimal(q.runtime_reserve_gib);
  const scale = vramScale * utilScale * reserveScale;
  const gibTicks = BigInt(GIB) * ticksPerByte;
  const available = (vram * util * reserveScale - reserve * vramScale * utilScale) * gibTicks;
  const weights = BigInt(weightBytes(spec, q.weight_dtype) * Number(ticksPerByte)) * scale;
  return [available - weights, scale];
}

function kvTicks(spec: ModelSpec, t: number, q: CapacityQuery) {
  // Multiplicar enteros después de convertir evita perder bits en contextos grandes.
  const scale = BigInt(KV_DTYPE_BYTES[q.kv_dtype] * Number(ticksPerByte));
  return scale * spec.layers.reduce((total, layer) => {
    const held = layer.kind === "sliding" && layer.window !== null ? Math.min(t, layer.window) : t;
    return total + BigInt(ceilTo(held, q.block_size)) * BigInt(layer.cachedValuesPerToken);
  }, 0n);
}

export const CONTEXT_CAP = 1 << 24;

export function maxContext(spec: ModelSpec, q: CapacityQuery): number {
  const [budget, scale] = kvBudget(spec, q);
  if (budget <= 0n) return 0;
  const fits = (t: number) => BigInt(q.concurrency) * kvTicks(spec, t, q) * scale <= budget;
  if (!fits(1)) return 0;
  if (fits(CONTEXT_CAP)) return CONTEXT_CAP;
  let lo = 1;
  let hi = CONTEXT_CAP;
  while (hi - lo > 1) {
    const mid = Math.floor((lo + hi) / 2);
    if (fits(mid)) lo = mid;
    else hi = mid;
  }
  return lo;
}

export function maxConcurrency(spec: ModelSpec, q: CapacityQuery): number {
  const [budget, scale] = kvBudget(spec, q);
  if (budget <= 0n) return 0;
  return Number(budget / (kvTicks(spec, q.context_length, q) * scale));
}

export interface PlanResult {
  fits: boolean;
  memoryFits: boolean;
  status: "UNSUPPORTED_CONFIGURATION" | "FEASIBLE_L0_CONDITIONAL" | "INFEASIBLE_L0";
  maxContextMemoryOnly: number;
  declaredContextLimit: number | null;
  weightsOverflow: boolean;
  usableGib: number;
  weightsGib: number;
  kvGib: number;
  reserveGib: number;
  freeGib: number;
  kvBytesPerToken: number;
  mhaEquivalentKvGib: number;
  kvReductionVsMha: number;
  maxContextAtConcurrency: number;
  maxConcurrencyAtContext: number;
  totalParamsBillion: number;
  layerSummary: Record<string, number>;
}

export function plan(spec: ModelSpec, q: CapacityQuery): PlanResult {
  if (typeof q.vram_gib !== "number" || typeof q.gpu_memory_utilization !== "number" || typeof q.runtime_reserve_gib !== "number" || !Number.isInteger(q.context_length) || q.context_length < 1 || q.context_length > CONTEXT_CAP || !Number.isInteger(q.concurrency) || q.concurrency < 1 || q.concurrency > 4096 || !(q.vram_gib > 0 && q.vram_gib <= 4096) || !(q.gpu_memory_utilization > 0 && q.gpu_memory_utilization <= 1) || !(q.runtime_reserve_gib >= 0 && q.runtime_reserve_gib <= 4096) || !Number.isInteger(q.block_size) || q.block_size < 1 || q.block_size > 1024 || !Object.prototype.hasOwnProperty.call(WEIGHT_DTYPE_BYTES,q.weight_dtype) || !Object.prototype.hasOwnProperty.call(KV_DTYPE_BYTES,q.kv_dtype)) throw new Error("consulta inválida");
  const usable = q.vram_gib * GIB * q.gpu_memory_utilization;
  const w = weightBytes(spec, q.weight_dtype);
  const kv = q.concurrency * kvBytesPerSequence(spec, q.context_length, q.kv_dtype, q.block_size);
  const reserve = q.runtime_reserve_gib * GIB;
  const free = usable - w - kv - reserve;
  const [budget, scale] = kvBudget(spec, q);
  const memoryFits = BigInt(q.concurrency) * kvTicks(spec, q.context_length, q) * scale <= budget;
  const mhaKv =
    q.concurrency * KV_DTYPE_BYTES[q.kv_dtype] * ceilTo(q.context_length, q.block_size) * spec.numLayers * spec.mhaValuesPerLayer;
  const layerSummary: Record<string, number> = {};
  for (const l of spec.layers) layerSummary[l.kind] = (layerSummary[l.kind] ?? 0) + 1;
  const contextOk = spec.maxPositionEmbeddings !== null && q.context_length <= spec.maxPositionEmbeddings;
  const memoryMax = maxContext(spec,q);
  return {
    fits: memoryFits && contextOk,
    memoryFits,
    status: !contextOk ? "UNSUPPORTED_CONFIGURATION" : memoryFits ? "FEASIBLE_L0_CONDITIONAL" : "INFEASIBLE_L0",
    maxContextMemoryOnly: memoryMax,
    declaredContextLimit: spec.maxPositionEmbeddings,
    weightsOverflow: budget < 0n,
    usableGib: usable / GIB,
    weightsGib: w / GIB,
    kvGib: kv / GIB,
    reserveGib: q.runtime_reserve_gib,
    freeGib: free / GIB,
    kvBytesPerToken: kvBytesPerTokenFull(spec, q.kv_dtype),
    mhaEquivalentKvGib: mhaKv / GIB,
    kvReductionVsMha: mhaKv ? 1 - kv / mhaKv : 0,
    maxContextAtConcurrency: spec.maxPositionEmbeddings === null ? 0 : Math.min(memoryMax,spec.maxPositionEmbeddings),
    maxConcurrencyAtContext: contextOk ? maxConcurrency(spec, q) : 0,
    totalParamsBillion: totalParams(spec.params) / 1e9,
    layerSummary
  };
}
