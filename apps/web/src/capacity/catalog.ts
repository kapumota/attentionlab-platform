import data from "../data/model-catalog.json";
import type { HfConfig } from "./core";

export interface CatalogModel {
  id: string;
  label: string;
  hf_id: string;
  published_params_billion: number | null;
  config: HfConfig;
  provenance: { status: string; source: string | null; revision: string | null;
    license: string | null; sha256: string | null; http_status: number | null } | null;
}

export interface GpuPreset {
  id: string;
  label: string;
  vram_gib: number;
}

export const MODELS = data.models as CatalogModel[];
export const GPUS = data.gpus as GpuPreset[];

export const WEIGHT_DTYPES: Array<{ id: string; label: string }> = [
  { id: "bf16", label: "BF16" },
  { id: "fp8", label: "FP8" },
  { id: "int8", label: "INT8 nominal" },
  { id: "int4_g128", label: "INT4 nominal (g128)" }
];

export const KV_DTYPES: Array<{ id: string; label: string }> = [
  { id: "bf16", label: "BF16 (por defecto)" },
  { id: "fp8", label: "FP8 nominal" },
  { id: "q8_0", label: "q8_0 (llama.cpp)" },
  { id: "q4_0", label: "q4_0 (llama.cpp)" }
];

export const CONTEXTS = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 1048576];

export function fmtTokens(t: number): string {
  if (t >= 1048576 && t % 1048576 === 0) return `${t / 1048576}M`;
  if (t >= 1024 && t % 1024 === 0) return `${t / 1024}k`;
  return t.toLocaleString("es-PE");
}

export function fmtGib(x: number, digits = 2): string {
  return `${x.toFixed(digits)} GiB`;
}
