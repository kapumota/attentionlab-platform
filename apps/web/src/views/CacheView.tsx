import { useMemo, useState } from "react";
import type { ModelChoice } from "../App";
import { GIB, KV_DTYPE_BYTES, type CapacityQuery, type ModelSpec } from "../capacity/core";
import { MODELS, fmtTokens } from "../capacity/catalog";

interface Props {
  model: ModelChoice;
  modelId: string;
  onModelId: (id: string) => void;
  query: CapacityQuery;
}

const SWEEP = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];

function kvByKind(spec: ModelSpec, T: number, kvDtype: string) {
  const out = { full: 0, sliding: 0, mla: 0 };
  for (const l of spec.layers) {
    const held = l.kind === "sliding" && l.window !== null ? Math.min(T, l.window) : T;
    out[l.kind] += held * l.cachedValuesPerToken * KV_DTYPE_BYTES[kvDtype];
  }
  return out;
}

function mhaEquivalent(spec: ModelSpec, T: number, kvDtype: string) {
  return T * spec.numLayers * 2 * spec.numHeads * spec.headDim * KV_DTYPE_BYTES[kvDtype];
}

export function CacheView({ model, modelId, onModelId, query }: Props) {
  const spec = model.spec;
  const [T, setT] = useState(SWEEP.includes(query.context_length) ? query.context_length : 32768);

  const series = useMemo(
    () =>
      SWEEP.map((t) => {
        const k = kvByKind(spec, t, query.kv_dtype);
        return { t, total: (k.full + k.sliding + k.mla) / GIB, mha: mhaEquivalent(spec, t, query.kv_dtype) / GIB };
      }),
    [spec, query.kv_dtype]
  );

  const W = 1000;
  const H = 320;
  const pad = { l: 60, r: 20, t: 28, b: 36 };
  const maxY = Math.max(...series.map((s) => Math.max(s.mha,s.total)));
  const x = (t: number) => pad.l + ((Math.log2(t) - 10) / 10) * (W - pad.l - pad.r);
  const y = (v: number) => H - pad.b - (v / maxY) * (H - pad.t - pad.b);
  const path = (key: "total" | "mha") => series.map((s, i) => `${i ? "L" : "M"}${x(s.t).toFixed(1)},${y(s[key]).toFixed(1)}`).join(" ");
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * maxY);

  const k = kvByKind(spec, T, query.kv_dtype);
  const totalT = (k.full + k.sliding + k.mla) / GIB;

  return (
    <div className="stack">
      <section className="card">
        <h2>Qué es y por qué importa</h2>
        <p>
          Al generar texto, el modelo guarda las claves y valores de cada token anterior en cada capa para no
          recalcularlos. Esa es la KV cache. Crece con el contexto y con el número de conversaciones simultáneas, y en
          contexto largo ocupa más memoria que los propios pesos. Las arquitecturas recientes la reducen de tres formas:
          compartiendo claves entre cabeceras (GQA), limitando algunas capas a una ventana de tokens recientes (SWA) o
          comprimiendo claves y valores en un latente (MLA).
        </p>
        <label className="inline">
          Modelo
          <select aria-label="Modelo" value={modelId === "custom" ? "custom" : modelId} onChange={(e) => onModelId(e.target.value)}>
            {MODELS.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
            {modelId === "custom" && <option value="custom">config.json propio</option>}
          </select>
        </label>
      </section>

      <section className="card">
        <p className="muted small">Barrido teórico sin paginación; incluye longitudes hipotéticas que pueden exceder el límite declarado ({spec.maxPositionEmbeddings ?? "desconocido"}).</p>
        <h2>KV cache de una conversación según el contexto ({query.kv_dtype.toUpperCase()})</h2>
        <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="KV cache frente a contexto">
          {yTicks.map((v) => (
            <g key={v}>
              <line x1={pad.l} x2={W - pad.r} y1={y(v)} y2={y(v)} className="grid-line" />
              <text x={pad.l - 6} y={y(v) + 4} textAnchor="end" className="tick">
                {v >= 10 ? v.toFixed(0) : v.toFixed(1)}
              </text>
            </g>
          ))}
          {SWEEP.filter((_, i) => i % 2 === 0).map((t) => (
            <text key={t} x={x(t)} y={H - pad.b + 18} textAnchor="middle" className="tick">
              {fmtTokens(t)}
            </text>
          ))}
          <text x={pad.l - 6} y={14} textAnchor="end" className="tick">GiB</text>
          <path d={path("mha")} className="line mha" />
          <path d={path("total")} className="line model" />
          <line x1={x(T)} x2={x(T)} y1={pad.t} y2={H - pad.b} className="cursor" />
        </svg>
        <div className="legend">
          <span><i className="model" /> {spec.name}</span>
          <span><i className="mha" /> Mismo modelo con MHA (sin GQA, SWA ni MLA)</span>
        </div>
      </section>

      <section className="card">
        <h2>
          Capa por capa con {fmtTokens(T)} tokens: {totalT.toFixed(2)} GiB por conversación
        </h2>
        <label className="inline">
          Contexto
          <select aria-label="Contexto" value={T} onChange={(e) => setT(Number(e.target.value))}>
            {SWEEP.map((t) => (
              <option key={t} value={t}>
                {fmtTokens(t)}
              </option>
            ))}
          </select>
        </label>
        <div className="layers" role="img" aria-label="Tokens retenidos por capa">
          {spec.layers.map((l, i) => {
            const held = l.kind === "sliding" && l.window !== null ? Math.min(T, l.window) : T;
            return (
              <span
                key={i}
                className={`layer ${l.kind}`}
                style={{ height: `${Math.max(2, (held / T) * 100)}%` }}
                title={`Capa ${i + 1}: ${l.kind === "sliding" ? `ventana de ${l.window}` : l.kind === "mla" ? "latente MLA" : "atención completa"}, guarda ${fmtTokens(held)} tokens x ${l.cachedValuesPerToken} valores`}
              />
            );
          })}
        </div>
        <div className="legend">
          {k.full > 0 && <span><i className="full" /> Atención completa: guarda los {fmtTokens(T)} tokens</span>}
          {k.sliding > 0 && <span><i className="sliding" /> Ventana: guarda solo los últimos {spec.layers.find((l) => l.kind === "sliding")?.window} tokens</span>}
          {k.mla > 0 && <span><i className="mla" /> MLA: guarda todos los tokens, pero {spec.layers[0].cachedValuesPerToken} valores por token en vez de {2 * spec.numHeads * spec.headDim}</span>}
        </div>
        {spec.notes.length > 0 && <p className="muted small">{spec.notes.join(" ")}</p>}
      </section>
    </div>
  );
}
