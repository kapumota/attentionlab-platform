import { useMemo, useState } from "react";
import type { ModelChoice } from "../App";
import { plan, specFromHfConfig, type CapacityQuery, type PlanResult } from "../capacity/core";
import { CONTEXTS, GPUS, KV_DTYPES, MODELS, WEIGHT_DTYPES, fmtGib, fmtTokens } from "../capacity/catalog";

interface Props {
  model: ModelChoice;
  modelId: string;
  onModelId: (id: string) => void;
  customConfig: string;
  onCustomConfig: (text: string) => void;
  customError: string | null;
  query: CapacityQuery;
  onQuery: (q: CapacityQuery) => void;
}

const conv = (n: number) => (n === 1 ? "1 conversación" : `${n} conversaciones`);

export function contextLimitReason(r: PlanResult): string {
  if (r.declaredContextLimit === null) return "límite declarado desconocido";
  return r.maxContextMemoryOnly >= r.declaredContextLimit ? "lo limita el modelo" : "lo limita la memoria";
}

export function fitLabel(r: PlanResult, contextLength: number): string {
  if (r.declaredContextLimit === null) return "límite desconocido";
  if (contextLength > r.declaredContextLimit) return "excede contexto";
  return r.fits ? "solo L0" : "no";
}

export function verdict(r: PlanResult, q: CapacityQuery): string {
  const ctx = fmtTokens(q.context_length);
  if (r.declaredContextLimit === null) {
    return "El config.json no declara max_position_embeddings, así que no se puede saber si el modelo admite ese contexto.";
  }
  if (r.status === "UNSUPPORTED_CONFIGURATION") {
    return `El modelo declara un contexto máximo de ${fmtTokens(r.declaredContextLimit)} tokens; ${ctx} lo excede. No se infieren extensiones RoPE/YaRN no modeladas.`;
  }
  if (r.weightsOverflow) {
    return `No cabe. Solo los pesos ocupan ${fmtGib(r.weightsGib)} y la memoria utilizable es ${fmtGib(r.usableGib - r.reserveGib)}. Prueba pesos en INT4 o una GPU más grande.`;
  }
  if (r.fits) {
    const verb = q.concurrency === 1 ? "ocupa" : "ocupan";
    return `Compatible solo en L0 (ejecución física no confirmada). ${conv(q.concurrency)} de ${ctx} tokens ${verb} ${fmtGib(r.kvGib)} de KV cache y sobran ${fmtGib(r.freeGib)}. Cota lógica: hasta ${conv(r.maxConcurrencyAtContext)}. ${q.runtime_reserve_gib === 0 ? "Reserva cero: margen del motor sin cuantificar." : "Reserva declarada, no calibrada por esta herramienta."}`;
  }
  const alt = r.maxConcurrencyAtContext ? `caben hasta ${conv(r.maxConcurrencyAtContext)} de ${ctx}` : `no cabe ninguna conversación de ${ctx}`;
  const ctxAlt = r.maxContextAtConcurrency ? fmtTokens(r.maxContextAtConcurrency) : "0";
  const would = q.concurrency === 1 ? "cabría" : "cabrían";
  return `No cabe. Faltan ${fmtGib(-r.freeGib)}. Con esta GPU ${alt}; ${conv(q.concurrency)} ${would} con hasta ${ctxAlt} tokens.`;
}

function L0() {
  return (
    <span className="badge" title="Nivel L0: contabilidad analítica bajo supuestos y campos disponibles. Sin validar todavía contra un motor (L2) ni medida en GPU (L3).">
      L0
    </span>
  );
}

export function CapacityView(props: Props) {
  const { model, query, onQuery } = props;
  const [advanced, setAdvanced] = useState(false);
  const [gpuId, setGpuId] = useState("rtx-4080-super");
  const r = useMemo(() => plan(model.spec, query), [model, query]);
  const set = (patch: Partial<CapacityQuery>) => onQuery({ ...query, ...patch });

  const selectedGpu = GPUS.find((g) => g.id === gpuId);
  const gpuMatch = selectedGpu && selectedGpu.vram_gib === query.vram_gib ? selectedGpu : GPUS.find((g) => g.vram_gib === query.vram_gib);

  const comparison = useMemo(
    () =>
      MODELS.map((m) => {
        const spec = specFromHfConfig(m.config, m.label);
        return { id: m.id, label: m.label, spec, r: plan(spec, query) };
      }),
    [query]
  );

  const total = Math.max(r.usableGib, r.weightsGib + r.kvGib + r.reserveGib);
  const pct = (x: number) => `${Math.max(0, (x / total) * 100)}%`;

  return (
    <div className="grid">
      <section className="card controls" aria-label="Parámetros">
        <label>
          Modelo
          <select aria-label="Modelo" value={props.modelId} onChange={(e) => props.onModelId(e.target.value)}>
            {MODELS.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
            <option value="custom">Pegar mi config.json…</option>
          </select>
        </label>
        {props.modelId === "custom" && (
          <label>
            config.json de Hugging Face
            <textarea
              rows={8}
              placeholder='{"model_type": "llama", "num_hidden_layers": 32, ...}'
              value={props.customConfig}
              onChange={(e) => props.onCustomConfig(e.target.value)}
            />
            {props.customError && <span className="error">{props.customError}</span>}
          </label>
        )}

        <label>
          GPU
          <select aria-label="GPU"
            value={gpuMatch ? gpuMatch.id : "custom"}
            onChange={(e) => {
              const g = GPUS.find((x) => x.id === e.target.value);
              if (g) {
                setGpuId(g.id);
                set({ vram_gib: g.vram_gib });
              }
            }}
          >
            {GPUS.map((g) => (
              <option key={g.id} value={g.id}>
                {g.label}
              </option>
            ))}
            {!gpuMatch && <option value="custom">{query.vram_gib} GiB (propia)</option>}
          </select>
        </label>
        <label>
          VRAM (GiB)
          <input aria-label="VRAM (GiB)" type="number" min={1} max={4096} step="any" value={query.vram_gib} onChange={(e) => set({ vram_gib: Math.min(4096, Math.max(1, Number(e.target.value) || 1)) })} />
          <small>El preset es nominal, no una medición. Introduce la memoria disponible real y ajusta la fracción del motor.</small>
        </label>

        <label>
          Contexto por conversación (tokens)
          <select aria-label="Contexto por conversación (tokens)" value={CONTEXTS.includes(query.context_length) ? query.context_length : ""} onChange={(e) => set({ context_length: Number(e.target.value) })}>
            {!CONTEXTS.includes(query.context_length) && <option value="">{fmtTokens(query.context_length)}</option>}
            {CONTEXTS.map((c) => (
              <option key={c} value={c}>
                {fmtTokens(c)}
              </option>
            ))}
          </select>
        </label>

        <label>
          Conversaciones simultáneas
          <input type="number" min={1} max={4096} value={query.concurrency} onChange={(e) => set({ concurrency: Math.min(4096, Math.max(1, Math.floor(Number(e.target.value) || 1))) })} />
        </label>

        <label>
          Precisión de pesos
          <select aria-label="Precisión de pesos" value={query.weight_dtype} onChange={(e) => set({ weight_dtype: e.target.value })}>
            {WEIGHT_DTYPES.map((d) => (
              <option key={d.id} value={d.id}>
                {d.label}
              </option>
            ))}
          </select>
        </label>
        <label>
          Precisión de KV cache
          <select aria-label="Precisión de KV cache" value={query.kv_dtype} onChange={(e) => set({ kv_dtype: e.target.value })}>
            {KV_DTYPES.map((d) => (
              <option key={d.id} value={d.id}>
                {d.label}
              </option>
            ))}
          </select>
        </label>

        <button className="link" onClick={() => setAdvanced(!advanced)}>
          {advanced ? "Ocultar" : "Mostrar"} supuestos del motor
        </button>
        {advanced && (
          <div className="advanced">
            <label>
              Fracción de VRAM que usa el motor
              <input type="number" min={0.1} max={1} step={0.01} value={query.gpu_memory_utilization} onChange={(e) => set({ gpu_memory_utilization: Math.min(1, Math.max(0.1, Number(e.target.value) || 0.9)) })} />
              <small>0.90 es el supuesto inicial de este planificador.</small>
            </label>
            <label>
              Reserva para lo no modelado (GiB)
              <input type="number" min={0} step={0.25} value={query.runtime_reserve_gib} onChange={(e) => set({ runtime_reserve_gib: Math.min(4096, Math.max(0, Number(e.target.value) || 0)) })} />
              <small>Activaciones, CUDA graphs, workspace. Por defecto 0: mídelo con tu motor.</small>
            </label>
            <label>
              Tamaño de página de KV (tokens)
              <input type="number" min={1} max={1024} value={query.block_size} onChange={(e) => set({ block_size: Math.min(1024, Math.max(1, Math.floor(Number(e.target.value) || 16))) })} />
              <small>Usa el tamaño reportado por tu motor. El valor 1 aproxima la contabilidad sin paginación.</small>
            </label>
          </div>
        )}
      </section>

      <section className="results" hidden={!!props.customError}>
        <div className={`card verdict ${r.fits ? "conditional" : "no"}`}>
          <p className="verdict-text">{verdict(r, query)}</p>
          {model.spec.notes.length > 0 && <p className="muted small">{model.spec.notes.join(" ")}</p>}
          <p className="muted">
            {model.spec.name} · {r.totalParamsBillion.toFixed(2)} B parámetros ·{" "}
            {MODELS.find(entry => entry.id === model.id)?.provenance?.status === "VERIFIED_SHAPES"
              ? "dimensiones verificadas" : "dimensiones sin verificar"} ·{" "}
            {Object.entries(r.layerSummary)
              .map(([k, n]) => `${n} capas ${k === "full" ? "de atención completa" : k === "sliding" ? "con ventana" : "MLA"}`)
              .join(", ")}
          </p>
        </div>

        <div className="card">
          <h2>
            Memoria de la GPU <L0 />
          </h2>
          <div className="bar" role="img" aria-label="Reparto de memoria">
            <span className="seg weights" style={{ width: pct(r.weightsGib) }} title={`Pesos ${fmtGib(r.weightsGib)}`} />
            <span className="seg kv" style={{ width: pct(r.kvGib) }} title={`KV cache ${fmtGib(r.kvGib)}`} />
            <span className="seg reserve" style={{ width: pct(r.reserveGib) }} title={`Reserva ${fmtGib(r.reserveGib)}`} />
            <span className="limit" style={{ left: pct(r.usableGib) }} title={`Utilizable ${fmtGib(r.usableGib)}`} />
          </div>
          <div className="legend">
            <span><i className="weights" /> Pesos {fmtGib(r.weightsGib)}</span>
            <span><i className="kv" /> KV cache {fmtGib(r.kvGib)}</span>
            {r.reserveGib > 0 && <span><i className="reserve" /> Reserva {fmtGib(r.reserveGib)}</span>}
            <span><i className="limitkey" /> Límite utilizable {fmtGib(r.usableGib)}</span>
          </div>
        </div>

        <div className="metrics">
          <div className="card metric">
            <span>Contexto máximo con {conv(query.concurrency)}</span>
            <strong>{r.maxContextAtConcurrency ? fmtTokens(r.maxContextAtConcurrency) : "0"}</strong>
            <small>
              {contextLimitReason(r)} · memoria: {fmtTokens(r.maxContextMemoryOnly)} · modelo:{" "}
              {r.declaredContextLimit === null ? "desconocido" : fmtTokens(r.declaredContextLimit)}
            </small>
            <L0 />
          </div>
          <div className="card metric">
            <span>Conversaciones máximas de {fmtTokens(query.context_length)}</span>
            <strong>{r.maxConcurrencyAtContext}</strong>
            <L0 />
          </div>
          <div className="card metric">
            <span>KV cache por token</span>
            <strong>{(r.kvBytesPerToken / 1024).toFixed(1)} KiB</strong>
            <L0 />
          </div>
          <div className="card metric">
            <span>Ahorro de KV frente a MHA equivalente</span>
            <strong>{(r.kvReductionVsMha * 100).toFixed(1)} %</strong>
            <L0 />
          </div>
        </div>

        <div className="card">
          <h2>Todos los modelos con esta misma GPU y carga</h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Modelo</th>
                  <th>Parámetros</th>
                  <th>KV/token</th>
                  <th>Pesos</th>
                  <th>¿Cabe? (L0)</th>
                  <th>Contexto máx.</th>
                  <th>Conv. máx.</th>
                </tr>
              </thead>
              <tbody>
                {comparison.map((row) => (
                  <tr key={row.id} className={row.id === model.id ? "selected" : ""}>
                    <td><button className="link" onClick={() => props.onModelId(row.id)}>{row.label}</button></td>
                    <td>{row.r.totalParamsBillion.toFixed(2)} B</td>
                    <td>{(row.r.kvBytesPerToken / 1024).toFixed(0)} KiB</td>
                    <td>{fmtGib(row.r.weightsGib, 1)}</td>
                    <td className={row.r.fits ? "" : "nope"}>{fitLabel(row.r, query.context_length)}</td>
                    <td>{row.r.maxContextAtConcurrency ? fmtTokens(row.r.maxContextAtConcurrency) : "0"}</td>
                    <td>{row.r.maxConcurrencyAtContext}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted small">
            Por qué difieren tanto: la KV cache por token depende de capas x cabeceras KV x head_dim, no del número de
            parámetros. Gemma 3 guarda solo 1024 tokens en 40 de sus 48 capas, y DeepSeek-V2-Lite cachea un latente de
            576 valores por capa en lugar de claves y valores completos.
          </p>
        </div>

        <details className="card">
          <summary>Lo que este cálculo no incluye</summary>
          <p className="muted">
            Activaciones pico durante el prefill, CUDA graphs y workspace de kernels, contexto CUDA, fragmentación y la
            torre de visión de modelos multimodales. Por eso el veredicto es una cota optimista hasta validarlo contra
            el motor (nivel L2). Usa la reserva en los supuestos del motor para descontar lo que midas.
          </p>
        </details>
      </section>
    </div>
  );
}
