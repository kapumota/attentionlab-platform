import { lazy, Suspense, useMemo, useState } from "react";
import { CapacityView } from "./views/CapacityView";
import { CacheView } from "./views/CacheView";
import { version } from "../package.json";
import { MethodView } from "./views/MethodView";
import { DEFAULT_QUERY, specFromHfConfig, type CapacityQuery, type ModelSpec } from "./capacity/core";
import { MODELS } from "./capacity/catalog";

import type { Area } from "./labs/curriculum";

const LearningView = lazy(() => import("./views/LearningView").then(module => ({ default: module.LearningView })));
const RealAttentionView = lazy(() => import("./views/RealAttentionView"));

type View = "capacity" | "cache" | "labs" | "real-attention" | "method";

const VIEWS: Array<{ id: View; label: string }> = [
  { id: "capacity", label: "¿Cabe en mi GPU?" },
  { id: "cache", label: "KV cache por capa" },
  { id: "labs", label: "Laboratorios" },
  { id: "real-attention", label: "Atención real" },
  { id: "method", label: "Método y validación" }
];

const AREAS: Array<{ id: Area; label: string }> = [
  { id: "math", label: "Fundamentos matemáticos" },
  { id: "architecture", label: "Arquitecturas de IA" },
  { id: "inference", label: "Ingeniería de inferencia" },
  { id: "research", label: "Investigación y reproducibilidad" }
];

// Modelo por defecto con dimensiones contrastadas contra encabezados de archivos SafeTensors.
export const DEFAULT_MODEL_ID = "qwen2.5-7b";

export interface ModelChoice {
  id: string;
  spec: ModelSpec;
  hfId: string | null;
}

export function App() {
  const [view, setView] = useState<View>("capacity");
  const [area, setArea] = useState<Area>("math");
  const [modelId, setModelId] = useState(DEFAULT_MODEL_ID);
  const [customConfig, setCustomConfig] = useState<string>("");
  const [query, setQuery] = useState<CapacityQuery>({ ...DEFAULT_QUERY, weight_dtype: "int4_g128" });

  const { model, customError } = useMemo((): { model: ModelChoice; customError: string | null } => {
    let error: string | null = null;
    if (modelId === "custom") {
      if (!customConfig.trim()) {
        error = "Pega el contenido de config.json para calcular.";
      } else if (customConfig.length > 200_000) {
        error = "config.json excede 200 000 caracteres.";
      } else {
        try {
          const spec = specFromHfConfig(JSON.parse(customConfig), "config.json propio");
          return { model: { id: "custom", spec, hfId: null }, customError: null };
        } catch (err) {
          error = err instanceof Error ? err.message : String(err);
        }
      }
    }
    const entry = MODELS.find((m) => m.id === modelId) ?? MODELS[0];
    const fallback = modelId === "custom" ? MODELS[0] : entry;
    return {
      model: { id: fallback.id, spec: specFromHfConfig(fallback.config, fallback.label), hfId: fallback.hf_id },
      customError: error
    };
  }, [modelId, customConfig]);

  return (
    <div className="shell">
      <header className="top">
        <div>
          <h1>¿Cabe este modelo en tu GPU?</h1>
          <p className="lead">
            Elige un modelo, una GPU, el contexto y cuántas conversaciones quieres atender a la vez. Attention AI Lab
            te dice si cabe, cuánta memoria se va en pesos y en KV cache, y cuál es el máximo de contexto o de
            conversaciones con un presupuesto analítico (nivel L0) basado en dimensiones del modelo y supuestos de memoria.
          </p>
        </div>
        <nav className="tabs" aria-label="Secciones">
          {VIEWS.map((v) => (
            <button key={v.id} className={view === v.id ? "tab active" : "tab"} aria-pressed={view === v.id} onClick={() => setView(v.id)}>
              {v.label}
            </button>
          ))}
        </nav>
      </header>

      <main>
        {view === "capacity" && (
          <CapacityView
            model={model}
            modelId={modelId}
            onModelId={setModelId}
            customConfig={customConfig}
            onCustomConfig={setCustomConfig}
            customError={customError}
            query={query}
            onQuery={setQuery}
          />
        )}
        {view === "cache" && customError && <section className="card error">{customError} Corrige la configuración en el planificador.</section>}
        {view === "cache" && !customError && <CacheView model={model} query={query} onModelId={setModelId} modelId={modelId} />}
        {view === "labs" && (
          <>
            <p className="muted labs-intro">
              Quince laboratorios con ejemplos calculables a mano: fórmula, algoritmo, código, ejercicio con solución y
              fuentes primarias. Sirven para entender de dónde salen los números del planificador.
            </p>
            <nav className="subnav" aria-label="Áreas de laboratorio">
              {AREAS.map((a) => (
                <button key={a.id} type="button" aria-pressed={area === a.id} onClick={() => setArea(a.id)}>{a.label}</button>
              ))}
            </nav>
            <Suspense fallback={<p role="status">Cargando laboratorios…</p>}>
              <LearningView key={area} area={area} />
            </Suspense>
          </>
        )}
        {view === "real-attention" && <Suspense fallback={<p role="status">Cargando captura de atención…</p>}>
          <RealAttentionView />
        </Suspense>}
        {view === "method" && <MethodView />}
      </main>

      <footer className="foot">
        Attention AI Lab v{version} · Cálculo analítico L0 en el navegador · API en <a href="./docs">/docs</a> ·{" "}
        <a href="https://github.com/kapumota/attentionlab-platform">código</a>
      </footer>
    </div>
  );
}
