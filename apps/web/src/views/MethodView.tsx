import { MODELS } from "../capacity/catalog";
import { NOT_MODELED } from "../capacity/core";

export function MethodView() {
  return (
    <div className="stack">
      <section className="card">
        <h2>Cómo se calcula</h2>
        <p>Para cada capa se suma lo que guarda por token y se multiplica por los bytes del tipo de dato.</p>
        <ul>
          <li>
            Atención completa (MHA o GQA): <code>2 x kv_heads x head_dim</code> valores por token, para los T tokens.
            Se usa <code>head_dim</code> del config.json cuando existe, porque en Gemma no es hidden_size / heads.
          </li>
          <li>Ventana deslizante: los mismos valores, pero solo para min(T, W) tokens. Gemma 2 alterna capas locales y globales, Gemma 3 usa 5 locales por cada global.</li>
          <li>MLA (DeepSeek-V2/V3): <code>kv_lora_rank + qk_rope_head_dim</code> valores por token, sin factor 2, porque se cachea un único latente comprimido más la clave posicional.</li>
          <li>Bytes por valor: BF16 2, FP8 1, q8_0 34/32 y q4_0 18/32 (incluyen la escala de cada bloque de 32).</li>
          <li>Paginación: supuesto configurable de páginas; no implica asignación física universal.</li>
          <li>Pesos: el conteo lógico se deriva de config.json. INT4/INT8/FP8 son escenarios nominales para las proyecciones. Embeddings, cabezal de salida, normas, biases y router se mantienen en 16 bits. El tamaño asignado por el motor depende del formato, el padding y sus buffers.</li>
          <li>Unidades: GiB (2^30 bytes). Convierte explícitamente los MiB de logs y herramientas antes de comparar.</li>
        </ul>
      </section>

      <section className="card">
        <h2>Niveles de validación</h2>
        <div className="table-wrap" role="region" aria-label="Niveles de validación" tabIndex={0}><table>
          <thead>
            <tr>
              <th>Nivel</th>
              <th>Qué significa</th>
              <th>Estado en esta versión</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>L0</td><td>Estimación analítica bajo supuestos</td><td>Pruebas de regresión y paridad; catálogo pendiente de verificación integral</td></tr>
            <tr><td>L1</td><td>Bytes de tensores materializados en PyTorch</td><td>Hecho solo para el modelo lógico del artículo</td></tr>
            <tr><td>L2</td><td>Lo que reporta el motor (vLLM, llama.cpp)</td><td>Comparadores de páginas y grupos para layouts identificables</td></tr>
            <tr><td>L3</td><td>Memoria medida en GPU con NVML</td><td>Captura implementada, medición GPU pendiente</td></tr>
          </tbody>
        </table></div>
      </section>

      <section className="card">
        <h2>Lo que no se modela</h2>
        <ul>
          {NOT_MODELED.map((x) => (
            <li key={x}>{x}</li>
          ))}
        </ul>
        <p className="muted">Estos términos no se estiman con constantes inventadas. Se declaran y se miden en L2/L3.</p>
      </section>

      <section className="card">
        <h2>Fuentes de los modelos</h2>
        <ul className="sources">
          {MODELS.map((m) => (
            <li key={m.id}>
              <a href={m.provenance?.source ?? `https://huggingface.co/${m.hf_id}`}>{m.hf_id}</a>
              {m.provenance?.status === "VERIFIED_SHAPES" ? " · dimensiones verificadas" : " · checkpoint pendiente"}
              {m.published_params_billion ? ` · ${m.published_params_billion} B publicados` : ""}
            </li>
          ))}
        </ul>
        <p className="muted">
          El estimador lógico del artículo (GB decimales, MHA/GQA/SWA/latente idealizado) sigue disponible en{" "}
          <code>/api/llm/estimate</code> y se reproduce con <code>scripts/reproduce-paper-portable.sh</code>.
        </p>
      </section>
    </div>
  );
}
