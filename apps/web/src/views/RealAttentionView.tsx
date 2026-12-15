import { useEffect, useMemo, useState } from "react";
import type captureSchema from "../data/real-attention.json";
import captureUrl from "../data/real-attention.json?url";
import { averageHeads, displayPiece, pct, sentenceFromPieces, summarizeRow, type Matrix } from "../attention/analysis";

type Capture = typeof captureSchema;
const indices = (count: number) => Array.from({ length: count }, (_, i) => i);
const SINK_PAPER = "https://arxiv.org/abs/2309.17453";

export default function RealAttentionView() {
  const [capture, setCapture] = useState<Capture | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    async function loadCapture() {
      try {
        const response = await fetch(captureUrl, { signal: controller.signal });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data: Capture = await response.json();
        if (data.schema !== 1 || !data.examples?.length) throw new Error("Captura incompatible");
        setCapture(data);
      } catch {
        if (!controller.signal.aborted) setError(true);
      }
    }
    void loadCapture();
    return () => controller.abort();
  }, []);
  if (error) return <p role="alert">No se pudo cargar la captura. Vuelve a abrir la pestaña para reintentar.</p>;
  if (!capture) return <p role="status">Cargando las matrices de atención…</p>;
  return <AttentionExplorer capture={capture} />;
}

function AttentionExplorer({ capture }: { capture: Capture }) {
  const examples = capture.examples;
  const [exampleIndex, setExample] = useState(0);
  const [layer, setLayer] = useState(11);
  const [head, setHead] = useState(-1); // -1 = promedio de cabeceras
  const example = examples[exampleIndex];
  const n = example.tokens.length;
  const [query, setQuery] = useState(n - 1);
  const [window, setWindow] = useState(n);

  const pieces = example.tokens.map((t) => displayPiece(t.piece));
  const matrix: Matrix = useMemo(
    () => (head < 0 ? averageHeads(example.layers[layer] as Matrix[]) : (example.layers[layer][head] as Matrix)),
    [example, layer, head]
  );
  const q = Math.min(query, n - 1);
  const w = Math.min(window, n);
  const row = matrix[q];
  const s = summarizeRow(row, q, w);
  const label = (j: number) => `«${pieces[j].text}»`;

  const changeExample = (i: number) => {
    const len = examples[i].tokens.length;
    setExample(i);
    setQuery(len - 1);
    setWindow(len);
  };

  return <div className="stack">
    <section className="card" aria-label="Captura de atención de Qwen">
      <h2>¿A qué token mira el modelo?</h2>
      <p>
        Pesos de atención reales de Qwen2.5 0.5B Instruct sobre dos frases, capturados en CPU con el checkpoint fijado.
        Elige un token de la frase y verás cómo reparte su atención entre los tokens anteriores. El modelo solo puede
        mirar hacia atrás (atención causal).
      </p>
      <div className="attention-controls">
        <label>Frase
          <select aria-label="Secuencia" value={exampleIndex} onChange={(e) => changeExample(Number(e.target.value))}>
            {examples.map(({ prompt }, i) => <option key={prompt} value={i}>{prompt}</option>)}
          </select>
        </label>
        <label>Capa (1 a 24)
          <select aria-label="Capa" value={layer} onChange={(e) => setLayer(Number(e.target.value))}>
            {indices(example.layers.length).map((i) => <option key={i} value={i}>{i + 1}</option>)}
          </select>
        </label>
        <label>Cabecera
          <select aria-label="Cabecera de consulta" value={head} onChange={(e) => setHead(Number(e.target.value))}>
            <option value={-1}>Promedio de las 14 cabeceras</option>
            {indices(example.layers[layer].length).map((i) => <option key={i} value={i}>{i + 1}</option>)}
          </select>
        </label>
      </div>

      <p className="muted small">Toca un token para analizarlo:</p>
      <div className="token-strip" role="group" aria-label="Tokens de la frase">
        {pieces.map((p, i) => (
          <button key={i} type="button" aria-pressed={i === q}
            className={`token ${p.wordStart ? "word-start" : ""}`}
            title={`Token ${i + 1} · ID ${example.tokens[i].id}`} onClick={() => setQuery(i)}>
            {p.text}
          </button>
        ))}
      </div>
      <p className="muted small">
        Frase: «{sentenceFromPieces(example.tokens.map((t) => t.piece))}». El tokenizador parte algunas palabras en
        varios tokens; los que empiezan palabra llevan más separación.
      </p>
    </section>

    <section className="card" aria-label="Análisis del token">
      <p className="verdict-text" role="status">
        {q === 0
          ? `${label(0)} es el primer token: solo puede mirarse a sí mismo.`
          : `${label(q)} mira sobre todo a ${label(s.top)} (${pct(row[s.top])}).`}
        {s.topContent !== null && s.topContent !== s.top &&
          ` Sin contar el primer token ni a sí mismo, el que más pesa es ${label(s.topContent)} (${pct(row[s.topContent])}).`}
      </p>
      <ol className="attn-bars" aria-label="Distribución de atención del token">
        {indices(q + 1).map((j) => (
          <li key={j} className={j < s.windowStart ? "outside" : ""}>
            <span className="attn-key">{j + 1}. {pieces[j].text}{j === q ? " (sí mismo)" : ""}</span>
            <span className="attn-track"><span className="attn-fill" style={{ width: `${100 * row[j]}%` }} /></span>
            <span className="attn-val">{pct(row[j])}</span>
          </li>
        ))}
      </ol>
      {q > 0 && s.sinkMass >= 0.3 && (
        <p className="muted small">
          El primer token recibe el {pct(s.sinkMass)}. Es un patrón conocido como <a href={SINK_PAPER}>attention sink</a>:
          muchas cabeceras lo usan como depósito de la atención que no necesitan. No significa que el modelo esté
          «pensando» en esa palabra.
        </p>
      )}
    </section>

    <section className="card" aria-label="Efecto de una ventana deslizante">
      <h3>¿Qué se perdería con una ventana deslizante?</h3>
      <label className="window-control">
        Ventana W = {w} {w >= n ? "(sin ventana)" : "tokens"}
        <input type="range" aria-label="Ventana deslizante" min={1} max={n} value={w}
          onChange={(e) => setWindow(Number(e.target.value))} />
      </label>
      <p role="status">
        {s.windowStart === 0
          ? `Con W = ${w}, ${label(q)} todavía ve todos sus tokens anteriores.`
          : `Con W = ${w}, ${label(q)} solo vería desde el token ${s.windowStart + 1}. En esta captura, el ${pct(s.outsideWindow)} de su atención iba a tokens que quedarían fuera` +
            (s.sinkMass >= 0.3 ? `; sin contar el primer token (que algunos sistemas conservan aparte como sink), sería el ${pct(Math.max(0, s.outsideWindow - s.sinkMass))}.` : ".")}
      </p>
      <p className="muted small">
        Es la atención de este forward que caería fuera de la ventana. Un modelo entrenado con ventana redistribuiría
        su atención de otra forma, así que no es una predicción de calidad. Lo que sí es exacto: con ventana, la KV
        cache de esa capa guarda W tokens en vez de toda la frase.
      </p>
    </section>

    <details className="card">
      <summary>Ver la matriz completa</summary>
      <div className="table-wrap" role="region" aria-label="Mapa de probabilidades de atención" tabIndex={0}>
        <table className="attention-map">
          <caption>Secuencia {exampleIndex + 1}, capa {layer + 1}, {head < 0 ? "promedio de cabeceras" : `cabecera ${head + 1}`}</caption>
          <thead><tr><th scope="col">Consulta / clave</th>
            {pieces.map((p, i) => <th scope="col" key={i} title={`ID ${example.tokens[i].id}`}>{i + 1}. {p.text}</th>)}
          </tr></thead>
          <tbody>{matrix.map((r, i) => <tr key={i}>
            <th scope="row">{i + 1}. {pieces[i].text}</th>
            {r.map((p, j) => <td key={j} title={`Consulta ${i + 1}, clave ${j + 1}: ${p.toPrecision(8)}`}
              style={{ backgroundColor: `rgba(29, 155, 119, ${p * .52})` }}>{p.toFixed(4)}</td>)}
          </tr>)}</tbody>
        </table>
      </div>
    </details>

    <details className="card">
      <summary>Procedencia de la captura</summary>
      <p>
        {capture.model} · revisión {capture.revision.slice(0, 12)} · Apache-2.0 · Transformers {capture.runtime.transformers} ·
        PyTorch {capture.runtime.torch} · FP32, atención eager, CPU. Las filas suman 1 y las posiciones futuras valen 0.
        Los pesos de atención describen esta cabecera en este forward; no son una explicación causal de la salida.
      </p>
      <ul>
        <li><a href={`https://huggingface.co/${capture.model}/tree/${capture.revision}`}>Checkpoint fijado</a></li>
        <li><a href="https://github.com/kapumota/attentionlab-platform/tree/main/validation/attention">Protocolo de captura</a></li>
      </ul>
    </details>
  </div>;
}
