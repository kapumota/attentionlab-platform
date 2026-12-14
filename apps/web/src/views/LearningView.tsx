import { useState } from "react";
import { MathFormula } from "../components/MathFormula";
import { labs, type Area, type Lab } from "../labs/curriculum";

function Experiment({ lab }: { lab: Lab }) {
  const [values, setValues] = useState(lab.controls.map(control => control.initial));
  const observation = lab.run(...values);
  return <div className="lab-content stack">
    <section className="card">
      <h2 id="lab-title">{lab.title}</h2>
      <p>{lab.theory}</p>
      <MathFormula equations={lab.formula} />
      <h3>Algoritmo</h3>
      <p>{lab.algorithm}</p>
    </section>
    <section className="card" aria-label="Ejemplo interactivo">
      <h3>Ejemplo interactivo</h3>
      <p className="muted">Cálculo pedagógico determinista en CPU.</p>
      <div className="lab-controls">
        {lab.controls.map((control, i) => <label key={control.label}>
          <span>{control.label} <strong>{values[i]}</strong></span>
          <input aria-label={control.label} type="range" min={control.min} max={control.max}
            step={control.step ?? 1} value={values[i]}
            onChange={e => {
              const value = Number(e.target.value);
              setValues(previous => previous.map((old, j) => i === j ? value : old));
            }} />
        </label>)}
      </div>
      <div className="table-wrap" role="region" aria-label="Tabla de resultados" tabIndex={0}>
        <table><thead><tr>{observation.columns.map(column => <th scope="col" key={column}>{column}</th>)}</tr></thead>
          <tbody>{observation.rows.map((row, i) => <tr key={i}>
            {row.map((cell, j) => <td key={j}>{cell}</td>)}
          </tr>)}</tbody></table>
      </div>
      <p className="observation" role="status">{observation.summary}</p>
    </section>
    <section className="card">
      <h3>Ejemplo manual</h3><p>{lab.manual}</p>
      {lab.manualFormula && <MathFormula equations={lab.manualFormula} label="Ecuaciones del ejemplo manual" />}
      <h3>Código de referencia</h3><pre><code>{lab.code}</code></pre>
      <h3>Ejercicio</h3><p>{lab.exercise}</p>
      <details><summary>Ver solución</summary><p>{lab.answer}</p></details>
      <details>
        <summary>Consultar referencias bibliográficas</summary>
        <ul>{lab.sources.map(([name, url]) => <li key={url}><a href={url}>{name}</a></li>)}</ul>
      </details>
    </section>
  </div>;
}

export function LearningView({ area }: { area: Area }) {
  const collection = labs.filter(lab => lab.area === area);
  const [selected, select] = useState(collection[0].id);
  const current = collection.find(lab => lab.id === selected) ?? collection[0];
  return <div className="lab-grid">
    <nav aria-label="Laboratorios" className="card lab-menu">
      {collection.map(lab => <button type="button" key={lab.id} aria-pressed={lab.id === current.id}
        onClick={() => select(lab.id)}>{lab.title}</button>)}
    </nav>
    <Experiment key={current.id} lab={current} />
  </div>;
}
