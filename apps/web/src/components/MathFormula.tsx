import { useMemo } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";

// Only the static, version-controlled curriculum is rendered here.
export function MathFormula({ equations, label = "Ecuaciones del laboratorio" }: { equations: readonly string[]; label?: string }) {
  const rendered = useMemo(() => equations.map(tex => {
    try {
      return katex.renderToString(tex, {
        displayMode: true,
        output: "htmlAndMathml",
        throwOnError: true,
        strict: "error",
        trust: false,
      });
    } catch (error) {
      if (!(error instanceof katex.ParseError)) throw error;
      return null;
    }
  }), [equations]);
  return <section className="math-formula" aria-label={label}>
    {rendered.map((html, i) => html === null
      ? <div key={i} role="alert">No se pudo mostrar esta ecuación.</div>
      : <div className="math-equation" key={i}
        dangerouslySetInnerHTML={{ __html: html }} />)}
  </section>;
}
