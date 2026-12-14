import { useMemo } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";

// Only the static, version-controlled curriculum is rendered here.
export function MathFormula({ equations, label = "Ecuaciones del laboratorio" }: { equations: readonly string[]; label?: string }) {
  const rendered = useMemo(() => equations.map(tex => katex.renderToString(tex, {
    displayMode: true,
    output: "htmlAndMathml",
    throwOnError: true,
    strict: "error",
    trust: false,
  })), [equations]);
  return <section className="math-formula" aria-label={label}>
    {rendered.map((html, i) => <div className="math-equation" key={i}
      dangerouslySetInnerHTML={{ __html: html }} />)}
  </section>;
}
