// Funciones puras sobre una fila de atención capturada. Sin dependencias para
// poder probarlas con node --experimental-strip-types.

export type Matrix = number[][];

/** Texto legible de una pieza BPE de Qwen: Ġ = espacio inicial, Ċ = salto de línea. */
export function displayPiece(piece: string): { text: string; wordStart: boolean } {
  const wordStart = piece.startsWith("Ġ");
  const text = piece.replace(/^Ġ/, "").replace(/Ċ/g, "↵").replace(/Ġ/g, " ");
  return { text: text === "" ? "␣" : text, wordStart };
}

/** Une piezas BPE en palabras para mostrar la frase tal como se escribe. */
export function sentenceFromPieces(pieces: string[]): string {
  return pieces.map((p) => p.replace(/Ġ/g, " ").replace(/Ċ/g, "\n")).join("").trim();
}

/** Promedio de las filas de varias cabeceras. Cada fila sigue sumando 1. */
export function averageHeads(heads: Matrix[]): Matrix {
  const n = heads[0].length;
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => heads.reduce((s, m) => s + m[i][j], 0) / heads.length)
  );
}

export interface RowSummary {
  /** Clave con mayor probabilidad (puede ser el primer token o el propio). */
  top: number;
  /** Clave con mayor probabilidad sin contar la posición 0 ni la propia; null si no hay otra. */
  topContent: number | null;
  /** Probabilidad asignada a la posición 0. */
  sinkMass: number;
  /** Masa de atención en claves fuera de una ventana causal de tamaño W (posiciones j <= i - W). */
  outsideWindow: number;
  /** Primera posición visible con ventana W. */
  windowStart: number;
}

export function summarizeRow(row: number[], query: number, window: number): RowSummary {
  const visible = row.slice(0, query + 1);
  let top = 0;
  visible.forEach((p, j) => { if (p > visible[top]) top = j; });
  let topContent: number | null = null;
  for (let j = 1; j < query; j++) {
    if (topContent === null || visible[j] > visible[topContent]) topContent = j;
  }
  const windowStart = Math.max(0, query - window + 1);
  const outsideWindow = visible.slice(0, windowStart).reduce((s, p) => s + p, 0);
  return { top, topContent, sinkMass: visible[0], outsideWindow, windowStart };
}

export const pct = (p: number) => `${(100 * p).toFixed(p >= 0.1 ? 0 : 1)} %`;
