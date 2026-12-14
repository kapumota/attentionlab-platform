export type Area = "math" | "architecture" | "inference" | "research";
type Control = { label: string; min: number; max: number; initial: number; step?: number };
type Result = { columns: string[]; rows: (string | number)[][]; summary: string };
export type Lab = {
  id: string; area: Area; title: string; theory: string; formula: string[]; algorithm: string;
  code: string; manual: string; manualFormula?: string[]; controls: Control[]; run: (...inputs: number[]) => Result;
  exercise: string; answer: string; sources: [string, string][];
};

const transformer: [string, string] = ["Vaswani et al. - Attention Is All You Need", "https://arxiv.org/abs/1706.03762"];
const fmt = (x: number) => Number(x.toFixed(6));
const dot = (a: number[], b: number[]) => a.reduce((sum, x, i) => sum + x * b[i], 0);
export function softmax(xs: number[]): number[] {
  const max = Math.max(...xs);
  const exp = xs.map(x => Math.exp(x - max));
  const sum = exp.reduce((a, b) => a + b, 0);
  return exp.map(x => x / sum);
}
const ctl = (label: string, min: number, max: number, initial: number, step = 1): Control =>
  ({ label, min, max, initial, step });
const result = (columns: string[], rows: Result["rows"], summary: string): Result => ({ columns, rows, summary });

export const labs: Lab[] = [
  {
    id: "softmax", area: "math", title: "Vectores, matrices y softmax",
    theory: "Un producto matriz-vector proyecta la entrada sobre las filas de la matriz. Softmax convierte los puntajes en una distribución y preserva su orden. Restar el máximo conserva la distribución y limita cada exponente superiormente por cero. A tiene r filas y n columnas; c es el desplazamiento común del control interactivo.",
    formula: [
      String.raw`A\in\mathbb R^{r\times n},\quad x\in\mathbb R^n`,
      String.raw`z_i=\sum_{j=1}^{n}A_{ij}x_j+c`,
      String.raw`m=\max_{1\leq k\leq r}z_k`,
      String.raw`p_i=\frac{\exp(z_i-m)}{\sum_{k=1}^{r}\exp(z_k-m)}`,
      String.raw`\sum_{i=1}^{r}p_i=1,\qquad p_i\geq 0`,
    ],
    algorithm: "Forma un producto escalar por fila y agrega el desplazamiento común c. Resta el mayor puntaje antes de exponenciar. Normaliza por la suma de los exponentes.",
    code: "z = [sum(a*b for a,b in zip(row,x)) + c for row in A]\nm = max(z)\ne = [exp(v-m) for v in z]\np = [v/sum(e) for v in e]",
    manual: "Sin desplazamiento común, el producto matriz-vector y las probabilidades se calculan así:",
    manualFormula: [
      String.raw`c=0,\quad A=\begin{pmatrix}1&0\\1&1\\0&1\end{pmatrix},\quad x=\begin{pmatrix}1\\0\end{pmatrix}`,
      String.raw`z=Ax=\begin{pmatrix}1\\1\\0\end{pmatrix},\quad m=1`,
      String.raw`\exp(z-m\mathbf{1})=\begin{pmatrix}1\\1\\e^{-1}\end{pmatrix}`,
      String.raw`p=\frac{1}{2+e^{-1}}\begin{pmatrix}1\\1\\e^{-1}\end{pmatrix}`,
    ],
    controls: [ctl("Primera coordenada", -4, 4, 1), ctl("Segunda coordenada", -4, 4, 0), ctl("Desplazamiento común", 0, 1000, 0, 100)],
    run: (x, y, offset) => {
      const z = [x, x+y, y].map(v => v + offset);
      const p = softmax(z);
      return result(["Fila de A", "Puntaje", "Probabilidad"], z.map((v, i) => [i+1,v,fmt(p[i])]),
        `Suma con precisión interna: ${fmt(p.reduce((a,b) => a+b, 0))}.`);
    },
    exercise: "Lleva el desplazamiento a 1000. ¿Qué se conserva y qué fallaría si aplicas exp directamente?",
    answer: "Las probabilidades se conservan. exp(1000) desborda en binary64, mientras que exp(z−max(z)) siempre es ≤ 1.",
    sources: [["Blanchard, Higham y Higham - Log-sum-exp and softmax", "https://doi.org/10.1093/imanum/draa038"]]
  },
  {
    id: "attention", area: "math", title: "Self-attention y cross-attention",
    theory: "Self-attention proyecta Q, K y V desde la misma secuencia. En cross-attention, Q proviene del destino y K,V de la fuente. La matriz de atención puede ser rectangular. Usamos proyecciones identidad en el ejemplo.",
    formula: [
      String.raw`A=\operatorname{softmax}_{\text{filas}}\!\left(\frac{QK^{\mathsf T}}{\sqrt{d_k}}+M\right)`,
      String.raw`Y=AV`,
    ],
    algorithm: "Elige la consulta. Multiplica por cada clave de la fuente y escala por √dₖ. En self-attention causal descarta las claves futuras. Promedia los valores con los pesos obtenidos.",
    code: "visible = [j for j in range(len(K)) if cross or j <= i]\nz = [dot(Q[i], K[j]) / sqrt(d_k) for j in visible]\np = softmax(z)\ny = [sum(w * V[j][d] for w,j in zip(p,visible)) for d in range(d_v)]",
    manual: "La primera consulta self es (1,0). Solo ve el primer token y produce V₀=(1,0). En cross ve tres claves y los puntajes son [1/√2,−1/√2,0].",
    controls: [ctl("Tipo (0 self causal, 1 cross)",0,1,0),ctl("Índice de consulta",0,1,0)],
    run: (cross, i) => {
      const q = [[1,0],[0,1]][i];
      const source = cross ? [[1,1],[-1,1],[0,2]] : [[1,0],[0,1]];
      const visible = cross ? source : source.slice(0,i+1);
      const scores = visible.map(k => dot(q,k)/Math.sqrt(2));
      const p = softmax(scores);
      const y = q.map((_, d) => fmt(visible.reduce((s,v,j) => s+p[j]*v[d],0)));
      return result(["Clave/valor", "Puntaje", "Probabilidad"], source.map((v,j) =>
        [v.join(", "), j<visible.length ? fmt(scores[j]) : "−∞", fmt(p[j] ?? 0)]),
        `Q = (${q.join(", ")}) · Y = (${y.join(", ")})`);
    },
    exercise: "En cross, selecciona Q=(0,1). ¿Qué dos claves producen la misma probabilidad?",
    answer: "Las dos primeras tienen segunda coordenada 1. La tercera tiene segunda coordenada 2 y recibe mayor peso.",
    sources: [transformer]
  },
  {
    id:"heads", area:"architecture", title:"MHA, MQA, GQA, SWA y MLA",
    theory:"MHA asigna K,V a cada cabecera de consulta (query head). MQA usa un solo par y GQA comparte por grupos. SWA restringe posiciones visibles. MLA almacena un latente KV y una clave posicional cuando el motor implementa ese layout.",
    formula: [
      String.raw`\mathrm{GQA}:\quad 2H_{\mathrm{KV}}d_hT`,
      String.raw`\mathrm{SWA}:\quad 2H_{\mathrm{KV}}d_h\min(T,W)`,
      String.raw`\mathrm{MLA}:\quad (r_{\mathrm{KV}}+d_r)T`,
    ],
    algorithm:"Fija ocho cabeceras Q y dimensión 16. Selecciona 1, 2, 4 u 8 cabeceras KV y compara almacenamiento lógico por capa con ventana y latente.",
    code:"h_kv = 2**group_power\ngqa = 2*h_kv*16*T\nswa = 2*h_kv*16*min(T, W)\nmla = (32+8)*T",
    manual:"Para T=8, Hₖᵥ=2 y W=4 se obtienen 512 valores GQA, 256 con SWA y 320 con el layout latente ilustrado.",
    controls:[ctl("Log₂ de las cabeceras KV",0,3,1),ctl("Tokens T",1,32,8),ctl("Ventana W",1,16,4)],
    run:(power,t,w) => {
      const h = 2**power;
      return result(["Layout","Tokens retenidos","Valores"], [
        ["MHA",t,256*t],[h===1?"MQA":h===8?"MHA seleccionada":"GQA",t,32*h*t],
        ["Ventana causal",Math.min(t,w),32*h*Math.min(t,w)],["MLA latente",t,40*t]],
      `Cada cabecera KV seleccionada atiende ${8/h} cabeceras Q. BF16 ocupa 2 bytes por valor lógico.`);
    },
    exercise:"Si T < W, ¿qué relación hay entre GQA global y el almacenamiento SWA?",
    answer:"Ambos retienen T posiciones y utilizan la misma cantidad de valores en este ejemplo.",
    sources:[transformer,["Shazeer - Multi-Query Attention","https://arxiv.org/abs/1911.02150"],["Ainslie et al. - GQA","https://arxiv.org/abs/2305.13245"],["Jiang et al. - Mistral 7B","https://arxiv.org/abs/2310.06825"],["DeepSeek-V2 - MLA","https://arxiv.org/abs/2405.04434"]]
  },
  {
    id:"rope",area:"math",title:"RoPE y posición relativa",
    theory:"Una codificación sinusoidal puede sumarse al embedding. RoPE aplica rotaciones dependientes de posición a pares de Q y K, con frecuencias distintas según la pareja. La rotación preserva la norma.",
    formula: [
      String.raw`R(\alpha)=\begin{pmatrix}\cos\alpha&-\sin\alpha\\\sin\alpha&\cos\alpha\end{pmatrix}`,
      String.raw`\begin{aligned}(R(m\theta)q)^{\mathsf T}R(n\theta)k\\&=q^{\mathsf T}R((n-m)\theta)k\end{aligned}`,
    ],
    algorithm:"Rota q=(1,0) y k=(0,1) a razón de 30° por posición. Evalúa el producto escalar tanto directamente como usando el desplazamiento.",
    code:"def rotate(x,y,a):\n    return (x*cos(a)-y*sin(a), x*sin(a)+y*cos(a))\ndirect = dot(rotate(1,0,m*theta), rotate(0,1,n*theta))\nrelative = dot((1,0), rotate(0,1,(n-m)*theta))",
    manual:"Para m=0, n=1, K rotada es (−1/2,√3/2), así que el producto escalar es −1/2.",
    controls:[ctl("Posición Q",0,12,0),ctl("Posición K",0,12,1)],
    run:(m,n) => {
      const a=m*Math.PI/6,b=n*Math.PI/6;
      const q=[Math.cos(a),Math.sin(a)], k=[-Math.sin(b),Math.cos(b)];
      return result(["Vector","Primera coordenada","Segunda coordenada"],[["Q rotada",...q.map(fmt)],["K rotada",...k.map(fmt)]],
        `Producto directo: ${fmt(dot(q,k))} · producto relativo: ${fmt(-Math.sin(b-a))}`);
    },
    exercise:"Suma dos a ambas posiciones. ¿Cómo cambian el producto y los vectores?",
    answer:"Los vectores rotan 60°, pero el producto se conserva porque n−m es constante.",
    sources:[transformer,["Su et al. - RoFormer","https://arxiv.org/abs/2104.09864"]]
  },
  {
    id:"transformer",area:"architecture",title:"Transformer, normalización y feed-forward",
    theory:"Un bloque pre-norm aplica una transformación a una entrada normalizada y añade el residual. LayerNorm centra y escala. RMSNorm escala por la raíz de la media cuadrática. Aquí aislamos el subbloque FFN con una ReLU y pesos identidad.",
    formula: [
      String.raw`\operatorname{LN}(x)=\frac{x-\mu}{\sqrt{\sigma^2+\varepsilon}}`,
      String.raw`\operatorname{RMSNorm}(x)=\frac{x}{\sqrt{\operatorname{mean}(x^2)+\varepsilon}}`,
      String.raw`y=x+W_2\operatorname{ReLU}\bigl(W_1\operatorname{norm}(x)\bigr)`,
    ],
    algorithm:"Normaliza el vector (x₁,2), aplica ReLU por coordenada y suma el resultado al vector original. Usa ε=10⁻⁵.",
    code:"mu = mean(x) if layer_norm else 0\nc = [v-mu for v in x]\nd = sqrt(mean([v*v for v in c])+1e-5)\nz = [v/d for v in c]\ny = [v+max(0,w) for v,w in zip(x,z)]",
    manual:"Con x=(0,2), LayerNorm centra a (−1,1). ReLU aproxima (0,1), y el residual da aproximadamente (0,3).",
    controls:[ctl("Primera coordenada", -4,4,0),ctl("Normalización (0 LayerNorm, 1 RMSNorm)",0,1,0)],
    run:(a,rms) => {
      const x=[a,2], mu=rms ? 0 : (a+2)/2;
      const c=x.map(v=>v-mu), d=Math.sqrt(dot(c,c)/2+1e-5);
      const z=c.map(v=>v/d);
      return result(["Coordenada","Entrada","Normalizada","FFN","Residual"],x.map((v,i)=>[i+1,v,fmt(z[i]),fmt(Math.max(0,z[i])),fmt(v+Math.max(0,z[i]))]),
        `Denominador = ${fmt(d)}.`);
    },
    exercise:"Configura ambas coordenadas en 2. Compara LayerNorm y RMSNorm.",
    answer:"LayerNorm centra ambas en cero. RMSNorm aproxima (1,1), por lo que el FFN agrega aproximadamente 1 a cada coordenada.",
    sources:[transformer,["Ba et al. - Layer Normalization","https://arxiv.org/abs/1607.06450"],["Zhang y Sennrich - RMSNorm","https://arxiv.org/abs/1910.07467"]]
  },
  {
    id:"moe",area:"architecture",title:"Mixture of Experts",
    theory:"Un router puntúa expertos. Top-k selecciona un subconjunto y combina sus salidas. El cómputo por entrada depende de los expertos activados, mientras que almacenar los parámetros requiere contabilizar todos los expertos residentes.",
    formula: [
      String.raw`S=\operatorname{TopK}(g(x),k)`,
      String.raw`y=\sum_{i\in S}\frac{\exp(g_i(x))}{\sum_{j\in S}\exp(g_j(x))}E_i(x)`,
    ],
    algorithm:"Ordena los puntajes [x,0,−x] con desempate por índice. Aplica softmax sobre los seleccionados. Combina Eᵢ(x)=(i+1)x.",
    code:"ids = sorted(range(3), key=lambda i: (-scores[i],i))[:k]\np = softmax([scores[i] for i in ids])\ny = sum(w*(i+1)*x for w,i in zip(p,ids))",
    manual:"Con x=2 y k=1, se activa el experto 0 y la salida es 2. Con k=2, se añade E₁(2)=4 con peso 1/(1+e²).",
    controls:[ctl("Entrada x",-3,3,2),ctl("Expertos activos k",1,3,1)],
    run:(x,k) => {
      const g=[x,0,-x];
      const ids=[0,1,2].sort((a,b)=>g[b]-g[a] || a-b).slice(0,k);
      const p=softmax(ids.map(i=>g[i]));
      const y=ids.reduce((sum,i,j)=>sum+p[j]*(i+1)*x,0);
      return result(["Experto","Puntaje","Peso aplicado","Eᵢ(x)"],g.map((s,i)=>[i,s,fmt(p[ids.indexOf(i)]??0),(i+1)*x]),
        `Salida = ${fmt(y)} · ${k} de 3 expertos activos.`);
    },
    exercise:"Con k=1, cambia x de 2 a −2. Identifica el experto elegido y la salida.",
    answer:"El puntaje máximo pasa del experto 0 al 2. La salida es 3(−2)=−6.",
    sources:[["Shazeer et al. - Sparsely-Gated Mixture-of-Experts","https://arxiv.org/abs/1701.06538"]]
  },
  {
    id:"tokens",area:"architecture",title:"Tokenización y generación autorregresiva",
    theory:"BPE aplica fusiones aprendidas a símbolos adyacentes. Un decodificador autorregresivo condiciona el siguiente token a todo el prefijo. Aquí se usan dos reglas BPE y una tabla explícita de transiciones didácticas.",
    formula: [
      String.raw`P(t_1,\ldots,t_n)=\prod_{i=1}^{n}P(t_i\mid t_1,\ldots,t_{i-1})`,
    ],
    algorithm:"Si se habilitan fusiones, aplica a+b→ab y luego ab+a→aba. Genera hasta N pasos con la transición greedy ab→a, a→b, b→ab, aba→b.",
    code:"tokens = list('aba')\nfor pair in rules[:merges]:\n    tokens = merge_adjacent(tokens, pair)\nfor _ in range(steps):\n    tokens.append(next_token[tokens[-1]])",
    manual:"Con una fusión, aba → [ab,a]. La tabla greedy genera b y luego ab. El prefijo pasa a [ab,a,b,ab].",
    controls:[ctl("Fusiones BPE",0,2,1),ctl("Pasos de generación",1,6,2)],
    run:(merges,steps)=>{
      const tokens = merges === 0 ? ["a","b","a"] : merges === 1 ? ["ab","a"] : ["aba"];
      const transition: Record<string,string> = {ab:"a",a:"b",b:"ab",aba:"b"};
      const rows = [["Prompt", tokens.join(" · ")]];
      for(let i=1;i<=steps;i++){
        tokens.push(transition[tokens[tokens.length-1]]);
        rows.push([`Paso ${i}`,tokens.join(" · ")]);
      }
      return result(["Etapa","Prefijo"],rows,`Total: ${tokens.length} tokens.`);
    },
    exercise:"Aumenta las fusiones de 1 a 2. ¿Cambia la longitud del prompt? ¿Se conserva el primer token generado?",
    answer:"El prompt pasa de dos tokens a uno. En esta tabla ambos prompts generan b en el primer paso, por transiciones explícitas.",
    sources:[["Sennrich et al. - Subword Units","https://aclanthology.org/P16-1162/"],transformer]
  },
  {
    id:"prefill",area:"inference",title:"Prefill, decode y KV cache",
    theory:"Para generar el primer token se evalúa el prompt. Cada paso decode siguiente consume el token previamente generado y reutiliza claves y valores históricos. Una página parcialmente usada puede ocupar toda su capacidad nominal.",
    formula: [
      String.raw`C_{\mathrm{prefill}}=\sum_{i=1}^{T}i=\frac{T(T+1)}{2}`,
      String.raw`P(t)=\left\lceil\frac{t}{B}\right\rceil`,
    ],
    algorithm:"Cuenta pares causales del prompt. Por cada forward de decode añade una posición a la caché. Muestra los pares evaluados en ese forward y el espacio paginado.",
    code:"t = T\nrows = [(t, T*(T+1)//2, ceil(t/B))]\nfor _ in range(decode_steps):\n    t += 1\n    rows.append((t, t, ceil(t/B)))",
    manual:"Con T=3 y B=4, prefill evalúa 6 pares. El primer decode ve 4 posiciones y cabe en la misma página. El segundo necesita 2 páginas.",
    controls:[ctl("Tokens del prompt",1,16,3),ctl("Forwards de decode",1,8,2),ctl("Tokens por página",1,8,4)],
    run:(t,n,b) => {
      const rows: Result["rows"]=[["Prefill",t,t*(t+1)/2,Math.ceil(t/b)]];
      for(let d=1; d<=n; d++) rows.push([`Decode ${d}`,t+d,t+d,Math.ceil((t+d)/b)]);
      return result(["Forward","Posiciones KV","Pares por cabecera","Páginas"],rows,
        `Slots libres al final: ${Math.ceil((t+n)/b)*b-t-n}.`);
    },
    exercise:"Usa T=4 y B=4. ¿Por qué el primer decode asigna otra página?",
    answer:"La caché pasa de cuatro a cinco slots activos. Con páginas de cuatro, ⌈5/4⌉=2.",
    sources:[["Kwon et al. - PagedAttention","https://arxiv.org/abs/2309.06180"],transformer]
  },
  {
    id:"quantization",area:"inference",title:"Cuantización simétrica",
    theory:"Con una escala por grupo, se aproxima un tensor real mediante enteros. El error depende de la escala y del dato. El almacenamiento del ejemplo incluye dos bytes por escala y redondeo de bits a bytes, con un único grupo.",
    formula: [
      String.raw`q_{\max}=2^{b-1}-1,\qquad s=\frac{\max_i|x_i|}{q_{\max}}`,
      String.raw`q_i=\operatorname{round}\!\left(\frac{x_i}{s}\right),\qquad \hat{x}_i=sq_i`,
    ],
    algorithm:"Cuantiza cuatro valores con la misma escala. Aplica redondeo al entero más cercano, con empates alejándose de cero. Reconstruye y mide el error medio absoluto.",
    code:"s = max(map(abs,x))/(2**(bits-1)-1)\nq = [copysign(floor(abs(v/s)+0.5),v) for v in x]\ny = [s*v for v in q]\nbytes_ = ceil(len(x)*bits/8)+2",
    manual:"Con [−3,−1,0,2], b=3 y s=1 se reconstruyen exactamente los cuatro valores. Los 12 bits ocupan dos bytes, más dos de escala.",
    controls:[ctl("Bits por valor",2,8,3),ctl("Segundo valor",-3,3,-1,0.25)],
    run:(bits,v) => {
      const xs=[-3,v,0,2], s=3/(2**(bits-1)-1);
      const rows=xs.map(x=>{
        const q=Math.sign(x)*Math.floor(Math.abs(x/s)+0.5);
        return [x,q,fmt(q*s),fmt(Math.abs(q*s-x))];
      });
      const mae=xs.reduce((sum,x,i)=>sum+Math.abs(Number(rows[i][1])*s-x),0)/xs.length;
      return result(["Original","Entero","Reconstruido","Error absoluto"],rows,
        `Escala = ${fmt(s)} · Error medio = ${fmt(mae)} · ${Math.ceil(xs.length*bits/8)+2} bytes nominales.`);
    },
    exercise:"Con 2 bits, explica por qué −1 se representa como 0 y 2 como 3.",
    answer:"La única magnitud distinta de cero es 3. −1 queda más cerca de 0 y 2 más cerca de 3.",
    sources:[["Jacob et al. - Integer-Arithmetic-Only Inference","https://arxiv.org/abs/1712.05877"],["Frantar et al. - GPTQ","https://arxiv.org/abs/2210.17323"]]
  },
  {
    id:"flash",area:"inference",title:"FlashAttention y jerarquía de memoria",
    theory:"La atención estándar puede materializar una matriz T×T en memoria global. FlashAttention procesa bloques con reutilización en memoria rápida y softmax en línea. Los cambios en el máximo requieren reescalar tanto el acumulador como el denominador.",
    formula: [
      String.raw`m^{\prime}=\max\left(m,\max_{j\in J}z_j\right)`,
      String.raw`\ell^{\prime}=e^{m-m^{\prime}}\ell+\sum_{j\in J}e^{z_j-m^{\prime}}`,
      String.raw`u^{\prime}=e^{m-m^{\prime}}u+\sum_{j\in J}e^{z_j-m^{\prime}}v_j`,
      String.raw`y=\frac{u}{\ell}`,
    ],
    algorithm:"Recorre z=[0,1,4,2] y V=[1,3,2,−1] por teselas. Sea J el conjunto de índices de la tesela actual. Guarda m, ℓ y u tras cada tesela y compara con softmax denso.",
    code:"m,l,u = -inf,0,0\nfor z,v in tiles:\n    new = max(m,max(z))\n    a = exp(m-new)\n    e = [exp(t-new) for t in z]\n    m,l,u = new,a*l+sum(e),a*u+dot(e,v)\ny = u/l",
    manual:"Con dos puntajes por tesela, se calculan el máximo, el normalizador y el acumulador. Al incorporar la segunda tesela, se reescalan los estados anteriores antes de sumar las nuevas contribuciones.",
    manualFormula:[
      String.raw`m_1=1,\quad \ell_1=1+e^{-1},\quad u_1=3+e^{-1}`,
      String.raw`m_2=4,\quad a=e^{1-4}=e^{-3}`,
      String.raw`\ell_2=a\ell_1+1+e^{-2}`,
      String.raw`u_2=au_1+2-e^{-2},\quad y=\frac{u_2}{\ell_2}`,
    ],
    controls:[ctl("Puntajes por tesela",1,4,2)],
    run:(tile)=>{
      const z=[0,1,4,2],v=[1,3,2,-1];
      let m=-Infinity,l=0,u=0;
      const rows: Result["rows"]=[];
      for(let j=0;j<z.length;j+=tile){
        const these=z.slice(j,j+tile), next=Math.max(m,...these), a=Math.exp(m-next);
        const e=these.map(x=>Math.exp(x-next));
        l=a*l+e.reduce((s,x)=>s+x,0); u=a*u+dot(e,v.slice(j,j+tile));m=next;
        rows.push([j/tile+1,m,fmt(l),fmt(u)]);
      }
      return result(["Tesela","Máximo","Normalizador ℓ","Acumulador u"],rows,
        `Salida en línea: ${fmt(u/l)} · densa: ${fmt(dot(softmax(z),v))}.`);
    },
    exercise:"Prueba teselas de tamaño 1 y de tamaño 4. ¿Qué observas sobre la salida?",
    answer:"La salida coincide salvo redondeo. Cambian los estados intermedios y el número de teselas.",
    sources:[["Dao et al. - FlashAttention","https://arxiv.org/abs/2205.14135"]]
  },
  {
    id:"cuda",area:"inference",title:"Fundamentos de ejecución CUDA",
    theory:"Un kernel organiza hilos en bloques y el hardware NVIDIA agrupa los hilos de cada bloque en warps de 32. Una suma de vectores asigna un índice a cada hilo. Los hilos fuera del arreglo deben proteger el acceso.",
    formula: [
      String.raw`\begin{aligned}i={}&\texttt{blockIdx.x}\cdot\texttt{blockDim.x}\\&+\texttt{threadIdx.x}\end{aligned}`,
      String.raw`G=\left\lceil\frac{N}{B}\right\rceil`,
    ],
    algorithm:"Calcula bloques y warps por bloque. Enumera intervalos por bloque y cuenta hilos con i < N. Este conteo describe el lanzamiento, no el tiempo ni la ocupación del SM.",
    code:"__global__ void add(float* c, const float* a, const float* b, int n) {\n  int i = blockIdx.x * blockDim.x + threadIdx.x;\n  if (i < n) c[i] = a[i] + b[i];\n}\n// add<<<(n + B - 1) / B, B>>>(c,a,b,n);",
    manual:"Con N=65 y B=64 hay dos bloques, cuatro warps y 63 hilos protegidos por el guard del segundo bloque.",
    controls:[ctl("Elementos N",1,256,65),ctl("Hilos por bloque B",16,128,64,16)],
    run:(n,b)=>{
      const blocks=Math.ceil(n/b),warps=Math.ceil(b/32);
      const rows=Array.from({length:blocks},(_,i)=>[i,`${i*b}–${i*b+b-1}`,Math.min(b,n-i*b),warps]);
      return result(["Bloque","Índices lanzados","Hilos útiles","Warps"],rows,
        `${blocks*b-n} hilos protegidos por el guard · ${blocks*(warps*32-b)} lanes sin hilo asignado.`);
    },
    exercise:"Usa B=48 y N=96. Distingue hilos protegidos de lanes sin hilo asignado.",
    answer:"Hay 0 hilos protegidos. Cada bloque usa dos warps y deja 16 lanes sin hilo asignado, 32 en total.",
    sources:[["NVIDIA - CUDA C++ Programming Guide","https://docs.nvidia.com/cuda/cuda-c-programming-guide/"]]
  },
  {
    id:"rag",area:"architecture",title:"RAG con recuperación verificable",
    theory:"Un sistema RAG recupera evidencia y la ofrece al generador. En este ejemplo el ranking usa conteos léxicos y coseno. Una salida extractiva muestra exactamente qué documentos entrarían al contexto.",
    formula: [
      String.raw`\operatorname{sim}(q,d)=\frac{q\cdot d}{\lVert q\rVert_2\lVert d\rVert_2}`,
      String.raw`\text{contexto}=\operatorname{concat}(\operatorname{TopK}(\operatorname{sim},k))`,
    ],
    algorithm:"Representa consultas y documentos sobre el vocabulario [cache, memoria]. Puntúa por coseno, desempata por ID y aplica el presupuesto k.",
    code:"def cosine(q,d):\n    return dot(q,d)/(norm(q)*norm(d))\nranked = sorted(ids, key=lambda i: (-cosine(q,D[i]),i))\ncontext = [documents[i] for i in ranked[:k]]",
    manual:"Para q=(1,0), los documentos (2,0), (1,1) y (0,2) reciben respectivamente 1, 1/√2 y 0.",
    controls:[ctl("Peso de «memoria» en q=(1,m)",0,4,0),ctl("Documentos recuperados",1,3,1)],
    run:(m,k)=>{
      const q=[1,m], docs=[[2,0],[1,1],[0,2]], text=["cache cache","cache memoria","memoria memoria"];
      const ranked=docs.map((d,i)=>({i,score:dot(q,d)/(Math.hypot(...q)*Math.hypot(...d))})).sort((a,b)=>b.score-a.score || a.i-b.i);
      return result(["ID","Documento","Coseno","En contexto"],ranked.map(({i,score},j)=>[i,text[i],fmt(score),j<k?"Sí":""]),
        `Contexto: ${ranked.slice(0,k).map(({i})=>`[${i}] ${text[i]}`).join(" · ")}.`);
    },
    exercise:"Configura m=1. ¿Qué documento encabeza el ranking y qué significa para el generador?",
    answer:"El documento 1 tiene vector colineal con la consulta. El ranking aumenta su prioridad de inclusión. La fidelidad del generador requiere otra evaluación.",
    sources:[["Lewis et al. - Retrieval-Augmented Generation","https://arxiv.org/abs/2005.11401"]]
  },
  {
    id:"multimodal",area:"architecture",title:"Arquitecturas multimodales",
    theory:"Un codificador visual convierte parches en vectores. Un proyector adapta su dimensión al decodificador y los agrega como tokens. La cantidad final depende del procesamiento de imagen, pooling, recortes y límites del modelo.",
    formula: [
      String.raw`N=\left\lfloor\frac{H}{P}\right\rfloor\left\lfloor\frac{W}{P}\right\rfloor`,
      String.raw`X_v\in\mathbb{R}^{N\times d_v}`,
      String.raw`Z_v=X_vW_p\in\mathbb{R}^{N\times d_m}`,
    ],
    algorithm:"Divide una imagen cuadrada en parches completos y descarta el borde sobrante. Proyecta un vector visual de ejemplo (2,1,−1) con una matriz 3×2 fija.",
    code:"n = (height//patch)*(width//patch)\nW = [[1,0],[0,1],[1,-1]]\nz = [sum(x[i]*W[i][j] for i in range(3)) for j in range(2)]\ncontext = text_tokens+n",
    manual:"Con imagen 32×32 y parches 16×16 se obtienen 4 tokens visuales. El vector ejemplo se proyecta a (1,2). Ocho tokens de texto hacen un contexto total de 12.",
    controls:[ctl("Lado de la imagen",32,128,32,8),ctl("Lado del parche",8,32,16,8),ctl("Tokens de texto",1,32,8)],
    run:(size,patch,text)=>{
      const n=Math.floor(size/patch)**2,z=[dot([2,1,-1],[1,0,1]),dot([2,1,-1],[0,1,-1])];
      return result(["Etapa","Forma"],[["Codificador visual",`${n} × 3`],["Proyección",`${n} × 2`],["Secuencia conjunta",`${text+n} × 2`]],
        `Proyección del parche de ejemplo: (${z.join(", ")}) · ${size%patch} píxeles sobrantes por eje.`);
    },
    exercise:"Mantén fijo el lado de la imagen en 64 y cambia el parche de 16 a 8. ¿Cómo cambia N?",
    answer:"Pasa de 4×4 a 8×8, cuatro veces más tokens visuales antes de cualquier pooling.",
    sources:[["Dosovitskiy et al. - Vision Transformer","https://arxiv.org/abs/2010.11929"],["Liu et al. - Visual Instruction Tuning","https://arxiv.org/abs/2304.08485"]]
  },
  {
    id:"tools",area:"architecture",title:"Agentes y contratos de herramientas",
    theory:"Una propuesta de llamada es un dato hasta que el ejecutor valida su contrato y su presupuesto. Este ejecutor solo tiene una operación local pura, sumar enteros. El resultado se registra como observación estructurada.",
    formula: [
      String.raw`\begin{aligned}\text{ejecutar}\iff{}&\text{nombre}=\texttt{add}\\&\land\ a,b\in\mathbb{Z}\\&\land\ |a|,|b|\leq10\\&\land\ \text{presupuesto}>0\end{aligned}`,
    ],
    algorithm:"Evalúa primero el presupuesto, luego el nombre y el rango. Ante un rechazo preserva el presupuesto. Registra los estados y emite una observación solo si la operación se ejecutó.",
    code:"if budget <= 0: reject('presupuesto')\nelif name != 'add': reject('herramienta')\nelif not all(type(x) is int and abs(x)<=10 for x in (a,b)):\n    reject('argumentos')\nelse: observe(a+b); budget -= 1",
    manual:"add(3,2) con un paso disponible produce 5 y consume un paso. add(11,2) falla por contrato y deja intacto el presupuesto.",
    controls:[ctl("Herramienta (0 add, 1 desconocida)",0,1,0),ctl("Argumento a",-12,12,3),ctl("Pasos disponibles",0,2,1)],
    run:(tool,a,budget)=>{
      const failure=budget===0?"Presupuesto agotado":tool===1?"Nombre fuera del catálogo":Math.abs(a)>10?"Argumento fuera de rango":"";
      const rows: Result["rows"]=[["Propuesta",`${tool===1?"desconocida":"add"}(${a},2)`],["Validación",failure||"Aceptada"]];
      if(!failure) rows.push(["Observación",a+2]);
      return result(["Evento","Valor"],rows,`Presupuesto restante: ${budget-(failure?0:1)}.`);
    },
    exercise:"Agota el presupuesto e intenta una llamada válida. ¿En qué estado se detiene?",
    answer:"La llamada se rechaza antes de la ejecución. No hay observación de herramienta y el presupuesto sigue en cero.",
    sources:[["Yao et al. - ReAct","https://arxiv.org/abs/2210.03629"],["Schick et al. - Toolformer","https://arxiv.org/abs/2302.04761"],["JSON Schema - Validation","https://json-schema.org/draft/2020-12/json-schema-validation"]]
  },
  {
    id:"evaluation",area:"research",title:"Evaluación y reproducibilidad",
    theory:"Una comparación emparejada usa la misma entrada en ambos sistemas. Un fallo debe quedar en el denominador del indicador operativo. En inferencia se distingue L0 (cálculo), L1 (artefacto controlado), L2 (reporte del motor) y L3 (medición física).",
    formula: [
      String.raw`d_i=B_i-A_i`,
      String.raw`\Delta=\frac{1}{N}\sum_{i=1}^{N}d_i`,
      String.raw`\text{tasa}=\frac{\text{intentos correctos}}{\text{intentos previstos}}`,
    ],
    algorithm:"Sobre seis entradas fijas, usa resultados binarios A/B. Fuerza hasta tres fallos en el candidato. Cuenta un intento fallido como cero y calcula la diferencia emparejada.",
    code:"B = [0 if i < failures else x for i,x in enumerate(B)]\ndelta = sum(b-a for a,b in zip(A,B))/len(A)\nsuccess = sum(B)/len(B)",
    manual:"Para A=[1,0,1,0,1,1] y B=[1,1,1,0,1,1], mejora una entrada de seis. Con un fallo forzado en la primera entrada, la diferencia se vuelve cero.",
    controls:[ctl("Fallos forzados al inicio",0,3,0)],
    run:(failures)=>{
      const a=[1,0,1,0,1,1], b=[1,1,1,0,1,1], rows=a.map((x,i)=>[i+1,x,i<failures?0:b[i],(i<failures?0:b[i])-x]);
      const avg=rows.reduce((s,row)=>s+row[3],0)/rows.length;
      return result(["Entrada","Base","Candidato","Diferencia"],rows,
        `Diferencia: ${fmt(100*avg)} pp · tasa candidato: ${fmt(100*rows.reduce((s,row)=>s+row[2],0)/rows.length)} % · N=${rows.length}.`);
    },
    exercise:"Repite el ejemplo excluyendo los fallos del denominador. ¿Qué cantidad distinta estarías midiendo?",
    answer:"El éxito condicionado a intentos completados. Debes reportar también la fracción de intentos que llegaron a completarse y las causas de fallo.",
    sources:[["Dror et al. - Statistical Significance Testing in NLP","https://aclanthology.org/P18-1128/"],["Reddi et al. - MLPerf Inference Benchmark","https://arxiv.org/abs/1911.02549"]]
  }
];
