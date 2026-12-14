import assert from "node:assert/strict";
import { chromium, devices } from "playwright";
import { labs } from "../src/labs/curriculum.ts";

const base = process.env.BASE_URL ?? "http://127.0.0.1:7860";
const areas = {
  math: "Fundamentos matemáticos", architecture: "Arquitecturas de IA",
  inference: "Ingeniería de inferencia", research: "Investigación y reproducibilidad"
};

async function testPage(browser, name, device) {
  const context = await browser.newContext(device);
  const page = await context.newPage();
  const clientErrors = [];
  page.on("console", message => { if (message.type() === "error") clientErrors.push(message.text()); });
  page.on("response", response => { if (response.status() >= 400) clientErrors.push(response.url()); });
  page.on("pageerror", error => clientErrors.push(error.message));
  try {
    await page.goto(base);
    // La portada responde la pregunta principal sin clics.
    await page.getByRole("heading", { name: "¿Cabe este modelo en tu GPU?", exact: true }).waitFor();
    assert.equal(await page.getByLabel("Modelo", { exact: true }).inputValue(), "qwen2.5-7b");
    assert.match(await page.locator(".verdict-text").innerText(), /^(Compatible solo en L0|No cabe)/);
    await page.getByRole("button", { name: "Laboratorios", exact: true }).click();
    let controls = 0;
    for (const [area, label] of Object.entries(areas)) {
      await page.getByRole("navigation", { name: "Áreas de laboratorio" }).getByRole("button", { name: label, exact: true }).click();
      for (const lab of labs.filter(item => item.area === area)) {
        await page.getByRole("navigation", { name: "Laboratorios", exact: true }).getByRole("button", { name: lab.title, exact: true }).click();
        const panel = page.getByRole("region", { name: "Ejemplo interactivo" });
        await page.getByRole("heading", { name: lab.title, exact: true }).waitFor();
        const math = page.getByRole("region", { name: "Ecuaciones del laboratorio", exact: true });
        assert.equal(await math.locator(".katex").count(), lab.formula.length, `${name}: ${lab.id} ecuaciones`);
        assert.equal(await math.locator("math").count(), lab.formula.length, `${name}: ${lab.id} MathML`);
        assert.equal(await math.locator(".katex-error").count(), 0, lab.id);
        if (lab.manualFormula) {
          const manual = page.getByRole("region", { name: "Ecuaciones del ejemplo manual", exact: true });
          assert.equal(await manual.locator(".katex").count(), lab.manualFormula.length, lab.id);
          assert.equal(await manual.locator("math").count(), lab.manualFormula.length, lab.id);
          assert.equal(await manual.locator(".katex-error").count(), 0, lab.id);
        }
        const original = await panel.locator("tbody").innerText() + await panel.getByRole("status").innerText();
        for (const control of lab.controls) {
          const element = panel.getByRole("slider", { name: control.label, exact: true });
          await element.press(control.initial === control.max ? "Home" : "End");
          const expected = control.initial === control.max ? control.min : control.max;
          assert.equal(await element.inputValue(), String(expected));
          const output = await panel.getByRole("status").innerText();
          assert.doesNotMatch(output, /NaN|Infinity|undefined/);
          controls++;
        }
        assert.notEqual(await panel.locator("tbody").innerText() + await panel.getByRole("status").innerText(), original, lab.id);
        const solution = page.getByText("Ver solución", { exact: true });
        await solution.click();
        await page.getByText(lab.answer, { exact: true }).waitFor();
        const references = page.getByText("Consultar referencias bibliográficas", { exact: true });
        const source = page.getByRole("link", { name: lab.sources[0][0], exact: true });
        assert.equal(await source.count(), 0, `${lab.id}: referencias visibles inicialmente`);
        await references.click();
        await source.waitFor({ state: "visible" });
        await references.click();
        assert.equal(await source.count(), 0, `${lab.id}: referencias visibles al cerrar`);
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, `${name}: ${lab.id} overflow`);
      }
    }
    await page.getByRole("button", { name: "¿Cabe en mi GPU?", exact: true }).click();
    await page.getByLabel("Modelo", { exact: true }).selectOption("custom");
    await page.getByLabel("config.json de Hugging Face").fill("{");
    await page.locator(".controls .error").waitFor();
    assert.equal(await page.locator(".results").isVisible(), false);
    await page.getByLabel("config.json de Hugging Face").fill(JSON.stringify({
      model_type: "llama", hidden_size: 16, num_attention_heads: 2, num_hidden_layers: 2,
      intermediate_size: 64, vocab_size: 100, max_position_embeddings: 8192
    }));
    await page.locator(".results").waitFor();
    await page.getByLabel("Contexto por conversación (tokens)", { exact: true }).selectOption("4096");
    await page.getByLabel("GPU", { exact: true }).selectOption("rtx-4090");
    await page.getByLabel("VRAM (GiB)", { exact: true }).fill("21");
    await page.getByLabel("Conversaciones simultáneas", { exact: true }).fill("3");
    await page.getByLabel("Precisión de pesos", { exact: true }).selectOption("bf16");
    await page.getByLabel("Precisión de KV cache", { exact: true }).selectOption("q8_0");
    await page.getByRole("button", { name: "Mostrar supuestos del motor" }).click();
    await page.getByLabel("Fracción de VRAM que usa el motor").fill("0.84");
    await page.getByLabel("Reserva para lo no modelado (GiB)").fill("1");
    await page.getByLabel("Tamaño de página de KV (tokens)").fill("32");
    await page.getByRole("button", { name: "Ocultar supuestos del motor" }).click();
    assert.match(await page.locator(".verdict-text").innerText(), /3 conversaciones/);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, `${name}: capacity overflow`);
    await page.getByRole("button", { name: "Qwen2.5 0.5B", exact: true }).click();
    assert.equal(await page.getByLabel("Modelo", { exact: true }).inputValue(), "qwen2.5-0.5b");
    await page.getByRole("button", { name: "KV cache por capa", exact: true }).click();
    await page.getByRole("img", { name: "Tokens retenidos por capa" }).waitFor();
    await page.getByLabel("Contexto", { exact: true }).selectOption("8192");
    await page.getByLabel("Modelo", { exact: true }).selectOption("gemma-2-9b");
    assert.equal(await page.locator(".layer.sliding").count(), 21);
    assert.equal(await page.locator(".layer.full").count(), 21);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, `${name}: cache overflow`);
    await page.getByRole("button", { name: "Atención real", exact: true }).click();
    await page.getByRole("heading", { name: "¿A qué token mira el modelo?" }).waitFor();
    const analysis = page.getByRole("region", { name: "Análisis del token" });
    const verdict = analysis.getByRole("status");
    assert.match(await verdict.innerText(), /mira sobre todo a «/);
    assert.doesNotMatch(await page.getByRole("group", { name: "Tokens de la frase" }).innerText(), /Ġ/);
    await page.getByRole("group", { name: "Tokens de la frase" }).getByRole("button", { name: "memoria", exact: true }).click();
    assert.match(await verdict.innerText(), /^«memoria» mira sobre todo a/);
    const windowStatus = page.getByRole("region", { name: "Efecto de una ventana deslizante" }).getByRole("status");
    await page.getByRole("group", { name: "Tokens de la frase" }).getByRole("button", { name: ".", exact: true }).click();
    await page.getByLabel("Ventana deslizante", { exact: true }).press("Home");
    assert.match(await windowStatus.innerText(), /% de su atención iba a tokens que quedarían fuera/);
    await page.getByText("Ver la matriz completa").click();
    const map = page.getByRole("region", { name: "Mapa de probabilidades de atención" });
    await map.waitFor();
    const first = await map.locator("tbody").innerText();
    assert.equal(await map.locator("tbody tr").first().locator("td").nth(1).innerText(), "0.0000");
    await page.getByLabel("Capa", { exact: true }).selectOption({ value: "23" });
    await page.getByLabel("Cabecera de consulta", { exact: true }).selectOption({ value: "13" });
    assert.match(await map.locator("caption").innerText(), /capa 24, cabecera 14/);
    assert.notEqual(await map.locator("tbody").innerText(), first);
    await page.getByLabel("Secuencia", { exact: true }).selectOption("1");
    assert.match(await map.locator("caption").innerText(), /Secuencia 2/);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, `${name}: atención overflow`);
    await page.reload();
    await page.getByLabel("Modelo", { exact: true }).waitFor();
    assert.deepEqual(clientErrors, []);
    console.log(`PASS ${name}: 4 áreas, 15 laboratorios, ${controls} controles, planificador, KV por capa y atención real.`);
  } finally {
    await context.close();
  }
}

const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH || undefined });
try {
  await testPage(browser, "desktop 1440×900", { viewport: { width: 1440, height: 900 } });
  await testPage(browser, "móvil Chromium emulado", devices["Pixel 7"]);
} finally {
  await browser.close();
}
