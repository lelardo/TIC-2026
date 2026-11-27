// Elementos del formulario
"use strict";

const byId = (id) => document.getElementById(id);
const form = byId("patient-form");
const report = byId("report");
let metadata;

// Construcción del formulario
async function loadForm() {
  try {
    const response = await fetch("/api/metadata");
    if (!response.ok) throw new Error("No se pudo cargar el formulario.");
    metadata = await response.json();
    for (const feature of metadata.features) {
      const field = document.createElement("div");
      field.className = "field" + (["cp", "restecg", "thal"].includes(feature.name) ? " wide" : "");
      const label = document.createElement("label");
      label.htmlFor = "field-" + feature.name;
      label.textContent = feature.label + (feature.unit ? ` (${feature.unit})` : "");
      let control;
      if (feature.type === "select") {
        control = document.createElement("select");
        control.add(new Option("Seleccione una opción", ""));
        for (const [value, text] of feature.options) control.add(new Option(text, String(value)));
      } else {
        control = document.createElement("input");
        control.type = "text";
        control.inputMode = feature.type === "integer" ? "numeric" : "decimal";
        control.autocomplete = "off";
        control.spellcheck = false;
      }
      control.id = label.htmlFor;
      control.name = feature.name;
      control.required = true;
      field.append(label, control);
      byId("fields").append(field);
    }
    byId("patient-fields").disabled = false;
    byId("submit").disabled = false;
  } catch (error) {
    byId("form-message").textContent = error.message;
  }
  refreshHealth();
}

// Estado del servicio
async function refreshHealth() {
  const status = byId("service-status");
  try {
    const response = await fetch("/api/health");
    if (!response.ok) throw new Error();
    const health = await response.json();
    status.dataset.ready = String(health.ollama_ready);
    status.textContent = health.ollama_ready ? "Asistente narrativo disponible" : "Asistente narrativo no disponible";
  } catch {
    status.dataset.ready = "false";
    status.textContent = "No se pudo comprobar el asistente";
  }
}

// Estado del formulario
function setBusy(busy) {
  byId("submit").disabled = busy;
  byId("reset").disabled = busy;
  byId("patient-fields").disabled = busy;
  byId("submit").textContent = busy ? "Procesando…" : "Generar informe";
  report.setAttribute("aria-busy", String(busy));
}

// Presentación del informe
function renderReport(text) {
  report.replaceChildren();
  for (const block of text.split(/\n\s*\n/).filter((part) => part.trim())) {
    const paragraph = document.createElement("p");
    for (const part of block.split(/(\*\*[^*]+\*\*)/g)) {
      if (part.startsWith("**") && part.endsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = part.slice(2, -2);
        paragraph.append(strong);
      } else paragraph.append(document.createTextNode(part));
    }
    report.append(paragraph);
  }
}

// Mensajes de validación
function validationMessage(detail) {
  if (!Array.isArray(detail)) return String(detail || "La solicitud no pudo procesarse.");
  return detail.map((item) => {
    const name = item.loc[item.loc.length - 1];
    const feature = metadata.features.find((field) => field.name === name);
    const messages = {
      literal_error: "Seleccione una categoría válida.",
      missing: "Complete este campo.",
      int_from_float: "Introduzca un número entero.",
      int_parsing: "Introduzca un número entero.",
      finite_number: "Introduzca un número finito.",
      greater_than: "Introduzca un valor mayor que cero.",
      greater_than_equal: "Introduzca un valor igual o mayor que cero.",
      value_error: "Introduzca una cifra válida; use coma o punto decimal sin separadores de miles.",
    };
    return `${feature ? feature.label : name}: ${messages[item.type] || "Revise el valor introducido."}`;
  }).join("\n");
}

// Solicitud de análisis
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const payload = Object.fromEntries(new FormData(form));
  setBusy(true);
  byId("form-message").textContent = "";
  byId("report-error").textContent = "";
  byId("classification").textContent = "Calculando la clasificación…";
  byId("progress").textContent = "Procesando los datos del caso.";
  byId("generation-status").textContent = "";
  report.textContent = "";
  report.dataset.streaming = "true";
  delete report.dataset.complete;
  let text = "";
  let receivedPrediction = false;
  let completed = false;

  function accept(line) {
    if (!line.trim()) return;
    const event = JSON.parse(line);
    if (event.type === "prediction") {
      receivedPrediction = true;
      const category = event.data.predicted_class === 1 ? "presencia" : "ausencia";
      byId("classification").textContent = `El modelo clasificó el caso como ${category} de enfermedad coronaria.`;
      byId("progress").textContent = "Clasificación experimental de regresión logística. El asistente está redactando el informe.";
      byId("generation-status").textContent = "Generando…";
    } else if (event.type === "report") {
      text += event.text;
      report.textContent = text;
    } else if (event.type === "error") {
      throw new Error(event.message);
    } else if (event.type === "done") {
      completed = true;
    }
  }

  try {
    const response = await fetch("/api/analyze", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload),
    });
    if (!response.ok) {
      const error = await response.json();
      throw new Error(validationMessage(error.detail));
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    while (true) {
      const {value, done} = await reader.read();
      pending += done ? decoder.decode() : decoder.decode(value, {stream: true});
      const lines = pending.split("\n");
      pending = lines.pop();
      for (const line of lines) accept(line);
      if (done) break;
    }
    accept(pending);
    if (!completed) throw new Error("La respuesta se interrumpió; el informe está incompleto.");
    byId("generation-status").textContent = "Generación completada";
    byId("progress").textContent = "Clasificación e informe generados. Se requiere revisión médica.";
  } catch (error) {
    if (receivedPrediction) {
      byId("report-error").textContent = error.message;
      byId("generation-status").textContent = "Informe no completado";
      byId("progress").textContent = "La clasificación se conserva; no se completó el informe narrativo.";
    } else {
      byId("classification").textContent = "Sin clasificación";
      byId("form-message").textContent = error.message;
      byId("progress").textContent = "Revise los datos y vuelva a generar el informe.";
    }
  } finally {
    report.dataset.streaming = "false";
    report.dataset.complete = String(completed);
    renderReport(text);
    setBusy(false);
  }
});

// Restablecimiento del formulario
form.addEventListener("reset", () => {
  byId("classification").textContent = "Sin clasificación";
  byId("progress").textContent = "Ingrese los datos para obtener la clasificación y su informe descriptivo.";
  byId("generation-status").textContent = "";
  byId("form-message").textContent = "";
  byId("report-error").textContent = "";
  report.textContent = "La explicación de las variables aparecerá aquí.";
  delete report.dataset.complete;
});

// Inicialización
loadForm();
