#!/usr/bin/env bash
# A2O2: Ollama local con Qwen 2.5 Instruct 14B y tres consultas de rendimiento.
# Referencias: https://docs.ollama.com/linux y https://docs.ollama.com/api/usage
set -Eeuo pipefail

LLM_MODEL="qwen2.5:14b-instruct-q4_K_M"
export OLLAMA_HOST="127.0.0.1:11434"
LLM_API="http://$OLLAMA_HOST"

fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }
[[ "$(uname -s)" == "Linux" ]] || fail "Este script está preparado para Linux."
for dependency in curl python3; do
    command -v "$dependency" >/dev/null 2>&1 ||
        fail "Falta $dependency. Instala los requisitos con: sudo apt install curl python3"
done

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
mkdir -p "$SCRIPT_DIR/resultados_llm"
LLM_RUN_DIR="$(mktemp -d "$SCRIPT_DIR/resultados_llm/qwen_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
LLM_TMP_DIR="$(mktemp -d)"
trap 'rm -rf -- "$LLM_TMP_DIR"' EXIT
trap 'printf "\nEjecución interrumpida en la línea %s. Resultados: %s\n" "$LINENO" "$LLM_RUN_DIR" >&2' ERR

ready() {
    curl --noproxy '*' -fsS --connect-timeout 2 --max-time 3 \
        "$LLM_API/api/version" >/dev/null 2>&1
}

# 1. Instalación
printf '\n[1/4] Preparando Ollama\n'
if ! command -v ollama >/dev/null 2>&1; then
    curl -fsSL --connect-timeout 15 --max-time 120 --retry 3 \
        https://ollama.com/install.sh -o "$LLM_TMP_DIR/install.sh"
    sh "$LLM_TMP_DIR/install.sh"
fi
command -v ollama >/dev/null 2>&1 || fail "Ollama no quedó disponible en PATH."

# 2. Servicio local
printf '\n[2/4] Preparando el servicio en %s\n' "$LLM_API"
if ! ready; then
    if command -v systemctl >/dev/null 2>&1 &&
        systemctl cat ollama.service >/dev/null 2>&1; then
        if ! systemctl is-active --quiet ollama.service; then
            if [[ "$(id -u)" -eq 0 ]]; then
                systemctl start ollama.service
            else
                command -v sudo >/dev/null 2>&1 || fail "Se necesita sudo para iniciar ollama.service."
                sudo systemctl start ollama.service
            fi
        fi
    else
        nohup ollama serve >"$LLM_RUN_DIR/ollama.log" 2>&1 < /dev/null &
        printf '%s\n' "$!" >"$LLM_RUN_DIR/ollama.pid"
    fi
    for ((attempt = 1; attempt <= 60; attempt++)); do
        if ready; then break; fi
        sleep 1
    done
fi
ready || fail "Ollama no responde. Revisa journalctl -u ollama o $LLM_RUN_DIR/ollama.log"
ollama --version

# 3. Modelo exacto; pull reutiliza las capas que ya estén descargadas.
printf '\n[3/4] Descargando o verificando %s\n' "$LLM_MODEL"
ollama pull "$LLM_MODEL"

# 4. Tres consultas independientes; las métricas se conservan en JSON.
printf '\n[4/4] Probando tres consultas\nResultados: %s\n' "$LLM_RUN_DIR"
python3 - "$LLM_MODEL" "$LLM_API" "$LLM_RUN_DIR" "$SCRIPT_DIR/$(basename -- "$0")" <<'PY'
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

model, endpoint, output_dir, script_path = sys.argv[1:]
output_file = Path(output_dir) / "resultados.json"
options = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 512}
keep_alive = "30m"
request_timeout = 1800
prompts = [
    "Explica en español, en aproximadamente 120 palabras, cómo organizar tres "
    "tareas de estudio durante una tarde. Escribe directamente la explicación.",
    "Describe en español, en aproximadamente 120 palabras, un procedimiento para "
    "clasificar archivos de un proyecto y encontrarlos después con facilidad.",
    "Compara en español, en aproximadamente 120 palabras, las ventajas de leer "
    "un informe completo y las de leer su resumen. Termina con una recomendación "
    "sobre cuándo elegir cada opción.",
]
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def api(path, payload=None, timeout=20):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        endpoint + path, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with http.open(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc


def optional_api(path):
    try:
        return api(path)
    except Exception as exc:
        return {"error": str(exc)}


def seconds(value):
    return value / 1e9 if type(value) is int and value >= 0 else None


def fmt(value, digits=2):
    return f"{value:.{digits}f}" if value is not None else "N/D"


def save():
    temporary = output_file.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(output_file)


gpu_info = None
if shutil.which("nvidia-smi"):
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        gpu_info = gpu.stdout.strip() if gpu.returncode == 0 else gpu.stderr.strip()
    except Exception as exc:
        gpu_info = str(exc)

tags = optional_api("/api/tags")
results = {
    "started_at_utc": now(),
    "model": model,
    "endpoint": endpoint,
    "options": options,
    "keep_alive": keep_alive,
    "request_timeout_s": request_timeout,
    "script_sha256": hashlib.sha256(Path(script_path).read_bytes()).hexdigest(),
    "environment": {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
        "ram_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        "nvidia_smi": gpu_info,
    },
    "ollama_version": optional_api("/api/version"),
    "model_metadata": [
        item for item in tags.get("models", [])
        if item.get("name") == model or item.get("model") == model
    ],
    "loaded_models_before": optional_api("/api/ps"),
    "notes": [
        "Tres consultas funcionales independientes; no se utiliza el prompt médico.",
        "No hay calentamiento previo realizado por este script.",
        "El estado inicial depende de si el modelo ya estaba cargado.",
        "Tk/s de generación = eval_count * 1e9 / eval_duration.",
        "Tk/s total de consulta incluye la espera observada de la petición HTTP.",
        "No se incluyen instalación, descarga o inicio del servicio en las tasas.",
    ],
    "queries": [],
}
save()
print(f"\nModelo: {model}", flush=True)
print(f"Opciones: {json.dumps(options, ensure_ascii=False)}", flush=True)

for number, prompt in enumerate(prompts, start=1):
    print(f"\nConsulta {number}/3\nEntrada: {prompt}", flush=True)
    record = {"query": number, "prompt": prompt, "started_at_utc": now()}
    started = time.perf_counter()
    try:
        data = api("/api/generate", {
            "model": model, "prompt": prompt, "stream": False,
            "keep_alive": keep_alive, "options": options,
        }, timeout=request_timeout)
        record["wall_duration_s"] = time.perf_counter() - started
        record["ollama_response"] = data
        if not isinstance(data, dict) or data.get("error"):
            raise RuntimeError(f"Respuesta de API no válida: {data}")
        text = data.get("response")
        if data.get("done") is not True or not isinstance(text, str) or not text.strip():
            raise RuntimeError("La API no devolvió una respuesta final con texto.")
        print(f"\nRespuesta:\n{text.strip()}", flush=True)
        tokens, duration = data.get("eval_count"), data.get("eval_duration")
        if type(tokens) is not int or tokens <= 0:
            raise RuntimeError("Falta un conteo válido de tokens generados.")
        if type(duration) is not int or duration <= 0:
            raise RuntimeError("Falta un tiempo válido de generación.")
        generation_s = duration / 1e9
        record["metrics"] = {
            "generated_tokens": tokens,
            "generation_duration_s": generation_s,
            "generation_tokens_per_s": tokens / generation_s,
            "request_tokens_per_s": tokens / record["wall_duration_s"],
            "api_total_duration_s": seconds(data.get("total_duration")),
            "load_duration_s": seconds(data.get("load_duration")),
            "prompt_tokens": data.get("prompt_eval_count"),
            "prompt_cached_tokens": data.get("prompt_eval_cached_count"),
            "prompt_duration_s": seconds(data.get("prompt_eval_duration")),
        }
        record["status"] = "TRUNCADA" if data.get("done_reason") == "length" else "OK"
        metrics = record["metrics"]
        print(
            f"\nEstado: {record['status']} | Fin: {data.get('done_reason', 'no reportado')}\n"
            f"Tokens generados: {tokens}\n"
            f"Generación: {generation_s:.2f} s | "
            f"Tk/s generación: {metrics['generation_tokens_per_s']:.2f}\n"
            f"Carga del modelo: {fmt(metrics['load_duration_s'])} s | "
            f"Procesamiento de entrada: {fmt(metrics['prompt_duration_s'])} s\n"
            f"Tiempo total de consulta: {record['wall_duration_s']:.2f} s | "
            f"Tk/s total: {metrics['request_tokens_per_s']:.2f}",
            flush=True,
        )
    except Exception as exc:
        record.setdefault("wall_duration_s", time.perf_counter() - started)
        record["status"] = "ERROR"
        record["error"] = str(exc)
        print(f"\nConsulta {number}: ERROR — {exc}", flush=True)
    finally:
        results["queries"].append(record)
        save()

measured = [
    item for item in results["queries"]
    if item["status"] in ("OK", "TRUNCADA") and "metrics" in item
]
total_tokens = sum(item["metrics"]["generated_tokens"] for item in measured)
generation_s = sum(item["metrics"]["generation_duration_s"] for item in measured)
request_s = sum(item["wall_duration_s"] for item in measured)
summary = {
    "queries": len(prompts),
    "completed": sum(item["status"] == "OK" for item in results["queries"]),
    "truncated": sum(item["status"] == "TRUNCADA" for item in results["queries"]),
    "failed": sum(item["status"] == "ERROR" for item in results["queries"]),
    "queries_with_metrics": len(measured),
    "generated_tokens": total_tokens,
    "generation_tokens_per_s": total_tokens / generation_s if generation_s else None,
    "request_tokens_per_s": total_tokens / request_s if request_s else None,
}
results["summary"] = summary
results["loaded_models_after"] = optional_api("/api/ps")
results["finished_at_utc"] = now()
save()

print("\nRESUMEN")
print(f"{'Consulta':<10}{'Estado':<12}{'Tokens':>8}{'Tk/s gen.':>12}{'Total (s)':>12}")
for item in results["queries"]:
    metrics = item.get("metrics", {})
    print(
        f"{item['query']:<10}{item['status']:<12}"
        f"{str(metrics.get('generated_tokens', '-')):>8}"
        f"{fmt(metrics.get('generation_tokens_per_s')):>12}"
        f"{item['wall_duration_s']:>12.2f}"
    )
print(f"\nRespuestas completas: {summary['completed']}/3")
print(
    f"Tk/s generación agregados: {fmt(summary['generation_tokens_per_s'])} "
    f"({len(measured)}/3 consultas con métricas; suma de tokens / suma de tiempos)."
)
print(f"Tk/s total agregado de consultas: {fmt(summary['request_tokens_per_s'])}")
print(f"Respuestas, condiciones y métricas: {output_file}")
print("Estas consultas comprueban comunicación y velocidad; no validan el reporte médico.")
if summary["truncated"]:
    print("Hay respuestas truncadas por el límite de generación.")
if summary["failed"]:
    print("Las consultas fallidas no se incluyen en las tasas agregadas.")
sys.exit(0 if summary["completed"] == 3 else 1)
PY
