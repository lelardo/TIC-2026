"""Pipeline de predicción y explicación servido mediante FastAPI."""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import httpx
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator
import shap

# Configuración
BASE = Path(__file__).resolve().parent
BUNDLE = BASE.parent.parent / "OE1" / "bundle_LR.joblib"
OLLAMA = "http://127.0.0.1:11434"
MODELO = "qwen2.5:14b-instruct-q4_K_M"
OPCIONES = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 2048}
logger = logging.getLogger(__name__)


# Datos de entrada
class Paciente(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    age: int = Field(gt=0)
    sex: Literal[0, 1]
    cp: Literal[1, 2, 3, 4]
    trestbps: int = Field(gt=0)
    chol: int = Field(gt=0)
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: int = Field(gt=0)
    exang: Literal[0, 1]
    oldpeak: float = Field(ge=0)
    slope: Literal[1, 2, 3]
    ca: Literal[0, 1, 2, 3]
    thal: Literal[3, 6, 7]

    @field_validator("*", mode="before")
    @classmethod
    def convertir_numero(cls, valor):
        if isinstance(valor, bool):
            raise ValueError("Se requiere un número, no un booleano.")
        return float(valor.strip().replace(",", ".")) if isinstance(valor, str) else valor


# Carga y descarga del LLM
async def mantener_modelo(cliente, permanencia):
    respuesta = await cliente.post(
        "/api/generate",
        json={
            "model": MODELO,
            "prompt": "",
            "stream": False,
            "keep_alive": permanencia,
            "options": OPCIONES,
        },
        timeout=15 if permanencia == 0 else cliente.timeout,
    )
    respuesta.raise_for_status()
    if respuesta.json().get("done") is not True:
        raise RuntimeError("Ollama no completó la carga o descarga del modelo.")


# Arranque y cierre
@asynccontextmanager
async def ciclo_de_vida(app):
    bundle = joblib.load(BUNDLE)
    modelo = bundle["model"]
    preparacion = modelo.estimator_.named_steps["preparacion"]
    referencia = preparacion.transform(bundle["X_train"])
    app.state.recursos = SimpleNamespace(
        modelo=modelo,
        variables=bundle["selected_features"],
        preparacion=preparacion,
        explicador=shap.LinearExplainer(
            modelo.estimator_.named_steps["modelo"],
            shap.maskers.Independent(referencia, max_samples=len(referencia)),
        ),
        columnas=[c.split("__", 1)[1] for c in preparacion.get_feature_names_out()],
        plantilla=(BASE / "PROMPT.md").read_text(encoding="utf-8"),
    )
    app.state.nombre = bundle["model_name"]
    app.state.generacion = asyncio.Semaphore(1)
    proceso, cargado = None, False
    async with httpx.AsyncClient(
        base_url=OLLAMA, timeout=httpx.Timeout(1800, connect=5), trust_env=False
    ) as cliente:
        app.state.cliente = cliente
        try:
            try:
                respuesta = await cliente.get("/api/version", timeout=3)
                respuesta.raise_for_status()
            except httpx.HTTPError:
                proceso = subprocess.Popen(["ollama", "serve"])
                for _ in range(30):
                    try:
                        respuesta = await cliente.get("/api/version", timeout=3)
                        respuesta.raise_for_status()
                        break
                    except httpx.HTTPError:
                        if proceso.poll() is not None:
                            raise RuntimeError("Ollama terminó durante el arranque.")
                        await asyncio.sleep(1)
                else:
                    raise RuntimeError("Ollama no inició dentro del tiempo permitido.")
            await mantener_modelo(cliente, -1)
            cargado = True
            yield
        finally:
            if cargado:
                try:
                    await mantener_modelo(cliente, 0)
                except (httpx.HTTPError, RuntimeError, ValueError):
                    logger.exception("No se pudo descargar el modelo")
            if proceso is not None and proceso.poll() is None:
                proceso.terminate()
                try:
                    await asyncio.to_thread(proceso.wait, timeout=5)
                except subprocess.TimeoutExpired:
                    proceso.kill()
                    await asyncio.to_thread(proceso.wait)


# Procesamiento
def procesar(datos):
    recursos = app.state.recursos
    caso = pd.DataFrame([datos], columns=recursos.variables).astype(float)
    # Predicción
    clase = int(recursos.modelo.predict(caso)[0])
    prediccion = "PRESENCIA" if clase else "AUSENCIA"

    # Explicación SHAP
    explicacion = recursos.explicador(recursos.preparacion.transform(caso))
    aportes = {}
    for variable in recursos.variables:
        indices = [
            i
            for i, nombre in enumerate(recursos.columnas)
            if nombre == variable or nombre.startswith(variable + "_")
        ]
        aportes[variable] = float(explicacion.values[0, indices].sum())

    # Construcción del prompt
    orden = sorted(recursos.variables, key=lambda v: abs(aportes[v]), reverse=True)
    ranking = [{"feature": v, "value": float(datos[v]), "shap_impact": aportes[v]} for v in orden]
    entradas = "\n".join(
        f"- Variable: {v} | Valor observado: {datos[v]:.17g} | Contribución SHAP: {aportes[v]:.17g}"
        for v in orden
    )
    prompt = recursos.plantilla.replace("[[VEREDICTO]]", prediccion).replace("[[EXPLICACION_SHAP]]", entradas)
    return {"predicted_class": clase, "classification": prediccion, "shap_ranking": ranking}, prompt


# Generación del informe
async def generar_informe(prompt):
    solicitud = {"model": MODELO, "prompt": prompt, "stream": True, "keep_alive": -1, "options": OPCIONES}
    recibido = False
    async with app.state.cliente.stream("POST", "/api/generate", json=solicitud) as respuesta:
        respuesta.raise_for_status()
        async for linea in respuesta.aiter_lines():
            if not linea:
                continue
            fragmento = json.loads(linea)
            if fragmento.get("error"):
                raise RuntimeError(fragmento["error"])
            if fragmento.get("response"):
                recibido = True
                yield fragmento["response"]
            if fragmento.get("done"):
                if fragmento.get("done_reason") == "length" or not recibido:
                    raise RuntimeError("Ollama no completó el informe.")
                return
    raise RuntimeError("Ollama interrumpió el informe.")


# API
app = FastAPI(title="Clasificación y explicación de enfermedad coronaria", lifespan=ciclo_de_vida)


@app.exception_handler(RequestValidationError)
async def rechazar_entrada(solicitud: Request, error: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"detail": [{k: e[k] for k in ("loc", "msg", "type")} for e in error.errors()]},
    )


@app.get("/api/metadata")
def campos():
    return {
        "model_name": app.state.nombre,
        "features": json.loads((BASE / "interfaz/campos.json").read_text(encoding="utf-8")),
    }


@app.get("/api/health")
async def disponibilidad():
    try:
        respuesta = await app.state.cliente.get("/api/ps", timeout=5)
        respuesta.raise_for_status()
        modelos = respuesta.json().get("models", [])
    except (httpx.HTTPError, ValueError):
        modelos = []
    return {
        "model_ready": True,
        "llm_model": MODELO,
        "ollama_ready": any(m.get("name") == MODELO or m.get("model") == MODELO for m in modelos),
    }


@app.post("/api/predict")
def predecir(entrada: Paciente):
    resultado, _ = procesar(entrada.model_dump())
    return resultado


@app.post("/api/analyze")
async def analizar(entrada: Paciente, solicitud: Request):
    resultado, prompt = await run_in_threadpool(procesar, entrada.model_dump())

    async def eventos():
        yield json.dumps({"type": "prediction", "data": resultado}, ensure_ascii=False) + "\n"
        try:
            async with app.state.generacion:
                async for texto in generar_informe(prompt):
                    if await solicitud.is_disconnected():
                        return
                    yield json.dumps({"type": "report", "text": texto}, ensure_ascii=False) + "\n"
            yield json.dumps({"type": "done"}) + "\n"
        except Exception as exc:
            logger.exception("No se completó el informe")
            yield json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False) + "\n"

    return StreamingResponse(eventos(), media_type="application/x-ndjson")


# Interfaz web
app.mount("/static", StaticFiles(directory=BASE / "interfaz"), name="static")


@app.get("/", include_in_schema=False)
def interfaz():
    return FileResponse(BASE / "interfaz/index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
