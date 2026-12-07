import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="API de Riesgo Crediticio")

modelo = joblib.load("modelo_credito.joblib")


class Solicitante(BaseModel):
    ingreso_mensual: float = Field(gt=0)
    deuda_actual: float = Field(ge=0)
    antiguedad_laboral: float = Field(ge=0)
    monto_solicitado: float = Field(gt=0)
    plazo_meses: int = Field(gt=0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predecir")
def predecir(solicitante: Solicitante):
    X = np.array([[
        solicitante.ingreso_mensual,
        solicitante.deuda_actual,
        solicitante.antiguedad_laboral,
        solicitante.monto_solicitado,
        solicitante.plazo_meses
    ]])

    prediccion = int(modelo.predict(X)[0])
    probabilidad = float(modelo.predict_proba(X)[0][1])

    return {
        "prediccion": prediccion,
        "resultado": "Moroso" if prediccion == 1 else "Cumple",
        "probabilidad_mora": probabilidad
    }
