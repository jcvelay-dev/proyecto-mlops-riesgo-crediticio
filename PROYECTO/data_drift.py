import random
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

SEED = 42
N = 3000
UMBRAL = 0.05

# Generar datos con las mismas distribuciones del entrenamiento
random.seed(SEED)
np.random.seed(SEED)

datos_originales = pd.DataFrame({
    "ingreso_mensual": np.random.gamma(4.0, 400.0, N) + 300,
    "deuda_actual": np.random.gamma(2.0, 900.0, N),
    "antiguedad_laboral": np.random.exponential(5.0, N).clip(0, 35),
    "monto_solicitado": np.random.gamma(2.5, 2200.0, N) + 500,
    "plazo_meses": np.random.choice([6, 12, 18, 24, 36, 48, 60], N)
})

# Datos sin cambios y datos con cambios simulados
datos_sin_drift = datos_originales.copy()
datos_con_drift = datos_originales.copy()

datos_con_drift["ingreso_mensual"] *= 1.8
datos_con_drift["monto_solicitado"] *= 1.5

def analizar_drift(datos_referencia, datos_nuevos, nombre):

    print("\n====================================")
    print("ANALISIS:", nombre)
    print("====================================")

    hay_drift = False

    for columna in datos_referencia.columns:

        estadistico, p_valor = ks_2samp(
            datos_referencia[columna],
            datos_nuevos[columna]
        )

        detectado = p_valor < UMBRAL

        if detectado:
            hay_drift = True

        resultado = "CAMBIO DETECTADO" if detectado else "SIN CAMBIO"

        print(f"\nVariable: {columna}")
        print(f"Estadistico KS: {estadistico:.4f}")
        print(f"Valor p: {p_valor:.6f}")
        print(f"Resultado: {resultado}")

    print("\n------------------------------------")

    if hay_drift:
        print("ALERTA: SE DETECTO DATA DRIFT")
    else:
        print("VALIDACION CORRECTA: SIN DATA DRIFT")

    return hay_drift


# Prueba 1: los datos originales deben pasar
resultado_original = analizar_drift(
    datos_originales,
    datos_sin_drift,
    "DATOS ORIGINALES"
)

# Prueba 2: los datos modificados deben generar alerta
resultado_modificado = analizar_drift(
    datos_originales,
    datos_con_drift,
    "DATOS CON CAMBIOS SIMULADOS"
)

print("\n====================================")
print("RESUMEN DE VALIDACION")
print("====================================")
print("Datos originales sin drift:", not resultado_original)
print("Datos modificados con drift:", resultado_modificado)

if not resultado_original and resultado_modificado:
    print("RESULTADO FINAL: PRUEBAS SUPERADAS")
else:
    print("RESULTADO FINAL: REVISAR VALIDACION")