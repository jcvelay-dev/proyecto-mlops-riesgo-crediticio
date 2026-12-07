
import random
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import accuracy_score, f1_score

# Configuracion inicial
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# Cargar el modelo entrenado
modelo = joblib.load("modelo_credito.joblib")

N = 3000

# Generar datos con las mismas caracteristicas del entrenamiento
ingreso = np.random.gamma(4.0, 400.0, N) + 300
deuda = np.random.gamma(2.0, 900.0, N)
antiguedad = np.random.exponential(5.0, N).clip(0, 35)
monto = np.random.gamma(2.5, 2200.0, N) + 500
plazo = np.random.choice([6, 12, 18, 24, 36, 48, 60], N)

X = np.column_stack([
    ingreso,
    deuda,
    antiguedad,
    monto,
    plazo
])

# Calcular la carga financiera
cuota = monto / plazo
carga = (deuda * 0.04 + cuota) / ingreso

# Regla original
score_original = (
    2.2 * carga
    - 0.06 * antiguedad
    + np.random.normal(0, 0.35, N)
)
y_original = (score_original > 0.55).astype(int)

# Nueva regla: simula un cambio en el comportamiento de los clientes
score_nuevo = (
    -1.5 * carga
    + 0.10 * antiguedad
    + np.random.normal(0, 0.35, N)
)
y_nuevo = (score_nuevo > -0.55).astype(int)

# Dividir los datos en tres lotes
grupos = np.array_split(np.arange(N), 3)

# Simular retraso de un lote en la recepcion de etiquetas
cola_etiquetas = []

resultados = []

print("\n======================================")
print("ANALISIS DE CONCEPT DRIFT")
print("======================================")
print("Retraso simulado de etiquetas: 1 lote")
print("Umbral de alerta: Accuracy menor a 70%")

for i, indices in enumerate(grupos):

    X_lote = X[indices]

    if i == 0:
        y_real = y_original[indices]
    else:
        y_real = y_nuevo[indices]

    # Guardar el lote hasta que sus etiquetas esten disponibles
    cola_etiquetas.append((i + 1, X_lote, y_real))

    print(f"\nLote {i + 1} recibido.")
    print("Etiquetas pendientes de confirmacion.")

    # Las etiquetas llegan con un lote de retraso
    if len(cola_etiquetas) > 1:

        numero_lote, X_eval, y_eval = cola_etiquetas.pop(0)

        predicciones = modelo.predict(X_eval)

        accuracy = accuracy_score(y_eval, predicciones)
        f1 = f1_score(y_eval, predicciones, zero_division=0)

        resultados.append({
            "lote": numero_lote,
            "accuracy": accuracy,
            "f1": f1
        })

        print(f"\nEvaluacion del Lote {numero_lote}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-score: {f1:.4f}")

# Procesar el ultimo lote cuando llegan sus etiquetas
while cola_etiquetas:

    numero_lote, X_eval, y_eval = cola_etiquetas.pop(0)

    predicciones = modelo.predict(X_eval)

    accuracy = accuracy_score(y_eval, predicciones)
    f1 = f1_score(y_eval, predicciones, zero_division=0)

    resultados.append({
        "lote": numero_lote,
        "accuracy": accuracy,
        "f1": f1
    })

    print(f"\nEtiquetas recibidas del Lote {numero_lote}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-score: {f1:.4f}")

# Ordenar resultados por lote
resultados.sort(key=lambda x: x["lote"])

print("\n======================================")
print("RESULTADO FINAL")
print("======================================")

alertas = 0

for r in resultados:
    print(
        f"Lote {r['lote']} | "
        f"Accuracy: {r['accuracy']:.4f} | "
        f"F1-score: {r['f1']:.4f}"
    )

    if r["accuracy"] < 0.70:
        alertas += 1

# Criterio de reentrenamiento
if alertas >= 2:
    print("\nALERTA: Se recomienda evaluar un reentrenamiento.")
    print("El rendimiento estuvo por debajo del umbral en dos o mas lotes.")
else:
    print("\nEl criterio de reentrenamiento no se ha activado.")

# Crear grafica
lotes = [r["lote"] for r in resultados]
accuracy = [r["accuracy"] for r in resultados]
f1 = [r["f1"] for r in resultados]

plt.figure(figsize=(9, 5))

plt.plot(lotes, accuracy, marker="o", label="Accuracy")
plt.plot(lotes, f1, marker="s", label="F1-score")
plt.axhline(y=0.70, linestyle="--", label="Umbral de alerta (70%)")

plt.title("Deteccion de Concept Drift")
plt.xlabel("Lote de evaluacion")
plt.ylabel("Resultado")
plt.xticks(lotes)
plt.ylim(0, 1)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("concept_drift.png", dpi=150)
plt.show()

print("\nGrafica guardada como concept_drift.png")
print("ANALISIS FINALIZADO")
