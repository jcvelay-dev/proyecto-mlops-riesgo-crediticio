import random
import mlflow
import mlflow.sklearn
import numpy as np

from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

# Configuración reproducible
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

N = 3000

# Generación de datos
ingreso_mensual = np.random.gamma(4.0, 400.0, N) + 300
deuda_actual = np.random.gamma(2.0, 900.0, N)
antiguedad_laboral = np.random.exponential(5.0, N).clip(0, 35)
monto_solicitado = np.random.gamma(2.5, 2200.0, N) + 500
plazo_meses = np.random.choice([6, 12, 18, 24, 36, 48, 60], N)

cuota_mensual = monto_solicitado / plazo_meses
carga = (deuda_actual * 0.04 + cuota_mensual) / ingreso_mensual
score_riesgo = (
    2.2 * carga
    - 0.06 * antiguedad_laboral
    + np.random.normal(0, 0.35, N)
)
y = (score_riesgo > 0.55).astype(int)

X = np.column_stack([
    ingreso_mensual,
    deuda_actual,
    antiguedad_laboral,
    monto_solicitado,
    plazo_meses
])

nombres_variables = [
    "ingreso_mensual",
    "deuda_actual",
    "antiguedad_laboral",
    "monto_solicitado",
    "plazo_meses"
]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=SEED,
    stratify=y
)

# Conexión con MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Riesgo_Crediticio")

# Cinco entrenamientos diferentes
configuraciones = [
    {"n_estimators": 100, "max_depth": 5},
    {"n_estimators": 150, "max_depth": 10},
    {"n_estimators": 200, "max_depth": 15},
    {"n_estimators": 250, "max_depth": 8},
    {"n_estimators": 300, "max_depth": None}
]

for numero, parametros in enumerate(configuraciones, start=1):

    with mlflow.start_run(run_name=f"Entrenamiento_{numero}"):

        modelo = RandomForestClassifier(
            **parametros,
            random_state=SEED
        )

        modelo.fit(X_train, y_train)

        predicciones = modelo.predict(X_test)

        accuracy = accuracy_score(y_test, predicciones)
        precision = precision_score(y_test, predicciones, zero_division=0)
        recall = recall_score(y_test, predicciones, zero_division=0)
        f1 = f1_score(y_test, predicciones, zero_division=0)

        mlflow.log_params(parametros)
        mlflow.log_param("semilla", SEED)
        mlflow.log_param("registros", N)
        mlflow.log_param("variables", len(nombres_variables))
        mlflow.log_param("test_size", 0.30)

        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        firma = infer_signature(X_train, modelo.predict(X_train))

        mlflow.sklearn.log_model(
            sk_model=modelo,
            name="modelo_crediticio",
            signature=firma,
            input_example=X_train[:5],
            registered_model_name="ModeloRiesgoCrediticio"
        )

        print(
            f"Entrenamiento {numero}: "
            f"Accuracy={accuracy:.4f} | "
            f"Precision={precision:.4f} | "
            f"Recall={recall:.4f} | "
            f"F1={f1:.4f}"
        )

print("\nLos cinco entrenamientos finalizaron.")
print("Revisa los resultados en la interfaz de MLflow.")