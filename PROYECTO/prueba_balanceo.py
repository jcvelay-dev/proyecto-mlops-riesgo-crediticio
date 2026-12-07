import requests
from collections import Counter

url = "http://modelo-riesgo-service:8000/predecir"

datos = {
    "ingreso_mensual": 5000,
    "deuda_actual": 1000,
    "antiguedad_laboral": 5,
    "monto_solicitado": 10000,
    "plazo_meses": 24
}

resultados = []

for i in range(30):
    respuesta = requests.post(url, json=datos, timeout=10)
    pod = respuesta.json()["pod"]
    resultados.append(pod)
    print(f"Solicitud {i+1}: {pod}")

print("\nRESUMEN DE RESPUESTAS:")
for pod, cantidad in Counter(resultados).items():
    print(f"{pod}: {cantidad} solicitudes")