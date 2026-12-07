# PROYECTO ML-Ops – MODELO DE RIESGO CREDITICIO

## 1. Objetivo del proyecto

El objetivo fue desarrollar un modelo que permita identificar si una persona que solicita un crédito puede cumplir con sus pagos o presentar riesgo de morosidad.

También se trabajó para que el modelo pueda utilizarse mediante una API y ejecutarse en contenedores Docker y Kubernetes.

## 2. Entrenamiento del modelo

Se trabajó con un conjunto de 3.000 registros y cinco variables:

- Ingreso mensual.
- Deuda actual.
- Antigüedad laboral.
- Monto solicitado.
- Plazo en meses.

Se utilizó una semilla fija (42) para mantener la reproducibilidad. Los datos se dividieron en 70 % para entrenamiento y 30 % para prueba.

Se utilizó Random Forest y se realizaron cinco ejecuciones con diferentes configuraciones para comparar sus resultados.

## 3. Seguimiento y registro con MLflow

Se utilizó MLflow para registrar las ejecuciones, sus parámetros y resultados.

Se registraron cinco versiones del modelo con el nombre ModeloRiesgoCrediticio.

La versión 4 fue seleccionada mediante el alias champion, por presentar el mejor resultado de accuracy entre las cinco ejecuciones.

La API utiliza el modelo registrado mediante ese alias.

## 4. Servicio de predicción

Se desarrolló una API con FastAPI para recibir datos y devolver una predicción sobre el riesgo de morosidad.

El servicio cuenta con los siguientes endpoints:

- /health: verifica el estado del servicio.
- /predecir: realiza una predicción.

## 5. Docker

Se preparó un Dockerfile para construir la imagen del servicio.

Se definieron las dependencias del proyecto en requirements.txt y se ejecutó la API dentro de un contenedor.

## 6. Kubernetes

Se desplegó el servicio en Kubernetes mediante un Deployment y un Service.

Se realizaron las siguientes pruebas:

- Ejecución de cinco réplicas.
- Distribución de solicitudes entre los Pods.
- Eliminación de un Pod y comprobación de su reemplazo automático.
- Escalamiento de tres a cinco réplicas.

Las evidencias de estas pruebas se encuentran en la carpeta EVIDENCIAS_MLOPS.

## 7. Detección de Data Drift

Se compararon los datos originales con datos nuevos utilizando la prueba estadística Kolmogorov-Smirnov (KS).

Se estableció un nivel de significancia de 0,05.

Con los datos originales no se detectaron cambios. Al utilizar datos modificados, se detectaron variaciones en ingreso_mensual y monto_solicitado.

El resultado confirmó que el mecanismo identifica cambios en la distribución de los datos.

## 8. Detección de Concept Drift

Se evaluó el comportamiento del modelo mediante tres lotes de datos.

Se simuló un retraso de un lote en la recepción de etiquetas para representar que las respuestas reales pueden llegar después de las predicciones.

Se estableció una alerta cuando la precisión (accuracy) es inferior al 70 %.

Los resultados mostraron una caída del rendimiento en los lotes 2 y 3, por lo que se generó una recomendación de evaluar el reentrenamiento.

La gráfica y los resultados se encuentran en EVIDENCIAS_MLOPS.

## 9. Organización de archivos

PROYECTO:
Contiene los archivos de entrenamiento, API, Docker, Kubernetes y detección de cambios.

EVIDENCIAS:
Contiene capturas de las pruebas de la API y otras actividades.

EVIDENCIAS_MLOPS:
Contiene los registros de las pruebas de Kubernetes, Data Drift y Concept Drift, además de la gráfica correspondiente.

## 10. Conclusión

Durante esta práctica se desarrolló el proceso de entrenamiento, seguimiento y registro de un modelo de riesgo crediticio. También se preparó un servicio de predicción con Docker y se desplegó en Kubernetes.

Finalmente, se realizaron pruebas de balanceo, escalamiento, recuperación automática y detección de cambios en los datos y en el rendimiento del modelo.

El trabajo permitió comprender cómo llevar un modelo desde su entrenamiento hasta su ejecución y seguimiento en un entorno de despliegue.
