# Pipeline Ligero y Evaluación de Modelos Escalables sobre el Dataset Forest CoverType en Linux Mint

## Resumen
Este trabajo presenta un flujo experimental ligero y reproducible para la clasificación multiclase del conjunto de datos *Forest CoverType* (`581,012` instancias, `54` atributos cartográficos y `7` clases de cobertura forestal) en un entorno Linux de recursos limitados. Para evitar saturación de memoria y cómputo, se emplearon tipos numéricos compactos (`float32` y `uint8`), partición estratificada 80/20 (`random_state=42`), validación inicial sobre una submuestra estratificada del 10% y entrenamiento controlado (`n_jobs=2`) sobre el 100% de los datos. Se evaluaron `SGDClassifier`, `DecisionTreeClassifier` (`max_depth=20`), `RandomForestClassifier` (`max_depth=20`, `n_estimators=50`) e `HistGradientBoostingClassifier`, exportando métricas de desempeño y matrices de confusión para su análisis comparativo.

## I. Introducción
La clasificación de tipos de cobertura forestal a partir de variables cartográficas y edáficas es relevante para la gestión ambiental y el monitoreo territorial. El conjunto de datos *CoverType*, originado sobre el Bosque Nacional Roosevelt en Colorado y popularizado en el trabajo de referencia de Blackard y Dean, reúne `581,012` observaciones con `54` características predictoras y `7` clases objetivo (*Cover_Type* del 1 al 7).

Entrenar múltiples modelos sobre más de medio millón de registros en equipos portátiles convencionales exige cuidar tanto el consumo de memoria RAM como el tiempo de ejecución. Con el fin de mantener una ejecución fluida y reproducible entre entornos Linux sin dependencias pesadas, se diseñó un pipeline modular en Python (`numpy`, `pandas`, `scikit-learn` y `matplotlib`) orientado a eficiencia en memoria y control de concurrencia.

## II. Dataset y Preprocesamiento
El archivo `covtype.data` contiene `581,012` filas y `55` columnas sin cabecera: `10` variables cuantitativas continuas (elevación, orientación, pendiente, distancias hidrológicas/viales/de puntos de ignición, sombreado en tres horarios y distancia horizontal a puntos de ignición), `44` indicadores binarios (`4` áreas silvestres y `40` tipos de suelo) y la etiqueta de clase `Cover_Type` con valores enteros del `1` al `7`.

Para reducir la huella en memoria respecto a representaciones por defecto, las `10` variables continuas se cargaron como `float32` y tanto los `44` indicadores binarios como la variable objetivo se almacenaron como `uint8`, logrando que la matriz de características y etiquetas del dataset completo ocupe `120.24 MB` en memoria (`12.02 MB` en la muestra del 10%). Asimismo, se aplicó una división estratificada 80/20 (`test_size=0.2`, `stratify=y`, `random_state=42`) para conservar las proporciones originales de las 7 clases en entrenamiento y prueba.

## III. Metodología Experimental y Optimización de Recursos
Los experimentos se ejecutaron en una estación con Linux Mint utilizando un entorno virtual Python (`.venv`) con `numpy`, `pandas`, `scikit-learn` y `matplotlib`, fijando `n_jobs=2` para evitar saturación térmica o de CPU durante el entrenamiento. Como buena práctica de ingeniería experimental, primero se validó el script `src/entrenar.py` sobre una muestra estratificada del `10%` (`58,101` filas, tiempo total de `30.40 s`) y posteriormente se realizó la corrida completa al `100%` (`581,012` filas, tiempo total de `215.89 s`).

Se seleccionaron cuatro clasificadores escalables y de consumo controlado:
1. `SGDClassifier` (pérdida logarítmica con `StandardScaler` en pipeline, `max_iter=500`, `random_state=42`).
2. `DecisionTreeClassifier` (`max_depth=20`, `random_state=42`).
3. `RandomForestClassifier` (`n_estimators=50`, `max_depth=20`, `n_jobs=2`, `random_state=42`).
4. `HistGradientBoostingClassifier` (`max_iter=100`, `random_state=42`).

Para cada modelo se registraron *Accuracy*, *F1-score macro*, *F1-score ponderado*, tiempos de entrenamiento y predicción en `results/metricas.csv`, así como la matriz de confusión por clase (1 a 7) en `results/confusion.csv`, sirviendo como insumo directo para la generación de gráficos y el análisis comparativo final.
