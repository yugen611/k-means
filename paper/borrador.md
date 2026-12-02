# Paralelización del Algoritmo K-Means con OpenMP sobre el Dataset Covertype

## 1. Introducción
El algoritmo K-Means es un método clásico de agrupamiento no supervisado que particiona $N$ observaciones en $K$ clústeres minimizando la distancia euclidiana al cuadrado respecto al centroide de cada grupo. En conjuntos de datos de tamaño moderado-grande como **Covertype** (`581,012` registros y `54` atributos numéricos/binarios), el cálculo repetitivo de distancias y la actualización de centroides a lo largo de múltiples iteraciones concentran la mayor parte del costo computacional, lo que hace atractivo paralelizar la asignación de puntos mediante **OpenMP** en arquitecturas multinúcleo de memoria compartida.

## 2. Entorno experimental y conjunto de datos
Los experimentos se ejecutaron en un equipo con sistema operativo Linux Mint, compilador `g++ 13.3.0` con optimización `-O2` y soporte `-fopenmp`, sobre un procesador de 4 núcleos (`CPU(s): 0-3`, 1 socket, 1 nodo NUMA) y aproximadamente `6.7 GiB` de memoria RAM (`~4.3 GiB` disponibles al inicio y `2.0 GiB` de swap).

Se utilizó el archivo `covtype.data` (`72M`), compuesto por `581,012` filas y `55` columnas (`54` características predictoras —10 continuas y 44 binarias— más la etiqueta de clase `Cover_Type`). En todas las pruebas se fijaron `K = 7` clústeres, `max_iter = 20` iteraciones y la misma inicialización determinista de centroides para comparar directamente la versión secuencial (`src/kmeans_seq.cpp`) y la versión paralela con OpenMP (`src/kmeans_omp.cpp`), donde cada hilo acumula sumas y conteos locales antes de fusionarlos en los acumuladores globales.

## 3. Resultados de rendimiento
En la ejecución secuencial base (`src/kmeans_seq.cpp`), el algoritmo completó las 20 iteraciones en **10.1832 s** (y **11.0099 s** en la medición con 1 hilo de `src/kmeans_omp.cpp`). Al variar el número de hilos mediante `OMP_NUM_THREADS` en `src/kmeans_omp.cpp`, se obtuvieron los siguientes resultados:

| Hilos | Tiempo (s) | Speedup vs. 1 hilo | Eficiencia |
| :---: | :---: | :---: | :---: |
| 1 | 11.0099 | 1.00x | 100.0% |
| 2 | 5.9353 | 1.85x | 92.7% |
| 4 | 4.5751 | 2.41x | 60.2% |

La distribución final de puntos asignados a cada clúster tras 20 iteraciones fue idéntica en ambas implementaciones:
- **Clúster 0:** 40,567 puntos
- **Clúster 1:** 23,454 puntos
- **Clúster 2:** 79,254 puntos
- **Clúster 3:** 57,540 puntos
- **Clúster 4:** 139,445 puntos
- **Clúster 5:** 166,199 puntos
- **Clúster 6:** 74,553 puntos

## 4. Análisis y discusión
Pasar de 1 a 2 hilos logra un *speedup* de **1.85x** con una eficiencia del **92.7%**, aprovechando casi en su totalidad el paralelismo adicional. Al escalar a 4 hilos, el tiempo de ejecución continúa reduciéndose hasta **4.5751 s** (*speedup* de **2.41x**), pero la eficiencia desciende al **60.2%**. Este comportamiento es habitual en cargas con lectura intensiva de memoria (`581,012 × 54` valores en `double`) y sincronización por iteración al consolidar acumuladores locales.

## 5. Conclusiones y trabajo futuro
La paralelización con OpenMP en C++ redujo el tiempo de ejecución del algoritmo K-Means sobre Covertype manteniendo exactamente los mismos resultados de agrupamiento. Como trabajo futuro, se pueden explorar variantes como `schedule(dynamic)` o `guided`, inicialización K-Means++, normalización de atributos para evaluar la calidad del agrupamiento frente a las clases reales, o pruebas con distintos valores de `K` e iteraciones.
