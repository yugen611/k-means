from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==================================================
# 1. CONFIGURACION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "covtype.data"
METRICAS = ROOT / "results" / "metricas.csv"
CONFUSION = ROOT / "results" / "confusion.csv"
IMPORTANCIA = ROOT / "results" / "importancia_variables.csv"

FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

CLASES = list(range(1, 8))
PRED_COLS = [f"pred_{i}" for i in CLASES]


def guardar(fig, nombre):
    ruta = FIGURES / nombre
    fig.savefig(ruta, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Guardado:", ruta.name)


# ==================================================
# 2. CARGAR RESULTADOS FINALES
# ==================================================

print("\nCargando resultados...")

metricas = pd.read_csv(METRICAS)
confusion = pd.read_csv(CONFUSION)

# Seleccionar exclusivamente la corrida completa
metricas = metricas[
    np.isclose(metricas["sample_frac"], 1.0)
].copy()

confusion = confusion[
    np.isclose(confusion["sample_frac"], 1.0)
].copy()

if metricas.empty or confusion.empty:
    raise ValueError(
        "No se encontraron resultados sample_frac=1.0"
    )

modelos = metricas["model"].tolist()

print("Modelos:", modelos)


# ==================================================
# 3. FUNCION PARA OBTENER MATRIZ 7x7
# ==================================================

def obtener_matriz(nombre_modelo):

    datos = confusion[
        confusion["model"] == nombre_modelo
    ].copy()

    datos = datos.set_index("true_class")
    datos = datos.reindex(CLASES)

    if datos[PRED_COLS].isna().any().any():
        raise ValueError(
            f"Matriz incompleta para {nombre_modelo}"
        )

    return datos[PRED_COLS].to_numpy(dtype=int)


# ==================================================
# 4. DISTRIBUCION DE LAS SIETE CLASES
# ==================================================

print("\nGenerando distribucion de clases...")

# Mejor modelo por F1 macro
mejor_modelo = metricas.loc[
    metricas["f1_macro"].idxmax(), "model"
]

if DATA.exists():

    # Solo se leen Elevation y Cover_Type
    datos = pd.read_csv(
        DATA,
        header=None,
        usecols=[0, 54],
        dtype={0: "int32", 54: "uint8"}
    )

    datos.columns = ["Elevation", "Cover_Type"]

    if len(datos) != 581012:
        raise ValueError(
            "El dataset no tiene 581012 filas"
        )

    conteos = (
        datos["Cover_Type"]
        .value_counts()
        .reindex(CLASES, fill_value=0)
    )

    titulo = (
        "Distribucion de clases en el dataset completo"
    )

    # ==============================================
    # 5. ELEVACION POR CLASE
    # ==============================================

    print("Generando elevacion por clase...")

    elevaciones = [
        datos.loc[
            datos["Cover_Type"] == clase,
            "Elevation"
        ].to_numpy()
        for clase in CLASES
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    # CORRECCION: tick_labels en lugar de labels
    ax.boxplot(
        elevaciones,
        tick_labels=CLASES,
        showfliers=False
    )

    ax.set_title(
        "Distribucion de elevacion por clase"
    )
    ax.set_xlabel("Clase de cobertura forestal")
    ax.set_ylabel("Elevacion (metros)")

    fig.tight_layout()
    guardar(fig, "elevacion_por_clase.png")

    # Liberar memoria
    del datos
    del elevaciones

else:

    # Alternativa: distribución de la partición de prueba
    matriz_base = obtener_matriz(mejor_modelo)

    conteos = pd.Series(
        matriz_base.sum(axis=1),
        index=CLASES
    )

    titulo = (
        "Distribucion de clases en la particion de prueba"
    )

    print(
        "No se encontro covtype.data. "
        "La distribucion sera la de los datos de prueba."
    )


fig, ax = plt.subplots(figsize=(9, 5))

barras = ax.bar(
    conteos.index.astype(str),
    conteos.values
)

ax.set_title(titulo)
ax.set_xlabel("Clase")
ax.set_ylabel("Numero de registros")

for barra in barras:

    valor = int(barra.get_height())

    ax.text(
        barra.get_x() + barra.get_width() / 2,
        valor,
        f"{valor:,}",
        ha="center",
        va="bottom",
        fontsize=8
    )

fig.tight_layout()
guardar(fig, "distribucion_clases.png")


# ==================================================
# 6. COMPARACION DE ACCURACY Y F1
# ==================================================

print("\nGenerando comparacion de metricas...")

columnas_metricas = [
    "accuracy",
    "f1_macro",
    "f1_weighted"
]

x = np.arange(len(metricas))
ancho = 0.24

fig, ax = plt.subplots(figsize=(10, 5))

for i, columna in enumerate(columnas_metricas):

    ax.bar(
        x + (i - 1) * ancho,
        metricas[columna],
        ancho,
        label=columna
    )

ax.set_xticks(x)
ax.set_xticklabels(
    metricas["model"],
    rotation=20
)

ax.set_ylim(0, 1)
ax.set_ylabel("Puntuacion")
ax.set_title(
    "Comparacion del rendimiento de los modelos"
)
ax.legend()

fig.tight_layout()
guardar(fig, "comparacion_modelos.png")


# ==================================================
# 7. TIEMPOS DE EJECUCION
# ==================================================

print("\nGenerando tiempos de ejecucion...")

fig, ax = plt.subplots(figsize=(9, 5))

barras = ax.bar(
    metricas["model"],
    metricas["total_model_time_s"]
)

ax.set_title("Tiempo total por modelo")
ax.set_xlabel("Modelo")
ax.set_ylabel("Segundos")

ax.tick_params(
    axis="x",
    rotation=20
)

for barra in barras:

    valor = barra.get_height()

    ax.text(
        barra.get_x() + barra.get_width() / 2,
        valor,
        f"{valor:.2f}",
        ha="center",
        va="bottom"
    )

fig.tight_layout()
guardar(fig, "tiempos_modelos.png")


# ==================================================
# 8. MATRICES DE CONFUSION
# ==================================================

print("\nGenerando matrices de confusion...")

for modelo in modelos:

    cm = obtener_matriz(modelo)

    fig, ax = plt.subplots(figsize=(8, 7))

    imagen = ax.imshow(
        cm,
        cmap="Blues"
    )

    ax.set_title(
        f"Matriz de confusion: {modelo}"
    )

    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")

    ax.set_xticks(range(7))
    ax.set_yticks(range(7))

    ax.set_xticklabels(CLASES)
    ax.set_yticklabels(CLASES)

    for i in range(7):
        for j in range(7):

            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                fontsize=7
            )

    fig.colorbar(imagen, ax=ax)
    fig.tight_layout()

    nombre = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        modelo
    )

    guardar(
        fig,
        f"matriz_confusion_{nombre}.png"
    )


# ==================================================
# 9. RECALL POR CLASE
# ==================================================

print("\nGenerando recall por clase...")

recalls = {}

for modelo in modelos:

    cm = obtener_matriz(modelo)

    totales = cm.sum(axis=1)

    recall = np.divide(
        np.diag(cm),
        totales,
        out=np.zeros(7, dtype=float),
        where=totales != 0
    )

    recalls[modelo] = recall


df_recall = pd.DataFrame(
    recalls,
    index=CLASES
)

df_recall.index.name = "clase"

df_recall.to_csv(
    ROOT / "results" / "recall_por_clase.csv"
)

fig, ax = plt.subplots(figsize=(10, 5))

df_recall.plot(
    kind="bar",
    ax=ax
)

ax.set_title(
    "Recall por clase y modelo"
)

ax.set_xlabel("Clase real")
ax.set_ylabel("Recall")
ax.set_ylim(0, 1)

ax.legend(
    title="Modelo"
)

fig.tight_layout()
guardar(fig, "recall_por_clase.png")


# ==================================================
# 10. IMPORTANCIA DE VARIABLES (SI EXISTE)
# ==================================================

if IMPORTANCIA.exists():

    print(
        "\nGenerando importancia de variables..."
    )

    imp = pd.read_csv(IMPORTANCIA)

    requeridas = {
        "feature",
        "importance",
        "model"
    }

    if not requeridas.issubset(imp.columns):

        raise ValueError(
            "importancia_variables.csv debe tener "
            "model, feature e importance."
        )

    # Mejor modelo por F1 macro
    seleccionado = imp[
        imp["model"] == mejor_modelo
    ].copy()

    seleccionado = seleccionado.sort_values(
        "importance",
        ascending=True
    ).tail(15)

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.barh(
        seleccionado["feature"],
        seleccionado["importance"]
    )

    ax.set_title(
        f"Importancia de variables: {mejor_modelo}"
    )

    ax.set_xlabel("Importancia")
    ax.set_ylabel("Variable")

    fig.tight_layout()

    guardar(
        fig,
        "importancia_variables.png"
    )

else:

    print(
        "\nNo existe importancia_variables.csv. "
        "Se omite este grafico."
    )


# ==================================================
# 11. TERMINAR
# ==================================================

print("\n======================================")
print("GENERACION DE GRAFICOS FINALIZADA")
print("Directorio:", FIGURES)
print("======================================")
