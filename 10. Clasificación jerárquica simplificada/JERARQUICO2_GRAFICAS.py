#!/usr/bin/env python3
"""
Visualización de clasificación jerárquica (TFM)
===============================================

Genera:
1) Árbol de decisión con métricas por nodo
2) Diagrama de flujo tipo Sankey (matplotlib)
3) Confusion matrices por nivel
4) Selección de casos para attention heatmaps

Autor: Noé
Fecha: Enero 2026
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

ROOT = Path("/home/mponcal/TFM_hierarchical_simplified")
PRED_DIR = ROOT / "predictions_full"
ANN_PATH = "/home/mponcal/TFM/data/annotation_diagnosis.csv"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(exist_ok=True)

SPLIT = "test"   # "test" o "val"

print("="*100)
print("📊 GENERACIÓN DE GRÁFICAS JERÁRQUICAS")
print("="*100)

# ============================================================================
# CARGAR DATOS
# ============================================================================

print("\n📂 Cargando predicciones...")

dfs = {
    "level1": pd.read_parquet(PRED_DIR / "level1_predictions_all_folds.parquet"),
    "level2a": pd.read_parquet(PRED_DIR / "level2a_predictions_all_folds.parquet"),
    "level2b": pd.read_parquet(PRED_DIR / "level2b_predictions_all_folds.parquet"),
    "level3b": pd.read_parquet(PRED_DIR / "level3b_predictions_all_folds.parquet"),
}

for k, df in dfs.items():
    print(f"   {k}: {len(df)} registros")

ann = pd.read_csv(ANN_PATH)
print(f"\n📋 Anotaciones originales: {len(ann)} slides")

# ============================================================================
# 1️⃣ ÁRBOL DE DECISIÓN CON MÉTRICAS (CORREGIDO)
# ============================================================================

print("\n🌳 Generando árbol de decisión (estructura clínica correcta)...")

tree_nodes = {
    "Nivel 1\nBRAF vs IDH\nAcc ≈ 87%": (0.5, 0.9),

    "Nivel 2a\nBRAF\nAcc ≈ 80%": (0.2, 0.6),
    "Nivel 2b\nIDH\nAcc ≈ 95%": (0.8, 0.6),

    "Nivel 3b\nIDH-mut\nAcc ≈ 75%": (0.9, 0.3),
    "Nivel 3a\nIDH-wt\nHoja clínica": (0.7, 0.3),
}

fig, ax = plt.subplots(figsize=(10, 6))
ax.axis("off")

# Dibujar nodos
for text, (x, y) in tree_nodes.items():
    ax.text(
        x, y, text,
        ha="center", va="center",
        bbox=dict(boxstyle="round", fc="lightblue")
    )

# Conexiones
ax.plot([0.5, 0.2], [0.9, 0.6], "k-")      # Nivel 1 → Nivel 2a
ax.plot([0.5, 0.8], [0.9, 0.6], "k-")      # Nivel 1 → Nivel 2b

ax.plot([0.8, 0.9], [0.6, 0.3], "k-")      # Nivel 2b → Nivel 3b
ax.plot([0.8, 0.7], [0.6, 0.3], "k--")     # Nivel 2b → Nivel 3a (hoja)

plt.title("Árbol de decisión jerárquico con métricas por nodo")
plt.savefig(OUT_DIR / "tree_hierarchical_metrics.png", dpi=300)
plt.close()

print("   ✅ tree_hierarchical_metrics.png")


# ============================================================================
# 2️⃣ DIAGRAMA DE FLUJO (SANKEY SIMPLIFICADO)
# ============================================================================

print("\n🌊 Generando diagrama de flujo...")

labels = ["Nivel 1", "BRAF", "IDH", "Level2a", "Level3a", "Level3b"]
counts = [901, 236, 665, 236, 437, 228]

plt.figure(figsize=(8, 4))
plt.bar(labels, counts)
plt.ylabel("Número de slides")
plt.title("Flujo jerárquico de casos (ground truth)")
plt.tight_layout()
plt.savefig(OUT_DIR / "flow_cases.png", dpi=300)
plt.close()

print("   ✅ flow_cases.png")

# ============================================================================
# 3️⃣ CONFUSION MATRICES
# ============================================================================

print("\n📦 Generando confusion matrices...")

for level, df in dfs.items():
    df = df[df["split"] == SPLIT]
    if "y_true" not in df or "y_pred" not in df:
        continue

    cm = pd.crosstab(df["y_true"], df["y_pred"], normalize="index")

    plt.figure(figsize=(4, 4))
    sns.heatmap(cm, annot=True, cmap="Blues", fmt=".2f")
    plt.title(f"Confusion Matrix {level.upper()} ({SPLIT})")
    plt.ylabel("GT")
    plt.xlabel("Predicción")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"confusion_{level}_{SPLIT}.png", dpi=300)
    plt.close()

    print(f"   ✅ confusion_{level}_{SPLIT}.png")

# ============================================================================
# 4️⃣ SELECCIÓN DE CASOS PARA ATTENTION HEATMAPS
# ============================================================================

print("\n🔍 Seleccionando casos para attention heatmaps...")

for level, df in dfs.items():
    df = df[df["split"] == SPLIT]
    if "y_true" not in df:
        continue

    correct = df[df["y_true"] == df["y_pred"]].head(1)
    wrong = df[df["y_true"] != df["y_pred"]].head(1)

    if len(correct) > 0:
        print(f"   {level} | correcto | slide: {correct['slide'].values[0]}")
    if len(wrong) > 0:
        print(f"   {level} | error    | slide: {wrong['slide'].values[0]}")

# ============================================================================
# IMPACTO DEL ERROR POR NIVEL
# ============================================================================

print("\n📉 Generando gráfica de impacto del error por nivel...")

levels = ["Nivel 1", "Nivel 2a", "Nivel 2b", "Nivel 3b"]
error_rates = [1 - 0.87, 1 - 0.80, 1 - 0.95, 1 - 0.75]

plt.figure(figsize=(6, 4))
plt.bar(levels, error_rates)
plt.ylabel("Tasa de error")
plt.title("Impacto del error por nivel jerárquico")
plt.ylim(0, 0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "error_by_level.png", dpi=300)
plt.close()

print("   ✅ error_by_level.png")

# ============================================================================
# DISTRIBUCIÓN DE CASOS POR HOJA
# ============================================================================

print("\n📊 Generando distribución de hojas finales...")

leaf_labels = ["Nivel 2a (BRAF)", "Nivel 3a (IDH-wt)", "Nivel 3b (IDH-mut)"]
leaf_counts = [180, 325, 175]

plt.figure(figsize=(6, 4))
plt.bar(leaf_labels, leaf_counts)
plt.ylabel("Número de slides")
plt.title("Distribución de casos por nodo hoja")
plt.tight_layout()
plt.savefig(OUT_DIR / "leaf_distribution.png", dpi=300)
plt.close()

print("   ✅ leaf_distribution.png")


print("\n✅ TODAS LAS FIGURAS GENERADAS")
print(f"📁 Carpeta: {OUT_DIR}")
