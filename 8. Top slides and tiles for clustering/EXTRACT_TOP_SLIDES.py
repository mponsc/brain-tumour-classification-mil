#!/usr/bin/env python3
"""
[EXPLICABILIDAD - PASO 1]
Selecciona slides de Glioblastoma (IDH-wildtype) correctamente clasificadas
para extracción de tiles por atención (modelo GUI).
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np

# =====================================================
# CONFIGURACIÓN
# =====================================================
MIL_OUTDIR = Path(
    "/home/mponcal/TFM/TFM_project/models/mil_retccl_cv_diagnosis_17classes_GUI"
)

PREDICTIONS_FILE = MIL_OUTDIR / "predictions_complete_cv_retccl.parquet"
OUTDIR = MIL_OUTDIR / "clinical_explainability"
OUTDIR.mkdir(parents=True, exist_ok=True)

TARGET_CLASS_ID = 8  # Glioblastoma, IDH-wildtype
TARGET_CLASS_NAME = "Glioblastoma, IDH-wildtype"

SPLIT = "val"
CONF_THRESHOLD = 0.80
MAX_SLIDES_PER_FOLD = 5

# =====================================================
# CARGAR PREDICCIONES
# =====================================================
print("=" * 90)
print("🧠 EXPLICABILIDAD | SELECCIÓN DE SLIDES (GBM)")
print("=" * 90)

print(f"📄 Cargando predicciones: {PREDICTIONS_FILE}")
df = pd.read_parquet(PREDICTIONS_FILE)

print(f"✅ Registros totales: {len(df)}")

# =====================================================
# DETECTAR COLUMNAS DE PROBABILIDAD
# =====================================================
prob_cols = [c for c in df.columns if c.startswith("y_pred") and c[6:].isdigit()]

if len(prob_cols) == 0:
    raise RuntimeError("❌ No se encontraron columnas de probabilidad y_pred*")

prob_cols = sorted(prob_cols, key=lambda x: int(x[6:]))

# =====================================================
# CALCULAR y_pred y confidence
# =====================================================
df["y_pred"] = df[prob_cols].values.argmax(axis=1)
df["confidence"] = df[prob_cols].values.max(axis=1)

# =====================================================
# FILTRADO PRINCIPAL
# =====================================================
df_gbm = df[
    (df["split"] == SPLIT) &
    (df["y_true"] == TARGET_CLASS_ID) &
    (df["y_pred"] == TARGET_CLASS_ID) &
    (df["confidence"] >= CONF_THRESHOLD)
].copy()

print(f"\n🎯 Clase objetivo : {TARGET_CLASS_NAME} (ID {TARGET_CLASS_ID})")
print(f"🎯 Split          : {SPLIT}")
print(f"🎯 Confianza ≥    : {CONF_THRESHOLD}")

print(f"\n✅ Slides GBM correctas encontradas: {len(df_gbm)}")

if len(df_gbm) == 0:
    raise RuntimeError("❌ No hay slides que cumplan los criterios")

# =====================================================
# SELECCIÓN POR FOLD (TOP-K)
# =====================================================
selected = []

for fold in sorted(df_gbm["fold"].unique()):
    df_fold = df_gbm[df_gbm["fold"] == fold] \
        .sort_values("confidence", ascending=False) \
        .head(MAX_SLIDES_PER_FOLD)

    print(
        f"   Fold {fold}: "
        f"{len(df_fold)} slides seleccionadas "
        f"(confianza máx: {df_fold['confidence'].max():.3f})"
    )

    selected.append(df_fold)

df_sel = pd.concat(selected, ignore_index=True)

# =====================================================
# GUARDAR RESULTADO
# =====================================================
out_csv = OUTDIR / "selected_slides_GBM_GUI.csv"
df_sel.to_csv(out_csv, index=False)

print("\n💾 Guardado:")
print(f"   {out_csv}")
print(f"   Total slides seleccionadas: {len(df_sel)}")

print("\n✅ PASO 1 COMPLETADO")
print("=" * 90)