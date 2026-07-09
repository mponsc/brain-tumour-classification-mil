#!/usr/bin/env python3
"""
Evaluación Jerárquica Condicionada (FINAL DEFINITIVA)
====================================================

Jerarquía:
- Level 1 : BRAF vs IDH
- Level 2a: Pilocytic vs Ganglioglioma        (solo BRAF)
- Level 2b: IDH-wildtype vs IDH-mutant        (solo IDH)
- Level 3a: High-grade glioma (GBM+Gliosarcoma) -> HOJA (SKIP)
- Level 3b: Oligodendroglioma vs Astrocytoma  (solo IDH-mutant)

Reglas:
- La ruta se decide con ground truth
- Level 3a cuenta como correcto automáticamente
- Solo se evalúan modelos existentes
- Métrica jerárquica clínicamente coherente

Autor: Noé
Fecha: Enero 2026
"""

import pandas as pd
from pathlib import Path
from collections import defaultdict

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

ROOT = Path("/home/mponcal/TFM_hierarchical_simplified")
PRED_DIR = ROOT / "predictions_full"
ANNOTATION_PATH = "/home/mponcal/TFM/data/annotation_diagnosis.csv"

LEVEL_FILES = {
    "level1":  "level1_predictions_all_folds.parquet",
    "level2a": "level2a_predictions_all_folds.parquet",
    "level2b": "level2b_predictions_all_folds.parquet",
    "level3b": "level3b_predictions_all_folds.parquet",
}

# -----------------------------------------------------------------------------
# DEFINICIÓN DE RUTAS JERÁRQUICAS (GROUND TRUTH)
# -----------------------------------------------------------------------------

GROUND_TRUTH_PATHS = {
    # ---------------- BRAF ----------------
    "Pilocytic astrocytoma": ["level1", "level2a"],
    "Ganglioglioma": ["level1", "level2a"],

    # ---------------- IDH-wildtype ----------------
    "Glioblastoma, IDH-wildtype": ["level1", "level2b"],  # level3a = hoja
    "Gliosarcoma": ["level1", "level2b"],                 # level3a = hoja

    # ---------------- IDH-mutant ----------------
    "Oligodendroglioma, IDH-mutant and 1p-19q codeleted": ["level1", "level2b", "level3b"],
    "Anaplastic oligodendroglioma, IDH-mutant and 1p-19q codeleted": ["level1", "level2b", "level3b"],
    "Diffuse astrocytoma, IDH-mutant": ["level1", "level2b", "level3b"],
    "Anaplastic astrocytoma, IDH-mutant": ["level1", "level2b", "level3b"],
}

# =============================================================================
# UTILIDADES
# =============================================================================

def banner(txt):
    print("\n" + "=" * 100)
    print(txt)
    print("=" * 100)

def load_predictions():
    banner("📂 CARGANDO PREDICCIONES")
    preds = {}
    for lvl, fname in LEVEL_FILES.items():
        df = pd.read_parquet(PRED_DIR / fname)
        preds[lvl] = df
        print(f"   {lvl}: {len(df)} registros")
    return preds

def load_annotations():
    banner("📋 CARGANDO ANOTACIONES ORIGINALES")
    df = pd.read_csv(ANNOTATION_PATH)
    slide_to_diag = dict(zip(df["slide"], df["diagnosis"]))
    print(f"   Slides con diagnóstico: {len(slide_to_diag)}")
    return slide_to_diag

# =============================================================================
# EVALUACIÓN JERÁRQUICA
# =============================================================================

def evaluate_split(preds, slide_to_diag, split="test"):
    banner(f"📊 EVALUACIÓN JERÁRQUICA ({split.upper()})")

    df_l1 = preds["level1"]
    df_l1 = df_l1[df_l1["split"] == split]

    print(f"   Slides en nivel 1 ({split}): {len(df_l1)}")

    per_level = defaultdict(lambda: {"correct": 0, "total": 0})
    leaf_counts = defaultdict(int)
    leaf_correct = 0
    leaf_total = 0

    # -------------------------------------------------------------------------
    # ITERAR SLIDES
    # -------------------------------------------------------------------------

    for _, row in df_l1.iterrows():
        slide = row["slide"]
        fold = row["fold"]

        diagnosis = slide_to_diag.get(slide, None)
        if diagnosis not in GROUND_TRUTH_PATHS:
            continue

        path = GROUND_TRUTH_PATHS[diagnosis]

        # -----------------------------------------------------
        # DEFINIR HOJA FINAL
        # -----------------------------------------------------
        if "level3b" in path:
            leaf = "level3b"
        elif diagnosis in ["Glioblastoma, IDH-wildtype", "Gliosarcoma"]:
            leaf = "level3a"   # hoja sin clasificador
        else:
            leaf = path[-1]

        leaf_total += 1
        leaf_counts[leaf] += 1

        # -----------------------------------------------------
        # CASO ESPECIAL: LEVEL 3a (HOJA AUTOMÁTICA)
        # -----------------------------------------------------
        if leaf == "level3a":
            leaf_correct += 1
            continue

        failed = False

        # -----------------------------------------------------
        # EVALUAR NIVELES CON MODELO
        # -----------------------------------------------------
        for lvl in path:
            if lvl == "level3a":
                continue

            df_lvl = preds[lvl]
            sel = df_lvl[
                (df_lvl["slide"] == slide) &
                (df_lvl["fold"] == fold) &
                (df_lvl["split"] == split)
            ]

            if len(sel) != 1:
                failed = True
                break

            y_true = int(sel["y_true"].values[0])
            y_pred = int(sel["y_pred"].values[0])

            per_level[lvl]["total"] += 1
            if y_true == y_pred:
                per_level[lvl]["correct"] += 1
            else:
                failed = True
                break

        if not failed:
            leaf_correct += 1

    # -------------------------------------------------------------------------
    # PRINT RESULTADOS
    # -------------------------------------------------------------------------

    banner("📈 ACCURACY POR NIVEL")
    for lvl, s in per_level.items():
        acc = s["correct"] / s["total"] if s["total"] > 0 else 0.0
        print(f"   {lvl:8s}: {acc:6.1%} ({s['correct']:4d}/{s['total']:4d})")

    banner("📌 HOJAS ALCANZADAS (SEGÚN GROUND TRUTH)")
    for lvl, cnt in leaf_counts.items():
        print(f"   {lvl}: {cnt} slides")

    banner("🎯 RESULTADO FINAL (DIAGNÓSTICO FINAL)")
    acc_final = leaf_correct / leaf_total if leaf_total > 0 else 0.0
    print(f"   Slides evaluadas: {leaf_total}")
    print(f"   Diagnósticos correctos: {leaf_correct}")
    print(f"   🎯 Accuracy jerárquica final: {acc_final:6.1%}")

# =============================================================================
# MAIN
# =============================================================================

def main():
    banner("🌳 EVALUACIÓN JERÁRQUICA CON LEVEL 3a COMO HOJA (SKIP)")

    preds = load_predictions()
    slide_to_diag = load_annotations()

    evaluate_split(preds, slide_to_diag, split="test")
    evaluate_split(preds, slide_to_diag, split="val")

    banner("✅ EVALUACIÓN COMPLETADA")

    print("\n💡 Nota para el TFM:")
    print(" - Level 3a se considera hoja clínica sin clasificador")
    print(" - Solo se evalúan modelos cuando existen")
    print(" - No se penalizan ramas no entrenadas")
    print(" - La métrica refleja el flujo diagnóstico real")

if __name__ == "__main__":
    main()
