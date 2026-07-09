#!/usr/bin/env python3
"""
[EXPLICABILIDAD MULTI-DIAGNÓSTICO - PASO 1]
Selecciona slides de 3 diagnósticos: GBM, Meningioma, Schwannoma
correctamente clasificadas para clustering morfológico.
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
OUTDIR = MIL_OUTDIR / "clinical_explainability_3_diagnosis"
OUTDIR.mkdir(parents=True, exist_ok=True)

# DIAGNÓSTICOS A SELECCIONAR (class_id : nombre)
# AJUSTA los IDs según tu class_mapping.json
DIAGNOSES = {
    8: "Glioblastoma, IDH-wildtype",      # GBM
    15: "Schwannoma",                      # Schwannoma
    11: "Meningothelial meningioma"        # Meningioma
}

# PARÁMETROS
SPLIT = "val"                  # Usar validation set
CONF_THRESHOLD = 0.80          # Confianza mínima
MAX_SLIDES_PER_DX_PER_FOLD = 5  # Top 5 por diagnóstico por fold

# =====================================================
# FUNCIONES
# =====================================================

def load_class_mapping(mil_outdir: Path) -> dict:
    """Carga el mapeo de clases desde mil_params.json"""
    mil_params = mil_outdir / "00000-mil_config.json"
    
    if not mil_params.exists():
        print(f"⚠️  No se encontró {mil_params}, usando IDs directos")
        return None
    
    with open(mil_params, 'r') as f:
        config = json.load(f)
    
    if 'outcome_labels' in config:
        return {i: label for i, label in enumerate(config['outcome_labels'])}
    
    return None


def select_slides_for_diagnosis(df: pd.DataFrame, class_id: int, class_name: str,
                                split: str, conf_threshold: float,
                                max_per_fold: int) -> pd.DataFrame:
    """
    Selecciona slides correctamente clasificadas de un diagnóstico.
    """
    print(f"\n📊 Diagnóstico: {class_name} (ID {class_id})")
    
    # Filtrar por clase, predicción correcta y confianza
    df_dx = df[
        (df["split"] == split) &
        (df["y_true"] == class_id) &
        (df["y_pred"] == class_id) &
        (df["confidence"] >= conf_threshold)
    ].copy()
    
    print(f"   Slides candidatas: {len(df_dx)}")
    
    if len(df_dx) == 0:
        print(f"   ⚠️  No hay slides que cumplan criterios")
        return pd.DataFrame()
    
    # Seleccionar top-K por fold
    selected = []
    for fold in sorted(df_dx["fold"].unique()):
        df_fold = df_dx[df_dx["fold"] == fold] \
                  .sort_values("confidence", ascending=False) \
                  .head(max_per_fold)
        
        print(f"   Fold {fold}: {len(df_fold)} slides (conf máx: {df_fold['confidence'].max():.3f})")
        selected.append(df_fold)
    
    df_selected = pd.concat(selected, ignore_index=True)
    
    # Añadir nombre de diagnóstico
    df_selected['diagnosis_name'] = class_name
    
    print(f"   ✅ Total seleccionadas: {len(df_selected)}")
    
    return df_selected


# =====================================================
# MAIN
# =====================================================
def main():
    print("=" * 90)
    print("🧠 EXPLICABILIDAD MULTI-DIAGNÓSTICO | PASO 1 - SELECCIÓN DE SLIDES")
    print("=" * 90)
    
    # Cargar mapeo de clases
    class_mapping = load_class_mapping(MIL_OUTDIR)
    if class_mapping:
        print("\n📋 Mapeo de clases cargado:")
        for class_id, name in DIAGNOSES.items():
            mapped_name = class_mapping.get(class_id, "DESCONOCIDO")
            print(f"   ID {class_id}: {mapped_name}")
            if mapped_name != name:
                print(f"      ⚠️  ADVERTENCIA: Esperaba '{name}'")
    
    # Cargar predicciones
    print(f"\n📄 Cargando predicciones: {PREDICTIONS_FILE}")
    df = pd.read_parquet(PREDICTIONS_FILE)
    print(f"✅ Registros totales: {len(df)}")
    
    # Detectar columnas de probabilidad
    prob_cols = [c for c in df.columns if c.startswith("y_pred") and c[6:].isdigit()]
    if len(prob_cols) == 0:
        raise RuntimeError("❌ No se encontraron columnas de probabilidad y_pred*")
    
    prob_cols = sorted(prob_cols, key=lambda x: int(x[6:]))
    print(f"   Columnas de probabilidad: {len(prob_cols)}")
    
    # Calcular y_pred y confidence
    df["y_pred"] = df[prob_cols].values.argmax(axis=1)
    df["confidence"] = df[prob_cols].values.max(axis=1)
    
    # Seleccionar slides por diagnóstico
    print(f"\n🎯 Criterios de selección:")
    print(f"   Split: {SPLIT}")
    print(f"   Confianza ≥ {CONF_THRESHOLD}")
    print(f"   Max slides/diagnóstico/fold: {MAX_SLIDES_PER_DX_PER_FOLD}")
    
    all_selected = []
    
    for class_id, class_name in DIAGNOSES.items():
        df_dx = select_slides_for_diagnosis(
            df=df,
            class_id=class_id,
            class_name=class_name,
            split=SPLIT,
            conf_threshold=CONF_THRESHOLD,
            max_per_fold=MAX_SLIDES_PER_DX_PER_FOLD
        )
        
        if len(df_dx) > 0:
            all_selected.append(df_dx)
    
    # Combinar todas las selecciones
    if len(all_selected) == 0:
        raise RuntimeError("❌ No se seleccionaron slides de ningún diagnóstico")
    
    df_final = pd.concat(all_selected, ignore_index=True)
    
    # Estadísticas finales
    print("\n" + "=" * 90)
    print("📊 RESUMEN FINAL")
    print("=" * 90)
    
    print(f"\n✅ Total slides seleccionadas: {len(df_final)}")
    print(f"\nDistribución por diagnóstico:")
    
    for dx_name in df_final['diagnosis_name'].unique():
        count = len(df_final[df_final['diagnosis_name'] == dx_name])
        mean_conf = df_final[df_final['diagnosis_name'] == dx_name]['confidence'].mean()
        print(f"   {dx_name}: {count} slides (confianza promedio: {mean_conf:.3f})")
    
    # Guardar resultado
    out_csv = OUTDIR / "selected_slides_3dx.csv"
    df_final.to_csv(out_csv, index=False)
    
    print(f"\n💾 Guardado en: {out_csv}")
    
    print("\n✅ PASO 1 COMPLETADO")
    print("=" * 90)
    print("\n🔬 SIGUIENTE PASO:")
    print("   Ejecutar PASO2_extract_tiles_3dx.py para extraer tiles")


if __name__ == "__main__":
    main()