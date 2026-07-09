"""
Script para Generar Predicciones Train/Val/Test - JERÁRQUICO
=============================================================

Usa P.evaluate_mil() en lugar de P.predict() para evitar el bug de 'hp'
Adaptado del script de RetCCL CV que funciona.

Autor: Noé
Fecha: Enero 2026
"""

import pandas as pd
import numpy as np
from pathlib import Path
import slideflow as sf
import json
from sklearn.model_selection import StratifiedKFold
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

PROJECT_PATH = "/home/mponcal/TFM/TFM_project"
HIERARCHICAL_ROOT = Path("/home/mponcal/TFM_hierarchical")
MODELS_DIR = HIERARCHICAL_ROOT / "models"
DATASETS_DIR = HIERARCHICAL_ROOT / "datasets"
OUTPUT_DIR = HIERARCHICAL_ROOT / "predictions_full"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BAGS_DIR = "/home/mponcal/TFM/TFM_project/models/bags_retccl"
TILE_PX = 256
TILE_UM = '10x'
FOLD_TO_USE = 0

print("="*100)
print("GENERANDO PREDICCIONES TRAIN/VAL/TEST PARA TODOS LOS NIVELES")
print("="*100)
print()
print("Usando P.evaluate_mil() para evitar bug de 'hp'")
print()

# ============================================================================
# CARGAR PROYECTO
# ============================================================================

print("Cargando proyecto Slideflow...")
P = sf.load_project(PROJECT_PATH)
print("✓ Proyecto cargado")
print()

# ============================================================================
# FUNCIÓN PARA GENERAR PREDICCIONES
# ============================================================================

def generate_predictions_for_level(level_name, csv_file, outcome_col):
    """
    Genera predicciones para train/val/test de un nivel
    Usa evaluate_mil() que funciona correctamente
    """
    print(f"{'='*100}")
    print(f"NIVEL {level_name}: {csv_file}")
    print(f"{'='*100}")
    
    # Cargar dataset completo
    dataset_file = DATASETS_DIR / csv_file
    df_full = pd.read_csv(dataset_file)
    print(f"✓ Dataset cargado: {len(df_full)} slides")
    
    # Recrear los splits EXACTAMENTE como en el entrenamiento
    patients = df_full['patient'].unique()
    patient_to_label = df_full.groupby('patient')[outcome_col].first()
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Usar el fold especificado
    for fold_idx, (train_val_idx, test_idx) in enumerate(skf.split(patients, patient_to_label)):
        if fold_idx != FOLD_TO_USE:
            continue
        
        # Estos son los mismos splits que se usaron en entrenamiento
        train_val_patients = patients[train_val_idx]
        test_patients = patients[test_idx]
        
        # Split train/val (80/20 de train_val)
        np.random.seed(42 + fold_idx)
        np.random.shuffle(train_val_patients)
        split_point = int(len(train_val_patients) * 0.8)
        train_patients = train_val_patients[:split_point]
        val_patients = train_val_patients[split_point:]
        
        # Obtener slides por split
        train_slides = df_full[df_full['patient'].isin(train_patients)]['slide'].tolist()
        val_slides = df_full[df_full['patient'].isin(val_patients)]['slide'].tolist()
        test_slides = df_full[df_full['patient'].isin(test_patients)]['slide'].tolist()
        
        break
    
    print(f"  Splits recreados:")
    print(f"    • training: {len(train_slides)} slides")
    print(f"    • validation: {len(val_slides)} slides")
    print(f"    • test: {len(test_slides)} slides")
    print()
    
    # Encontrar modelo
    level_dir = MODELS_DIR / f"level_{level_name}"
    fold_dir = level_dir / f"fold_{FOLD_TO_USE}"
    model_dirs = sorted([d for d in fold_dir.iterdir() if d.is_dir() and d.name[0].isdigit()])
    
    if len(model_dirs) == 0:
        print(f"❌ No se encontró modelo para nivel {level_name}")
        return None
    
    model_dir = model_dirs[-1]
    print(f"Modelo: {model_dir.name}")
    print()
    
    # Guardar annotations temporal (SIN ENCODING)
    temp_annotations = OUTPUT_DIR / f"temp_{level_name}_annotations.csv"
    df_full.to_csv(temp_annotations, index=False)
    P.annotations = str(temp_annotations)
    
    try:
        # Crear dataset completo
        print("Creando dataset...")
        dataset = P.dataset(tile_px=TILE_PX, tile_um=TILE_UM)
        print(f"✓ Dataset creado: {len(dataset.slides())} slides")
        print()
        
        # Lista para almacenar predicciones
        all_predictions = []
        
        # ====================================================================
        # PREDICCIONES DE TRAIN
        # ====================================================================
        print("Generando predicciones de TRAIN...")
        
        train_dataset = dataset.filter({"slide": train_slides})
        
        df_pred_train = P.evaluate_mil(
            str(model_dir),
            outcomes=outcome_col,  # Sin encoding manual
            dataset=train_dataset,
            bags=BAGS_DIR,
            attention_heatmaps=False,
        )
        
        df_pred_train['split'] = 'training'
        all_predictions.append(df_pred_train)
        
        print(f"  ✓ {len(df_pred_train)} predicciones generadas")
        print()
        
        # ====================================================================
        # PREDICCIONES DE VAL
        # ====================================================================
        print("Generando predicciones de VALIDATION...")
        
        val_dataset = dataset.filter({"slide": val_slides})
        
        df_pred_val = P.evaluate_mil(
            str(model_dir),
            outcomes=outcome_col,
            dataset=val_dataset,
            bags=BAGS_DIR,
            attention_heatmaps=False,
        )
        
        df_pred_val['split'] = 'validation'
        all_predictions.append(df_pred_val)
        
        print(f"  ✓ {len(df_pred_val)} predicciones generadas")
        print()
        
        # ====================================================================
        # PREDICCIONES DE TEST
        # ====================================================================
        print("Generando predicciones de TEST...")
        
        test_dataset = dataset.filter({"slide": test_slides})
        
        df_pred_test = P.evaluate_mil(
            str(model_dir),
            outcomes=outcome_col,
            dataset=test_dataset,
            bags=BAGS_DIR,
            attention_heatmaps=False,
        )
        
        df_pred_test['split'] = 'test'
        all_predictions.append(df_pred_test)
        
        print(f"  ✓ {len(df_pred_test)} predicciones generadas")
        print()
        
        # ====================================================================
        # COMBINAR Y PROCESAR
        # ====================================================================
        df_all = pd.concat(all_predictions, ignore_index=True)
        
        # Calcular y_pred si no existe
        if 'y_pred' not in df_all.columns:
            prob_cols = [col for col in df_all.columns if col.startswith('y_pred')]
            if len(prob_cols) > 0:
                df_all['y_pred'] = df_all[prob_cols].values.argmax(axis=1)
                print("  ✓ Columna y_pred calculada desde probabilidades")
        
        # Guardar
        output_file = OUTPUT_DIR / f"level_{level_name}_predictions_full.parquet"
        df_all.to_parquet(output_file)
        print(f"✓ Guardado: {output_file}")
        
        # Resumen
        print()
        print("Resumen por split:")
        split_summary = df_all['split'].value_counts()
        for split, count in split_summary.items():
            print(f"  • {split}: {count} slides")
        
        # Accuracy rápida
        if 'y_true' in df_all.columns and 'y_pred' in df_all.columns:
            print()
            print("Accuracy por split:")
            for split in ['training', 'validation', 'test']:
                split_data = df_all[df_all['split'] == split]
                if len(split_data) > 0:
                    acc = (split_data['y_true'] == split_data['y_pred']).mean()
                    print(f"  • {split}: {acc:.1%}")
        
        print()
        return df_all
        
    except Exception as e:
        print(f"❌ Error generando predicciones: {e}")
        import traceback
        traceback.print_exc()
        return None

# ============================================================================
# GENERAR PREDICCIONES PARA TODOS LOS NIVELES
# ============================================================================

levels_config = {
    '1': {
        'csv': 'level1_braf_vs_idh.csv',
        'outcome': 'level1_class',
        'name': 'BRAF vs IDH'
    },
    '2a': {
        'csv': 'level2a_pilocytic_vs_ganglioglioma.csv',
        'outcome': 'level2a_class',
        'name': 'Pilocytic vs Ganglioglioma'
    },
    '2b': {
        'csv': 'level2b_idh_wildtype_vs_mutant.csv',
        'outcome': 'level2b_class',
        'name': 'IDH-wildtype vs mutant'
    },
    '3a': {
        'csv': 'level3a_gbm_vs_gliosarcoma.csv',
        'outcome': 'level3a_class',
        'name': 'GBM vs Gliosarcoma'
    },
    '3b': {
        'csv': 'level3b_1p19q_codeleted_vs_intact.csv',
        'outcome': 'level3b_class',
        'name': '1p/19q codeleted vs intact'
    },
    '4': {
        'csv': 'level4_oligodendroglioma_grade2_vs_grade3.csv',
        'outcome': 'level4_class',
        'name': 'Oligodendroglioma Grade II vs III'
    }
}

results = {}

for level, config in levels_config.items():
    df_preds = generate_predictions_for_level(
        level_name=level,
        csv_file=config['csv'],
        outcome_col=config['outcome']
    )
    
    if df_preds is not None:
        results[level] = df_preds
    
    print()

# ============================================================================
# RESUMEN FINAL
# ============================================================================

print("="*100)
print("RESUMEN FINAL")
print("="*100)
print()

if len(results) > 0:
    print("Predicciones generadas exitosamente:")
    for level, df in results.items():
        print(f"  ✓ Nivel {level}: {len(df)} predicciones")
    print()
    print(f"Archivos guardados en: {OUTPUT_DIR}")
    print()
    print("Archivos generados:")
    for level in results.keys():
        filename = f"level_{level}_predictions_full.parquet"
        print(f"  • {filename}")
    print()
    print("="*100)
    print("✅ GENERACIÓN COMPLETADA")
    print("="*100)
    print()
    print("Siguiente paso: Ejecutar script de inferencia jerárquica")
else:
    print("❌ No se generaron predicciones")