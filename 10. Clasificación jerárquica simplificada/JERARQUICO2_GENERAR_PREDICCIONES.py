#!/usr/bin/env python3
"""
Generación de Predicciones - Jerarquía Simplificada (3 niveles)
================================================================

Genera predicciones para train/val/test de TODOS los folds de TODOS los niveles.
Basado en el script de RetCCL CV que funciona correctamente.

Estructura de salida:
  predictions_full/
    level1_predictions_all_folds.parquet  (train+val+test, 5 folds)
    level2a_predictions_all_folds.parquet
    level2b_predictions_all_folds.parquet
    level3b_predictions_all_folds.parquet
    
Autor: Noé
Fecha: Enero 2026
"""

import pandas as pd
import numpy as np
from pathlib import Path
import slideflow as sf
import json
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

PROJECT_PATH = "/home/mponcal/TFM/TFM_project"
HIERARCHICAL_ROOT = Path("/home/mponcal/TFM_hierarchical_simplified")
MODELS_DIR = HIERARCHICAL_ROOT / "models"
OUTPUT_DIR = HIERARCHICAL_ROOT / "predictions_full"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BAGS_DIR = "/home/mponcal/TFM/TFM_project/models/bags_retccl"
TILE_PX = 256
TILE_UM = '10x'
N_FOLDS = 5

def print_banner():
    print("\n" + "="*100)
    print("🔮 GENERACIÓN DE PREDICCIONES - JERARQUÍA SIMPLIFICADA")
    print("="*100)
    print(f"   📁 Root: {HIERARCHICAL_ROOT}")
    print(f"   🧠 Features: RetCCL")
    print(f"   📊 Folds: {N_FOLDS}")
    print(f"   💾 Output: {OUTPUT_DIR}")
    print("="*100 + "\n")

# ============================================================================
# CONFIGURACIÓN DE NIVELES
# ============================================================================

LEVEL_CONFIGS = {
    'level1': {
        'name': 'BRAF vs IDH',
        'csv': 'level1_braf_vs_idh.csv',
        'outcome_col': 'outcome',
        'description': 'BRAF-altered vs IDH-tested',
    },
    'level2a': {
        'name': 'Pilocytic vs Ganglioglioma',
        'csv': 'level2a_pilocytic_vs_ganglio.csv',
        'outcome_col': 'outcome',
        'description': 'Pilocytic astrocytoma vs Ganglioglioma',
    },
    'level2b': {
        'name': 'IDH-wildtype vs IDH-mutant',
        'csv': 'level2b_wildtype_vs_mutant.csv',
        'outcome_col': 'outcome',
        'description': 'IDH-wildtype vs IDH-mutant',
    },
    'level3b': {
        'name': 'Oligodendroglioma vs Astrocytoma',
        'csv': 'level3b_oligodendroglioma_vs_astrocytoma.csv',
        'outcome_col': 'outcome',
        'description': 'Oligodendroglioma vs Astrocytoma',
    }
}

# ============================================================================
# CARGAR PROYECTO
# ============================================================================

print("📂 Cargando proyecto Slideflow...")
P = sf.load_project(PROJECT_PATH)
print("   ✅ Proyecto cargado")
print()

# ============================================================================
# FUNCIÓN PRINCIPAL: GENERAR PREDICCIONES POR NIVEL
# ============================================================================

def generate_predictions_for_level(level_id, level_config):
    """
    Genera predicciones para train/val/test de TODOS los folds de un nivel
    """
    
    print("\n" + "="*100)
    print(f"🎯 {level_config['name'].upper()}")
    print(f"   {level_config['description']}")
    print("="*100)
    
    # Cargar dataset completo del nivel
    csv_path = HIERARCHICAL_ROOT / level_config['csv']
    if not csv_path.exists():
        print(f"   ❌ ERROR: No existe {csv_path}")
        return None
    
    df_full = pd.read_csv(csv_path)
    outcome_col = level_config['outcome_col']
    
    print(f"\n   📊 Dataset: {len(df_full)} slides")
    print(f"   📋 Clases:")
    for cls, count in df_full[outcome_col].value_counts().items():
        print(f"      • {cls}: {count}")
    
    # Directorio del nivel
    level_dir = MODELS_DIR / level_id
    if not level_dir.exists():
        print(f"   ❌ ERROR: No existe {level_dir}")
        return None
    
    # Cargar class mapping
    mapping_file = level_dir / "class_mapping.json"
    if not mapping_file.exists():
        print(f"   ⚠️  WARNING: No se encontró class_mapping.json")
        class_mapping = None
    else:
        with open(mapping_file, 'r') as f:
            class_mapping = json.load(f)
        print(f"   ✅ Class mapping cargado: {class_mapping}")
    
    # Cargar CV splits
    cv_splits_file = level_dir / "cv_splits.csv"
    if not cv_splits_file.exists():
        print(f"   ❌ ERROR: No existe {cv_splits_file}")
        return None
    
    df_cv_splits = pd.read_csv(cv_splits_file)
    print(f"   ✅ CV splits cargado")
    
    # Cargar test split
    test_split_file = level_dir / "test_split.csv"
    if not test_split_file.exists():
        print(f"   ⚠️  WARNING: No existe test_split.csv")
        print(f"   Usando solo train/val de cv_splits.csv")
        test_slides = []
    else:
        df_test_split = pd.read_csv(test_split_file)
        test_slides = df_test_split['slide'].tolist()
        print(f"   ✅ Test split cargado: {len(test_slides)} slides")
    
    # Configurar annotations temporales (SIN ENCODING MANUAL)
    temp_annotations = OUTPUT_DIR / f"temp_{level_id}_annotations.csv"
    df_full.to_csv(temp_annotations, index=False)
    P.annotations = str(temp_annotations)
    
    # Crear dataset
    print(f"\n   🔧 Creando dataset...")
    dataset = P.dataset(tile_px=TILE_PX, tile_um=TILE_UM)
    print(f"      ✅ Dataset: {len(dataset.slides())} slides disponibles")
    
    # Lista para almacenar todas las predicciones
    all_predictions = []
    
    # ========================================================================
    # ITERAR SOBRE TODOS LOS FOLDS
    # ========================================================================
    
    for fold_idx in range(N_FOLDS):
        
        print(f"\n   {'='*90}")
        print(f"   FOLD {fold_idx}/{N_FOLDS-1}")
        print(f"   {'='*90}")
        
        # Encontrar modelo del fold
        fold_dir = level_dir / f"fold_{fold_idx}"
        if not fold_dir.exists():
            print(f"      ⚠️  No existe {fold_dir}, saltando...")
            continue
        
        # Buscar carpeta del modelo (formato: 00000-levelX_foldY_retccl)
        model_dirs = sorted([d for d in fold_dir.iterdir() 
                           if d.is_dir() and d.name[0].isdigit()])
        
        if len(model_dirs) == 0:
            print(f"      ⚠️  No se encontró modelo en {fold_dir}, saltando...")
            continue
        
        model_dir = model_dirs[-1]
        print(f"      📦 Modelo: {model_dir.name}")
        
        # Verificar que existe params.json (crítico para evaluate_mil)
        params_file = model_dir / "params.json"
        if not params_file.exists():
            print(f"      ⚠️  No existe params.json, buscando mil_params.json...")
            mil_params_file = model_dir / "mil_params.json"
            if mil_params_file.exists():
                # Copiar mil_params.json → params.json
                import shutil
                shutil.copy(mil_params_file, params_file)
                print(f"      ✅ Creado params.json desde mil_params.json")
            else:
                print(f"      ❌ No existe mil_params.json, saltando fold...")
                continue
        
        # Obtener slides de train y val para este fold
        fold_train_slides = df_cv_splits[
            (df_cv_splits['fold'] == fold_idx) & 
            (df_cv_splits['split'] == 'train')
        ]['slide'].tolist()
        
        fold_val_slides = df_cv_splits[
            (df_cv_splits['fold'] == fold_idx) & 
            (df_cv_splits['split'] == 'val')
        ]['slide'].tolist()
        
        print(f"      📊 Train: {len(fold_train_slides)} slides")
        print(f"      📊 Val:   {len(fold_val_slides)} slides")
        print(f"      📊 Test:  {len(test_slides)} slides")
        
        # ====================================================================
        # TRAIN PREDICTIONS
        # ====================================================================
        
        if len(fold_train_slides) > 0:
            print(f"\n      🔄 Generando predicciones de TRAIN...")
            
            try:
                train_dataset = dataset.filter({"slide": fold_train_slides})
                
                df_pred_train = P.evaluate_mil(
                    str(model_dir),
                    outcomes=outcome_col,  # Sin encoding manual
                    dataset=train_dataset,
                    bags=BAGS_DIR,
                    attention_heatmaps=False,
                )
                
                df_pred_train['fold'] = fold_idx
                df_pred_train['split'] = 'train'
                all_predictions.append(df_pred_train)
                
                # Calcular accuracy
                if 'y_true' in df_pred_train.columns:
                    prob_cols = [c for c in df_pred_train.columns 
                               if c.startswith('y_pred') and len(c) > 6]
                    if len(prob_cols) > 0:
                        y_pred = df_pred_train[prob_cols].values.argmax(axis=1)
                        acc = (df_pred_train['y_true'] == y_pred).mean()
                        print(f"         ✅ {len(df_pred_train)} predicciones | Accuracy: {acc:.1%}")
                    else:
                        print(f"         ✅ {len(df_pred_train)} predicciones")
                
            except Exception as e:
                print(f"         ❌ Error: {e}")
        
        # ====================================================================
        # VAL PREDICTIONS
        # ====================================================================
        
        if len(fold_val_slides) > 0:
            print(f"\n      🔄 Generando predicciones de VAL...")
            
            try:
                val_dataset = dataset.filter({"slide": fold_val_slides})
                
                df_pred_val = P.evaluate_mil(
                    str(model_dir),
                    outcomes=outcome_col,
                    dataset=val_dataset,
                    bags=BAGS_DIR,
                    attention_heatmaps=False,
                )
                
                df_pred_val['fold'] = fold_idx
                df_pred_val['split'] = 'val'
                all_predictions.append(df_pred_val)
                
                # Calcular accuracy
                if 'y_true' in df_pred_val.columns:
                    prob_cols = [c for c in df_pred_val.columns 
                               if c.startswith('y_pred') and len(c) > 6]
                    if len(prob_cols) > 0:
                        y_pred = df_pred_val[prob_cols].values.argmax(axis=1)
                        acc = (df_pred_val['y_true'] == y_pred).mean()
                        print(f"         ✅ {len(df_pred_val)} predicciones | Accuracy: {acc:.1%}")
                    else:
                        print(f"         ✅ {len(df_pred_val)} predicciones")
                
            except Exception as e:
                print(f"         ❌ Error: {e}")
        
        # ====================================================================
        # TEST PREDICTIONS (mismo test para todos los folds)
        # ====================================================================
        
        if len(test_slides) > 0:
            print(f"\n      🔄 Generando predicciones de TEST...")
            
            try:
                test_dataset = dataset.filter({"slide": test_slides})
                
                df_pred_test = P.evaluate_mil(
                    str(model_dir),
                    outcomes=outcome_col,
                    dataset=test_dataset,
                    bags=BAGS_DIR,
                    attention_heatmaps=False,
                )
                
                df_pred_test['fold'] = fold_idx
                df_pred_test['split'] = 'test'
                all_predictions.append(df_pred_test)
                
                # Calcular accuracy
                if 'y_true' in df_pred_test.columns:
                    prob_cols = [c for c in df_pred_test.columns 
                               if c.startswith('y_pred') and len(c) > 6]
                    if len(prob_cols) > 0:
                        y_pred = df_pred_test[prob_cols].values.argmax(axis=1)
                        acc = (df_pred_test['y_true'] == y_pred).mean()
                        print(f"         ✅ {len(df_pred_test)} predicciones | Accuracy: {acc:.1%}")
                    else:
                        print(f"         ✅ {len(df_pred_test)} predicciones")
                
            except Exception as e:
                print(f"         ❌ Error: {e}")
    
    # ========================================================================
    # CONSOLIDAR Y GUARDAR RESULTADOS
    # ========================================================================
    
    if len(all_predictions) == 0:
        print(f"\n   ❌ No se generaron predicciones para {level_id}")
        return None
    
    print(f"\n   {'='*90}")
    print(f"   💾 CONSOLIDANDO RESULTADOS")
    print(f"   {'='*90}")
    
    # Combinar todas las predicciones
    df_all = pd.concat(all_predictions, ignore_index=True)
    
    # Calcular y_pred si no existe
    if 'y_pred' not in df_all.columns:
        print(f"      ⚠️  Columna 'y_pred' no encontrada, calculándola...")
        prob_cols = [c for c in df_all.columns 
                    if c.startswith('y_pred') and len(c) > 6]
        if len(prob_cols) > 0:
            df_all['y_pred'] = df_all[prob_cols].values.argmax(axis=1)
            print(f"      ✅ y_pred calculada desde {len(prob_cols)} columnas de probabilidad")
    
    # Guardar
    output_file = OUTPUT_DIR / f"{level_id}_predictions_all_folds.parquet"
    df_all.to_parquet(output_file, index=False)
    
    print(f"\n      ✅ Guardado: {output_file.name}")
    print(f"      📊 Total registros: {len(df_all)}")
    
    # Resumen por fold y split
    print(f"\n      📈 Distribución:")
    summary = df_all.groupby(['fold', 'split']).size()
    for (fold, split), count in summary.items():
        print(f"         Fold {fold} - {split}: {count}")
    
    # Accuracy por fold y split
    if 'y_true' in df_all.columns and 'y_pred' in df_all.columns:
        print(f"\n      🎯 Accuracy por fold/split:")
        for fold in sorted(df_all['fold'].unique()):
            for split in ['train', 'val', 'test']:
                subset = df_all[(df_all['fold'] == fold) & (df_all['split'] == split)]
                if len(subset) > 0:
                    acc = (subset['y_true'] == subset['y_pred']).mean()
                    print(f"         Fold {fold} - {split:5s}: {acc:6.1%} ({len(subset):3d} slides)")
    
    print(f"\n   ✅ Nivel {level_id} completado")
    
    return df_all

# ============================================================================
# MAIN: GENERAR PREDICCIONES PARA TODOS LOS NIVELES
# ============================================================================

def main():
    
    print_banner()
    
    results = {}
    
    for level_id, level_config in LEVEL_CONFIGS.items():
        
        df_preds = generate_predictions_for_level(level_id, level_config)
        
        if df_preds is not None:
            results[level_id] = df_preds
        
        print()
    
    # ========================================================================
    # RESUMEN FINAL
    # ========================================================================
    
    print("\n" + "="*100)
    print("📊 RESUMEN FINAL")
    print("="*100)
    
    if len(results) > 0:
        print("\n✅ Predicciones generadas exitosamente:\n")
        
        for level_id, df in results.items():
            level_name = LEVEL_CONFIGS[level_id]['name']
            print(f"   {level_id}: {level_name}")
            print(f"      Total: {len(df)} registros")
            print(f"      Folds: {sorted(df['fold'].unique())}")
            print(f"      Splits: {sorted(df['split'].unique())}")
            
            # Accuracy global
            if 'y_true' in df.columns and 'y_pred' in df.columns:
                for split in ['train', 'val', 'test']:
                    split_data = df[df['split'] == split]
                    if len(split_data) > 0:
                        acc = (split_data['y_true'] == split_data['y_pred']).mean()
                        print(f"      {split:5s}: {acc:.1%} accuracy")
            print()
        
        print(f"💾 Archivos guardados en: {OUTPUT_DIR}\n")
        
        print("📁 Archivos generados:")
        for level_id in results.keys():
            filename = f"{level_id}_predictions_all_folds.parquet"
            print(f"   • {filename}")
        
        print("\n" + "="*100)
        print("✅ GENERACIÓN DE PREDICCIONES COMPLETADA")
        print("="*100)
        print("\n💡 Siguiente paso:")
        print("   Ejecutar script de inferencia jerárquica end-to-end")
        print("   para combinar todos los niveles y obtener predicciones finales")
        print("="*100)
        
    else:
        print("\n❌ No se generaron predicciones para ningún nivel")
        print("Verifica que existen los modelos entrenados en:")
        print(f"   {MODELS_DIR}")

if __name__ == '__main__':
    main()