"""
Script de Entrenamiento Jerárquico - Basado en enfoque CV RetCCL que funciona
===============================================================================

Usa el mismo enfoque probado del script de CV con RetCCL pero adaptado
para entrenar cada nivel del clasificador jerárquico.
Fecha: Enero 2026
"""

import json
import sys
import shutil
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import slideflow as sf
from slideflow.mil import mil_config

# ============================================================================
# ⚙️ CONFIGURACIÓN - AJUSTA AQUÍ
# ============================================================================

# ¿Qué niveles entrenar?
LEVELS_TO_TRAIN = ['3a']  # 👈 CAMBIA ESTO: ['1'], ['2a'], ['all'], etc.

# Número de folds para cross-validation
N_FOLDS = 5

# Paths principales
PROJECT_PATH = "/home/mponcal/TFM/TFM_project"  # Tu proyecto Slideflow existente
HIERARCHICAL_ROOT = Path("/home/mponcal/TFM_hierarchical")
DATASETS_DIR = HIERARCHICAL_ROOT / "datasets"
MODELS_DIR = HIERARCHICAL_ROOT / "models"
RESULTS_DIR = HIERARCHICAL_ROOT / "results"

# Features de RetCCL
BAGS_DIR = "/home/mponcal/TFM/TFM_project/models/bags_retccl"

# Configuración de tiles
TILE_PX = 256
TILE_UM = '10x'

# ============================================================================
# Configuración del modelo MIL
# ============================================================================

MIL_PARAMS = {
    'epochs': 30,
    'batch_size': 32,  # CRÍTICO: batch_size=1 causa error con BatchNorm
    'lr': 1e-4,
    'weighted_loss': True,
    'fit_one_cycle': True,
}

# Mapping de niveles
LEVEL_CONFIGS = {
    '1': {
        'name': 'level1_braf_vs_idh',
        'csv': 'level1_braf_vs_idh.csv',
        'outcome_col': 'level1_class',
        'description': 'BRAF-altered vs IDH-tested',
        'expected_acc': 0.90
    },
    '2a': {
        'name': 'level2a_pilocytic_vs_ganglioglioma',
        'csv': 'level2a_pilocytic_vs_ganglioglioma.csv',
        'outcome_col': 'level2a_class',
        'description': 'Pilocytic vs Ganglioglioma',
        'expected_acc': 0.85
    },
    '2b': {
        'name': 'level2b_idh_wildtype_vs_mutant',
        'csv': 'level2b_idh_wildtype_vs_mutant.csv',
        'outcome_col': 'level2b_class',
        'description': 'IDH-wildtype vs IDH-mutant',
        'expected_acc': 0.80
    },
    '3a': {
        'name': 'level3a_gbm_vs_gliosarcoma',
        'csv': 'level3a_gbm_vs_gliosarcoma.csv',
        'outcome_col': 'level3a_class',
        'description': 'GBM vs Gliosarcoma',
        'expected_acc': 0.90
    },
    '3b': {
        'name': 'level3b_1p19q_codeleted_vs_intact',
        'csv': 'level3b_1p19q_codeleted_vs_intact.csv',
        'outcome_col': 'level3b_class',
        'description': '1p/19q codeleted vs intact',
        'expected_acc': 0.75
    },
    '4': {
        'name': 'level4_oligodendroglioma_grade2_vs_grade3',
        'csv': 'level4_oligodendroglioma_grade2_vs_grade3.csv',
        'outcome_col': 'level4_class',
        'description': 'Oligodendroglioma Grade II vs III',
        'expected_acc': 0.70
    }
}

# ============================================================================
# FUNCIONES
# ============================================================================

def print_banner():
    """Banner inicial"""
    print()
    print("="*100)
    print("ENTRENAMIENTO JERÁRQUICO DE CLASIFICADOR DE GLIOMAS")
    print("="*100)
    print()
    print("Configuración:")
    print(f"  • Proyecto Slideflow: {PROJECT_PATH}")
    print(f"  • Niveles a entrenar: {LEVELS_TO_TRAIN}")
    print(f"  • Folds CV: {N_FOLDS}")
    print(f"  • Features RetCCL: {BAGS_DIR}")
    print()

def verify_setup():
    """Verifica configuración"""
    print("Verificando configuración...")
    print()
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    if not DATASETS_DIR.exists():
        print(f"❌ ERROR: {DATASETS_DIR} no existe")
        sys.exit(1)
    
    missing = []
    for level in LEVELS_TO_TRAIN:
        if level == 'all':
            continue
        csv_path = DATASETS_DIR / LEVEL_CONFIGS[level]['csv']
        if not csv_path.exists():
            missing.append(csv_path)
    
    if missing:
        print("❌ ERROR: Faltan CSVs:")
        for f in missing:
            print(f"  • {f}")
        sys.exit(1)
    
    print("✓ Configuración verificada")
    print()

def load_annotations(level):
    """Carga anotaciones"""
    config = LEVEL_CONFIGS[level]
    csv_path = DATASETS_DIR / config['csv']
    
    print(f"Cargando: {config['name']}")
    df = pd.read_csv(csv_path)
    
    print(f"  • {len(df)} slides")
    print(f"  • Outcome: {config['outcome_col']}")
    
    counts = df[config['outcome_col']].value_counts()
    print(f"  • Distribución:")
    for cls, count in counts.items():
        print(f"    - {cls}: {count} ({count/len(df)*100:.1f}%)")
    print()
    
    return df, config

def train_level(level):
    """Entrena un nivel completo con CV"""
    
    print()
    print("="*100)
    print(f"NIVEL {level}: {LEVEL_CONFIGS[level]['description']}")
    print("="*100)
    print()
    
    # Cargar datos
    df, config = load_annotations(level)
    outcome_col = config['outcome_col']
    
    # Directorio para este nivel
    level_dir = MODELS_DIR / f"level_{level}"
    if level_dir.exists():
        print(f"⚠️  Borrando directorio anterior: {level_dir}")
        shutil.rmtree(level_dir)
    level_dir.mkdir(parents=True, exist_ok=True)
    
    # K-Fold CV
    patients = df['patient'].unique()
    patient_to_label = df.groupby('patient')[outcome_col].first()
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    
    all_fold_results = []
    
    for fold_idx, (train_val_idx, test_idx) in enumerate(skf.split(patients, patient_to_label)):
        
        print(f"\nFold {fold_idx + 1}/{N_FOLDS}")
        print("-" * 80)
        
        # Split patients
        train_val_patients = patients[train_val_idx]
        test_patients = patients[test_idx]
        
        np.random.seed(42 + fold_idx)
        np.random.shuffle(train_val_patients)
        split_point = int(len(train_val_patients) * 0.8)
        train_patients = train_val_patients[:split_point]
        val_patients = train_val_patients[split_point:]
        
        # DataFrames
        train_df = df[df['patient'].isin(train_patients)]
        val_df = df[df['patient'].isin(val_patients)]
        test_df = df[df['patient'].isin(test_patients)]
        
        print(f"  Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
        
        # Directorio del fold
        fold_dir = level_dir / f"fold_{fold_idx}"
        fold_dir.mkdir(exist_ok=True)
        
        # Guardar annotations temporales
        temp_annotations = fold_dir / "annotations_temp.csv"
        df.to_csv(temp_annotations, index=False)
        
        try:
            # Cargar proyecto Slideflow (COMO EN TU SCRIPT QUE FUNCIONA)
            print(f"  Cargando proyecto Slideflow...")
            P = sf.load_project(PROJECT_PATH)
            P.annotations = str(temp_annotations)
            
            # Crear dataset
            dataset = P.dataset(tile_px=TILE_PX, tile_um=TILE_UM)
            
            train_dataset = dataset.filter({'slide': train_df['slide'].tolist()})
            val_dataset = dataset.filter({'slide': val_df['slide'].tolist()})
            test_dataset = dataset.filter({'slide': test_df['slide'].tolist()})
            
            print(f"  ✓ Train dataset: {len(train_dataset.slides())} slides")
            print(f"  ✓ Val dataset: {len(val_dataset.slides())} slides")
            print(f"  ✓ Test dataset: {len(test_dataset.slides())} slides")
            
            # Configurar MIL
            config_mil = mil_config(
                model="attention_mil",
                **MIL_PARAMS
            )
            
            # Entrenar
            print(f"  Entrenando...")
            
            results = P.train_mil(
                config=config_mil,
                outcomes=outcome_col,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                bags=BAGS_DIR,
                outdir=str(fold_dir),
                exp_label=f'level{level}_fold{fold_idx}',
                attention_heatmaps=False,
            )
            
            print(f"  ✓ Entrenamiento completado")
            
            # Buscar directorio del modelo
            model_dirs = sorted([d for d in fold_dir.iterdir() if d.is_dir() and d.name[0].isdigit()])
            
            if len(model_dirs) > 0:
                latest_model = model_dirs[-1]
                print(f"  ✓ Modelo guardado: {latest_model.name}")
                
                # Evaluar en test (aquí puedes añadir código de evaluación)
                fold_result = {
                    'fold': fold_idx,
                    'status': 'success',
                    'train_slides': len(train_dataset.slides()),
                    'val_slides': len(val_dataset.slides()),
                    'test_slides': len(test_dataset.slides()),
                    'model_dir': str(latest_model.relative_to(level_dir))
                }
                
                all_fold_results.append(fold_result)
            else:
                raise RuntimeError(f"No se encontró el modelo en {fold_dir}")
                
        except Exception as e:
            print(f"  ❌ Fold {fold_idx + 1} falló: {e}")
            traceback.print_exc()
            
            fold_result = {
                'fold': fold_idx,
                'status': 'failed',
                'error': str(e)
            }
            all_fold_results.append(fold_result)
            continue
    
    # Resumen
    print("="*100)
    print(f"RESUMEN CV - NIVEL {level}")
    print("="*100)
    print()
    
    successful_folds = [f for f in all_fold_results if f['status'] == 'success']
    
    if len(successful_folds) == 0:
        print("❌ No se completó ningún fold")
        return None
    
    print(f"✅ Folds exitosos: {len(successful_folds)}/{N_FOLDS}")
    
    # Guardar resultados
    results_file = RESULTS_DIR / f"level_{level}_{config['name']}_cv_results.json"
    with open(results_file, 'w') as f:
        json.dump({
            'level': level,
            'config': config,
            'mil_params': MIL_PARAMS,
            'n_folds': N_FOLDS,
            'successful_folds': len(successful_folds),
            'all_folds': all_fold_results
        }, f, indent=2)
    
    print(f"✓ Resultados guardados: {results_file}")
    print()
    
    return {'successful': len(successful_folds), 'total': N_FOLDS}

# ============================================================================
# MAIN
# ============================================================================

def main():
    
    print_banner()
    verify_setup()
    
    # Determinar niveles
    if 'all' in LEVELS_TO_TRAIN:
        levels = ['1', '2a', '2b', '3a', '3b', '4']
    else:
        levels = LEVELS_TO_TRAIN
    
    print(f"Se entrenarán {len(levels)} nivel(es): {levels}")
    print()
    
    # Entrenar cada nivel
    results_summary = {}
    
    for level in levels:
        try:
            cv_summary = train_level(level)
            results_summary[level] = {
                'status': 'completed',
                'summary': cv_summary
            }
        except Exception as e:
            print(f"❌ ERROR en nivel {level}: {e}")
            traceback.print_exc()
            results_summary[level] = {
                'status': 'failed',
                'error': str(e)
            }
            print()
    
    # Resumen final
    print()
    print("="*100)
    print("RESUMEN FINAL")
    print("="*100)
    print()
    
    completed = sum(1 for r in results_summary.values() if r['status'] == 'completed')
    failed = sum(1 for r in results_summary.values() if r['status'] == 'failed')
    
    print(f"Niveles completados: {completed}/{len(levels)}")
    print(f"Niveles fallidos: {failed}/{len(levels)}")
    print()
    
    if completed > 0:
        print("✅ Resultados guardados en:")
        print(f"  • Modelos: {MODELS_DIR}")
        print(f"  • Métricas: {RESULTS_DIR}")
    
    print()
    print("="*100)

if __name__ == '__main__':
    main()