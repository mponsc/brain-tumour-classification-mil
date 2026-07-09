"""
Script de Entrenamiento Jerárquico - SOLO ENTRENAMIENTO
========================================================

Basado en el enfoque que FUNCIONA: entrenar sin generar predicciones.
Las predicciones se generarán después con un script separado.

Fecha: Enero 2026
"""

import json
import sys
import shutil
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
import slideflow as sf
from slideflow.mil import mil_config
from datetime import datetime

# ============================================================================
# ⚙️ CONFIGURACIÓN
# ============================================================================

# Paths principales
PROJECT_PATH = "/home/mponcal/TFM/TFM_project"
HIERARCHICAL_ROOT = Path("/home/mponcal/TFM_hierarchical_simplified")
MODELS_DIR = HIERARCHICAL_ROOT / "models"
BAGS_DIR = "/home/mponcal/TFM/TFM_project/models/bags_retccl"

# Configuración
TILE_PX = 256
TILE_UM = '10x'
N_FOLDS = 5
TEST_SIZE = 0.15
RANDOM_STATE = 42

# Configuración MIL
MIL_PARAMS = {
    'epochs': 32,
    'batch_size': 32,
    'lr': 1e-4,
    'weighted_loss': True,
    'fit_one_cycle': True,
}

# Definición de niveles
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
    'level3a': {
        'name': 'High-grade glioma',
        'csv': 'level3a_high_grade_glioma.csv',
        'outcome_col': 'outcome',
        'description': 'High-grade glioma (fusionado)',
        'skip': True  # Solo 1 clase
    },
    'level3b': {
        'name': 'Oligodendroglioma vs Astrocytoma',
        'csv': 'level3b_oligodendroglioma_vs_astrocytoma.csv',
        'outcome_col': 'outcome',
        'description': 'Oligodendroglioma vs Astrocytoma',
    }
}

# ============================================================================
# FUNCIONES
# ============================================================================

def print_banner():
    print("\n" + "="*100)
    print("🏗️  ENTRENAMIENTO JERÁRQUICO - SOLO ENTRENAMIENTO")
    print("="*100)
    print(f"   📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   📁 Output: {MODELS_DIR}")
    print(f"   🧠 Features: RetCCL")
    print(f"   📊 Folds: {N_FOLDS}")
    print(f"   📊 Test: {TEST_SIZE*100:.0f}%")
    print("="*100 + "\n")

def train_level(level_id, level_config):
    """Entrena un nivel con K-fold CV"""
    
    # Skip si está marcado
    if level_config.get('skip', False):
        print(f"   ⏭️  SKIP: {level_config['description']} (solo 1 clase)")
        return {'status': 'skipped'}
    
    print("\n" + "="*100)
    print(f"🎯 {level_config['name'].upper()}")
    print(f"   {level_config['description']}")
    print("="*100)
    
    # Cargar datos
    csv_path = HIERARCHICAL_ROOT / level_config['csv']
    if not csv_path.exists():
        print(f"❌ ERROR: No existe {csv_path}")
        return {'status': 'missing_csv'}
    
    df = pd.read_csv(csv_path)
    outcome_col = level_config['outcome_col']
    
    print(f"   📂 Dataset: {len(df)} slides")
    print(f"   📊 Clases:")
    for cls, count in df[outcome_col].value_counts().items():
        print(f"      • {cls}: {count}")
    
    # Directorio del nivel
    level_dir = MODELS_DIR / level_id
    if level_dir.exists():
        print(f"   ⚠️  Limpiando: {level_dir}")
        shutil.rmtree(level_dir)
    level_dir.mkdir(parents=True, exist_ok=True)
    
    # Split test
    slides = df['slide'].values
    outcomes = df[outcome_col].values
    
    print(f"\n   ✂️  Creando splits...")
    train_val_slides, test_slides, _, _ = train_test_split(
        slides, outcomes,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=outcomes
    )
    
    train_val_outcomes = df[df['slide'].isin(train_val_slides)][outcome_col].values
    
    print(f"      Train+Val: {len(train_val_slides)}")
    print(f"      Test: {len(test_slides)}")
    
    # Guardar test split
    pd.DataFrame({'slide': test_slides, 'split': 'test'}).to_csv(
        level_dir / "test_split.csv", index=False
    )
    
    # K-Fold
    print(f"\n   🔥 K-Fold CV ({N_FOLDS} folds)...")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    all_fold_results = []
    cv_splits_data = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(train_val_slides, train_val_outcomes)):
        
        print(f"\n   {'='*90}")
        print(f"   FOLD {fold_idx}/{N_FOLDS-1}")
        print(f"   {'='*90}")
        
        # Obtener slides
        fold_train_slides = train_val_slides[train_idx].tolist()
        fold_val_slides = train_val_slides[val_idx].tolist()
        
        print(f"      Train: {len(fold_train_slides)}")
        print(f"      Val: {len(fold_val_slides)}")
        
        # Guardar splits
        for s in fold_train_slides:
            cv_splits_data.append({'slide': s, 'split': 'train', 'fold': fold_idx})
        for s in fold_val_slides:
            cv_splits_data.append({'slide': s, 'split': 'val', 'fold': fold_idx})
        
        # Directorio del fold
        fold_dir = level_dir / f"fold_{fold_idx}"
        fold_dir.mkdir(exist_ok=True)
        
        # Annotations temporales
        temp_annotations = fold_dir / "annotations_temp.csv"
        df.to_csv(temp_annotations, index=False)
        
        try:
            # Cargar proyecto
            print(f"      📁 Cargando Slideflow...")
            P = sf.load_project(PROJECT_PATH)
            P.annotations = str(temp_annotations)
            
            dataset = P.dataset(tile_px=TILE_PX, tile_um=TILE_UM)
            
            train_dataset = dataset.filter({'slide': fold_train_slides})
            val_dataset = dataset.filter({'slide': fold_val_slides})
            
            print(f"      ✅ Train: {len(train_dataset.slides())} slides")
            print(f"      ✅ Val: {len(val_dataset.slides())} slides")
            
            # Configurar MIL
            config_mil = mil_config(model="attention_mil", **MIL_PARAMS)
            
            # ENTRENAR (SIN GENERAR PREDICCIONES)
            print(f"      🎯 Entrenando...")
            
            results = P.train_mil(
                config=config_mil,
                outcomes=outcome_col,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                bags=BAGS_DIR,
                outdir=str(fold_dir),
                exp_label=f'{level_id}_fold{fold_idx}_retccl',
                attention_heatmaps=False,
            )
            
            print(f"      ✅ Entrenamiento completado")
            
            # Buscar modelo
            model_dirs = sorted([d for d in fold_dir.iterdir() 
                               if d.is_dir() and d.name[0].isdigit()])
            
            if len(model_dirs) > 0:
                latest_model = model_dirs[-1]
                print(f"      ✅ Modelo: {latest_model.name}")
                
                # CRÍTICO: Copiar mil_params.json → params.json
                mil_params_file = latest_model / "mil_params.json"
                params_file = latest_model / "params.json"
                
                if mil_params_file.exists() and not params_file.exists():
                    shutil.copy(mil_params_file, params_file)
                    print(f"      🔧 Fix: mil_params.json → params.json")
                
                # Extraer class mapping
                class_mapping = None
                if mil_params_file.exists():
                    with open(mil_params_file, 'r') as f:
                        mil_params = json.load(f)
                    
                    if 'outcome_labels' in mil_params:
                        outcome_labels = mil_params['outcome_labels']
                        
                        if isinstance(outcome_labels, dict) and outcome_col in outcome_labels:
                            labels = outcome_labels[outcome_col]
                            if isinstance(labels, list):
                                class_mapping = {i: label for i, label in enumerate(labels)}
                            elif isinstance(labels, dict):
                                class_mapping = {int(k): v for k, v in labels.items()}
                
                if class_mapping is None:
                    unique = sorted(df[outcome_col].unique())
                    class_mapping = {i: cls for i, cls in enumerate(unique)}
                
                # Guardar mapping
                with open(fold_dir / 'class_mapping.json', 'w') as f:
                    json.dump(class_mapping, f, indent=2)
                
                fold_result = {
                    'fold': fold_idx,
                    'status': 'success',
                    'train_slides': len(train_dataset.slides()),
                    'val_slides': len(val_dataset.slides()),
                    'model_dir': str(latest_model.relative_to(level_dir))
                }
                
                all_fold_results.append(fold_result)
                
            else:
                raise RuntimeError("No se encontró modelo")
                
        except Exception as e:
            print(f"      ❌ ERROR: {e}")
            traceback.print_exc()
            
            fold_result = {
                'fold': fold_idx,
                'status': 'failed',
                'error': str(e)
            }
            all_fold_results.append(fold_result)
    
    # Guardar CV splits
    pd.DataFrame(cv_splits_data).to_csv(level_dir / "cv_splits.csv", index=False)
    
    # Copiar class mapping al nivel
    successful = [f for f in all_fold_results if f['status'] == 'success']
    if len(successful) > 0:
        first_fold_dir = level_dir / f"fold_{successful[0]['fold']}"
        fold_mapping = first_fold_dir / "class_mapping.json"
        if fold_mapping.exists():
            shutil.copy(fold_mapping, level_dir / "class_mapping.json")
    
    # Resumen
    print(f"\n   ✅ Completado: {len(successful)}/{N_FOLDS} folds exitosos")
    
    return {
        'status': 'completed',
        'successful_folds': len(successful),
        'total_folds': N_FOLDS,
        'all_folds': all_fold_results
    }

# ============================================================================
# MAIN
# ============================================================================

def main():
    
    print_banner()
    
    # Limpiar directorio anterior
    if MODELS_DIR.exists():
        print(f"⚠️  Limpiando: {MODELS_DIR}")
        shutil.rmtree(MODELS_DIR)
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✅ Directorio listo: {MODELS_DIR}\n")
    
    # Entrenar cada nivel
    all_results = {}
    
    for level_id, level_config in LEVEL_CONFIGS.items():
        try:
            result = train_level(level_id, level_config)
            all_results[level_id] = result
        except Exception as e:
            print(f"\n❌ ERROR en {level_id}: {e}")
            traceback.print_exc()
            all_results[level_id] = {'status': 'failed', 'error': str(e)}
    
    # Resumen final
    print("\n" + "="*100)
    print("📊 RESUMEN FINAL")
    print("="*100 + "\n")
    
    for level_id, result in all_results.items():
        status = result.get('status')
        name = LEVEL_CONFIGS[level_id]['name']
        
        if status == 'completed':
            success = result['successful_folds']
            total = result['total_folds']
            print(f"✅ {name}: {success}/{total} folds")
        elif status == 'skipped':
            print(f"⏭️  {name}: Skipped")
        else:
            print(f"❌ {name}: Failed")
    
    # Guardar resultados
    results_file = MODELS_DIR / "training_results.json"
    with open(results_file, 'w') as f:
        json.dump({
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'config': {
                'n_folds': N_FOLDS,
                'test_size': TEST_SIZE,
                'mil_params': MIL_PARAMS
            },
            'results': all_results
        }, f, indent=2, default=str)
    
    print(f"\n💾 Resultados: {results_file}")
    
    print("\n" + "="*100)
    print("✅ ENTRENAMIENTO COMPLETADO")
    print("="*100)
    
    print(f"\n💡 Próximo paso:")
    print(f"   Ejecutar script de generación de predicciones separado")
    print(f"   (se creará después del entrenamiento)")

if __name__ == '__main__':
    main()