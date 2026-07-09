"""
Script de K-Fold Cross-Validation - RetCCL
"""

import slideflow as sf
from slideflow.mil import mil_config
import os
from pathlib import Path
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import StratifiedKFold, train_test_split
from datetime import datetime
import warnings
import shutil
warnings.filterwarnings('ignore')

# =====================================================
# CONFIGURACIÓN - RETCCL
# =====================================================
PROJECT_PATH = "/home/mponcal/TFM/TFM_project"
ANNOTATIONS = "/home/mponcal/TFM/data/annotation_diagnosis.csv"
OUTCOME = "diagnosis"  # Sin encoding manual
BAGS_DIR = "/home/mponcal/TFM/TFM_project/models/bags_retccl"
TILE_PX = 256
TILE_UM = '10x'

# Configuración de splits
TEST_SIZE = 0.15  # 15% para test independiente
K_FOLDS = 5       # 5-fold CV sobre el 85% restante
RANDOM_STATE = 42

# Configuración de entrenamiento MIL
MIL_CONFIG = {
    'epochs': 32,
    'batch_size': 32,
    'lr': 1e-4,
    'weighted_loss': True,
    'fit_one_cycle': True,
}

# Directorio de salida (SE SOBREESCRIBIRÁ)
CV_OUTDIR = Path(PROJECT_PATH) / "models" / "mil_retccl_cv_diagnosis_17classes_GUI"

# LIMPIAR DIRECTORIO ANTERIOR SI EXISTE
if CV_OUTDIR.exists():
    print(f"⚠️  Limpiando directorio anterior: {CV_OUTDIR}")
    shutil.rmtree(CV_OUTDIR)
    print(f"   ✅ Directorio limpiado")

CV_OUTDIR.mkdir(parents=True, exist_ok=True)

TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')

# =====================================================
# BANNER INICIAL
# =====================================================
print("=" * 90)
print("🔬 K-FOLD CROSS-VALIDATION CON RETCCL + TEST SET INDEPENDIENTE")
print("=" * 90)
print(f"   📅 Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"   🧠 Feature extractor: RetCCL")
print(f"   📊 Preentrenado: 32K WSIs histopatológicas")
print(f"   📊 Feature dims: 2048 (vs ResNet18: 512)")
print(f"   📊 Test set: {TEST_SIZE*100:.0f}% (independiente)")
print(f"   📊 Train+Val: {(1-TEST_SIZE)*100:.0f}% (para CV)")
print(f"   📊 K-folds: {K_FOLDS}")
print(f"   🎲 Random state: {RANDOM_STATE}")
print(f"   📁 Output: {CV_OUTDIR.name}/")
print(f"   🧠 Feature bags: {BAGS_DIR}")
print("=" * 90)

# =====================================================
# PASO 1: CARGAR Y PREPARAR DATOS
# =====================================================
print("\n[PASO 1/5] 📂 Cargando y preparando datos...")

df_annot = pd.read_csv(ANNOTATIONS)
print(f"   Total slides en CSV: {len(df_annot)}")

df_annot['patient'] = df_annot['slide']

if df_annot[OUTCOME].isnull().any():
    print(f"   ⚠️  Encontrados {df_annot[OUTCOME].isnull().sum()} slides sin diagnóstico")
    df_annot = df_annot.dropna(subset=[OUTCOME])

print(f"   ✅ Dataset limpio: {len(df_annot)} slides")
print(f"   ✅ Total clases: {df_annot[OUTCOME].nunique()}")

print(f"\n   📊 Distribución de diagnósticos (top 10):")
diagnosis_counts = df_annot[OUTCOME].value_counts()
for diagnosis, count in diagnosis_counts.head(10).items():
    diagnosis_short = diagnosis[:60] + "..." if len(diagnosis) > 60 else diagnosis
    print(f"      • {diagnosis_short}: {count} slides")

# =====================================================
# PASO 2: CREAR TEST SET INDEPENDIENTE
# =====================================================
print(f"\n[PASO 2/5] ✂️  Creando test set independiente (stratified)...")

slides = df_annot['slide'].values
diagnoses = df_annot[OUTCOME].values

# Split inicial: Train+Val vs Test
train_val_slides, test_slides, train_val_diagnoses, test_diagnoses = train_test_split(
    slides, 
    diagnoses, 
    test_size=TEST_SIZE, 
    random_state=RANDOM_STATE,
    stratify=diagnoses
)

print(f"\n   ✅ Split inicial:")
print(f"      Train+Val: {len(train_val_slides):4d} slides ({len(train_val_slides)/len(slides)*100:.1f}%)")
print(f"      Test:      {len(test_slides):4d} slides ({len(test_slides)/len(slides)*100:.1f}%)")

# Guardar test set
test_split_data = []
for slide in test_slides:
    test_split_data.append({'slide': slide, 'split': 'test'})

pd.DataFrame(test_split_data).to_csv(CV_OUTDIR / "test_split.csv", index=False)
print(f"\n   💾 Test set guardado en: test_split.csv")

# =====================================================
# PASO 3: CREAR K-FOLD SPLITS (SOLO SOBRE TRAIN+VAL)
# =====================================================
print(f"\n[PASO 3/5] ✂️  Creando {K_FOLDS}-Fold CV sobre Train+Val...")

skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_STATE)

kfold_splits = {}
cv_splits_data = []

for fold_idx, (train_idx, val_idx) in enumerate(skf.split(train_val_slides, train_val_diagnoses)):
    train_slides = train_val_slides[train_idx].tolist()
    val_slides = train_val_slides[val_idx].tolist()
    
    kfold_splits[f"fold_{fold_idx}"] = {
        'train': train_idx.tolist(),
        'val': val_idx.tolist()
    }
    
    # Agregar al CSV de splits
    for slide in train_slides:
        cv_splits_data.append({'slide': slide, 'split': 'train', 'fold': fold_idx})
    for slide in val_slides:
        cv_splits_data.append({'slide': slide, 'split': 'val', 'fold': fold_idx})
    
    print(f"\n   Fold {fold_idx}:")
    print(f"      Train: {len(train_slides):4d} slides ({len(train_slides)/len(train_val_slides)*100:.1f}% de train+val)")
    print(f"      Val:   {len(val_slides):4d} slides ({len(val_slides)/len(train_val_slides)*100:.1f}% de train+val)")

# Guardar configuración de K-fold
with open(CV_OUTDIR / "kfold_splits.json", 'w') as f:
    json.dump(kfold_splits, f, indent=2)

# Guardar CSV con todos los splits
pd.DataFrame(cv_splits_data).to_csv(CV_OUTDIR / "cv_splits.csv", index=False)

print(f"\n   💾 Splits guardados:")
print(f"      • kfold_splits.json (índices para cada fold)")
print(f"      • cv_splits.csv (asignación completa)")

# =====================================================
# PASO 4: VERIFICAR FEATURE BAGS DE RETCCL
# =====================================================
print(f"\n[PASO 4/5] 🧠 Verificando feature bags de RetCCL...")
print(f"   Feature extractor: RetCCL")
print(f"   Preentrenado: 32K WSIs histopatológicas")
print(f"   Feature dims: 2048")

existing_bags = len(list(Path(BAGS_DIR).glob("*.pt"))) if Path(BAGS_DIR).exists() else 0

if existing_bags > 0:
    print(f"   ✅ Encontrados {existing_bags} feature bags de RetCCL")
    print(f"   ⏭️  Reutilizando bags existentes")
else:
    print(f"   ❌ No se encontraron feature bags de RetCCL")
    raise RuntimeError("Por favor genera los feature bags de RetCCL primero")

# =====================================================
# PASO 5: ENTRENAR MODELOS PARA CADA FOLD
# =====================================================
print(f"\n[PASO 5/5] 🚀 Entrenando modelos RetCCL para cada fold...")
print(f"   ⏱️  Tiempo estimado total: ~{K_FOLDS * 3} minutos")
print("=" * 90)

config = mil_config(
    model="attention_mil",
    **MIL_CONFIG
)

print(f"\n   📋 Configuración MIL:")
print(f"      • Modelo: Attention MIL")
print(f"      • Epochs: {MIL_CONFIG['epochs']}")
print(f"      • Batch size: {MIL_CONFIG['batch_size']}")
print(f"      • Learning rate: {MIL_CONFIG['lr']}")
print(f"      • Weighted loss: {MIL_CONFIG['weighted_loss']}")
print(f"      • Fit one cycle: {MIL_CONFIG['fit_one_cycle']}")
print(f"      • Features: RetCCL (2048 dims)")
print("")

cv_results = {
    'config': {
        'k_folds': K_FOLDS,
        'test_size': TEST_SIZE,
        'random_state': RANDOM_STATE,
        'outcome': OUTCOME,
        'mil_config': MIL_CONFIG,
        'feature_extractor': 'RetCCL',
        'feature_dims': 2048,
        'pretrained_on': '32K WSIs histopathology',
        'timestamp': TIMESTAMP
    },
    'folds': []
}

for fold_idx in range(K_FOLDS):
    print("\n" + "=" * 90)
    print(f"🔥 ENTRENANDO FOLD {fold_idx}/{K_FOLDS-1} - RETCCL")
    print("=" * 90)
    
    fold_dir = CV_OUTDIR / f"fold_{fold_idx}"
    fold_dir.mkdir(exist_ok=True)
    
    # Obtener splits de este fold
    train_indices = kfold_splits[f"fold_{fold_idx}"]['train']
    val_indices = kfold_splits[f"fold_{fold_idx}"]['val']
    
    fold_train_slides = train_val_slides[train_indices].tolist()
    fold_val_slides = train_val_slides[val_indices].tolist()
    
    print(f"\n   [Fold {fold_idx}] 📁 Preparando archivos...")
    
    temp_annotations = fold_dir / "annotations_temp.csv"
    df_annot.to_csv(temp_annotations, index=False)
    
    # Guardar splits de este fold
    split_data = []
    for slide in fold_train_slides:
        split_data.append({'slide': slide, 'split': 'train'})
    for slide in fold_val_slides:
        split_data.append({'slide': slide, 'split': 'val'})
    
    pd.DataFrame(split_data).to_csv(fold_dir / "fold_splits.csv", index=False)
    
    print(f"   [Fold {fold_idx}] 🔧 Cargando proyecto Slideflow...")
    
    P = sf.load_project(PROJECT_PATH)
    P.annotations = str(temp_annotations)
    dataset = P.dataset(tile_px=TILE_PX, tile_um=TILE_UM)
    
    train_dataset = dataset.filter({'slide': fold_train_slides})
    val_dataset = dataset.filter({'slide': fold_val_slides})
    
    print(f"      ✅ Train: {len(train_dataset.slides())} slides")
    print(f"      ✅ Val:   {len(val_dataset.slides())} slides")
    
    train_labels = train_dataset.labels(OUTCOME)[1]
    val_labels = val_dataset.labels(OUTCOME)[1]
    print(f"      📊 Train: {len(set(train_labels))} clases únicas")
    print(f"      📊 Val:   {len(set(val_labels))} clases únicas")
    
    print(f"\n   [Fold {fold_idx}] 🎯 Entrenando modelo MIL con RetCCL...")
    print(f"      ⏱️  Tiempo estimado: 3-5 minutos")
    
    try:
        results = P.train_mil(
        config=config,
        outcomes=OUTCOME,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        bags=BAGS_DIR,
        outdir=str(fold_dir),
        exp_label=f'fold{fold_idx}_retccl_gui',
        attention_heatmaps=True,
        cmap="magma",
        interpolation=None,
    )
        
        print(f"\n   [Fold {fold_idx}] ✅ Entrenamiento completado")
        
        # Buscar directorio del modelo
        model_dirs = sorted([d for d in fold_dir.iterdir() if d.is_dir() and d.name[0].isdigit()])
        
        print(f"      🔍 Buscando modelos en: {fold_dir}")
        print(f"      📁 Directorios encontrados: {[d.name for d in model_dirs]}")
        
        if len(model_dirs) > 0:
            latest_model = model_dirs[-1]
            print(f"      ✅ Modelo encontrado: {latest_model.name}")
            
            mil_params_file = latest_model / "mil_params.json"
            
            # Extraer class mapping
            class_mapping = None
            if mil_params_file.exists():
                print(f"      📄 Leyendo mil_params.json...")
                with open(mil_params_file, 'r') as f:
                    mil_params = json.load(f)
                
                if 'outcome_labels' in mil_params:
                    outcome_labels = mil_params['outcome_labels']
                    print(f"      📋 outcome_labels encontrado: {type(outcome_labels)}")
                    
                    if isinstance(outcome_labels, dict) and OUTCOME in outcome_labels:
                        labels = outcome_labels[OUTCOME]
                        if isinstance(labels, list):
                            class_mapping = {i: label for i, label in enumerate(labels)}
                        elif isinstance(labels, dict):
                            class_mapping = {int(k): v for k, v in labels.items()}
                    elif isinstance(outcome_labels, list):
                        class_mapping = {i: label for i, label in enumerate(outcome_labels)}
            
            # Fallback: usar clases únicas del dataset
            if class_mapping is None:
                print(f"      ⚠️  No se pudo extraer mapping de mil_params.json")
                print(f"      🔄 Generando mapping desde dataset...")
                unique_diagnoses = sorted(df_annot[OUTCOME].unique())
                class_mapping = {i: diagnosis for i, diagnosis in enumerate(unique_diagnoses)}
            
            # Guardar class mapping
            with open(fold_dir / 'class_mapping_retccl.json', 'w') as f:
                json.dump(class_mapping, f, indent=2)
            
            print(f"      ✅ Class mapping guardado: {len(class_mapping)} clases")
            
            # Verificar que existe predictions.parquet
            predictions_file = latest_model / "predictions.parquet"
            has_predictions = predictions_file.exists()
            
            fold_result = {
                'fold': fold_idx,
                'status': 'success',
                'train_slides': len(train_dataset.slides()),
                'val_slides': len(val_dataset.slides()),
                'n_classes': len(class_mapping),
                'model_dir': str(latest_model.relative_to(CV_OUTDIR)),
                'has_predictions': has_predictions,
                'feature_extractor': 'RetCCL',
                'feature_dims': 2048
            }
            
            print(f"      📋 Modelo guardado en: {latest_model.name}")
            print(f"      {'✅' if has_predictions else '⚠️'} Predictions: {'Sí' if has_predictions else 'No'}")
            
            cv_results['folds'].append(fold_result)
        else:
            raise RuntimeError(f"No se encontraron directorios de modelo en {fold_dir}")
        
    except Exception as e:
        print(f"\n   [Fold {fold_idx}] ❌ ERROR durante el entrenamiento")
        print(f"      {str(e)}")
        
        import traceback
        print("\n      Traceback completo:")
        traceback.print_exc()
        
        fold_result = {
            'fold': fold_idx,
            'status': 'failed',
            'error': str(e)
        }
        cv_results['folds'].append(fold_result)
        
        # Continuar con el siguiente fold
        print(f"\n      ⏭️  Continuando con el siguiente fold...")

# =====================================================
# RESUMEN FINAL
# =====================================================
print("\n" + "=" * 90)
print("📊 RESUMEN DE ENTRENAMIENTO - RETCCL")
print("=" * 90)

successful_folds = [f for f in cv_results['folds'] if f['status'] == 'success']

cv_results['summary'] = {
    'successful_folds': len(successful_folds),
    'failed_folds': K_FOLDS - len(successful_folds),
    'test_slides': len(test_slides),
    'train_val_slides': len(train_val_slides),
    'feature_extractor': 'RetCCL',
    'feature_dims': 2048
}

print(f"\n   ✅ Folds exitosos: {len(successful_folds)}/{K_FOLDS}")
print(f"\n   📊 Splits finales:")
print(f"      • Test set independiente: {len(test_slides)} slides ({TEST_SIZE*100:.0f}%)")
print(f"      • Train+Val (CV): {len(train_val_slides)} slides ({(1-TEST_SIZE)*100:.0f}%)")

if len(successful_folds) < K_FOLDS:
    failed_folds = [f['fold'] for f in cv_results['folds'] if f['status'] == 'failed']
    print(f"   ❌ Folds fallidos: {failed_folds}")

# Guardar resultados
with open(CV_OUTDIR / "cv_results.json", 'w') as f:
    json.dump(cv_results, f, indent=2)

print(f"\n   💾 Resultados guardados en: cv_results.json")

# Copiar class mapping al directorio raíz
if len(successful_folds) > 0:
    first_fold = successful_folds[0]
    fold_dir = CV_OUTDIR / f"fold_{first_fold['fold']}"
    fold_mapping = fold_dir / "class_mapping_retccl.json"
    
    if fold_mapping.exists():
        shutil.copy(fold_mapping, CV_OUTDIR / "class_mapping_retccl.json")
        print(f"   ✅ Class mapping copiado al directorio raíz")

print("\n" + "=" * 90)
if len(successful_folds) == K_FOLDS:
    print("✅ K-FOLD CROSS-VALIDATION COMPLETADO EXITOSAMENTE - RETCCL")
else:
    print(f"⚠️  K-FOLD CROSS-VALIDATION COMPLETADO CON {K_FOLDS - len(successful_folds)} ERRORES")
print("=" * 90)

print(f"\n📁 Estructura final:")
print(f"   {CV_OUTDIR.name}/")
print(f"   ├── class_mapping_retccl.json")
print(f"   ├── cv_results.json")
print(f"   ├── kfold_splits.json")
print(f"   ├── cv_splits.csv")
print(f"   ├── test_split.csv  ← TEST SET INDEPENDIENTE")
for fold_idx in range(K_FOLDS):
    result = next((r for r in cv_results['folds'] if r['fold'] == fold_idx), None)
    if result:
        status_icon = "✅" if result['status'] == 'success' else "❌"
        pred_icon = " 📊" if result.get('has_predictions', False) else ""
        print(f"   └── fold_{fold_idx}/  {status_icon}{pred_icon}")

print(f"\n📈 Comparación con ResNet18 CV:")
print(f"   ResNet18:")
print(f"      • Features: 512 dims")
print(f"      • Preentrenado: ImageNet (natural images)")
print(f"      • Test accuracy esperada: ~58%")
print(f"\n   RetCCL (este modelo):")
print(f"      • Features: 2048 dims (+300%)")
print(f"      • Preentrenado: 32K WSIs histopatológicas")
print(f"      • Test accuracy esperada: ~62-65% (+4-7%)")

if len(successful_folds) > 0:
    print(f"\n💡 Próximos pasos:")
    print(f"   1. Generar predicciones para cada fold (train+val)")
    print(f"   2. Generar predicciones para TEST SET independiente")
    print(f"   3. Agregar métricas de todos los folds")
    print(f"   4. Crear visualizaciones comparativas (boxplots)")
    print(f"   5. Calcular estadísticas (mean ± std across folds)")

print("\n" + "=" * 90)