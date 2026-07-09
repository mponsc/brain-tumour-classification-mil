#!/usr/bin/env python3
"""
Script para generar predicciones completas usando validación cruzada - RetCCL
Incluye TRAIN, VAL y TEST
"""

import slideflow as sf
from pathlib import Path
import pandas as pd
import numpy as np
import json

# =====================================================
# CONFIGURACIÓN - RETCCL CV
# =====================================================
PROJECT_PATH = "/home/mponcal/TFM/TFM_project"
ANNOTATIONS = "/home/mponcal/TFM/data/annotation_diagnosis.csv"
OUTCOME = "diagnosis"  # Sin encoding manual
MIL_OUTDIR = "/home/mponcal/TFM/TFM_project/models/mil_retccl_cv_diagnosis_17classes_GUI"
BAGS_DIR = "/home/mponcal/TFM/TFM_project/models/bags_retccl"
TILE_PX = 256
TILE_UM = '10x'
N_FOLDS = 5

print("=" * 80)
print("🔄 GENERANDO PREDICCIONES COMPLETAS - RETCCL CV: TRAIN + VAL + TEST")
print("=" * 80)
print(f"   🧠 Feature extractor: RetCCL (2048 dims)")
print(f"   📊 K-Folds: {N_FOLDS}")
print("=" * 80)

# =====================================================
# CARGAR MAPPING DE CLASES (CRÍTICO)
# =====================================================
print("\n[0/6] 🔑 Cargando mapping de clases del entrenamiento...")

mapping_file = Path(MIL_OUTDIR) / "class_mapping_retccl.json"

if not mapping_file.exists():
    raise FileNotFoundError(f"No se encontró {mapping_file}")

with open(mapping_file, "r") as f:
    class_mapping = json.load(f)

print("      ✅ Mapping cargado correctamente")
print(f"      Clases: {len(class_mapping)}")

# Verificar que el mapping tiene nombres, no números
if class_mapping["0"] == "0":
    raise ValueError("❌ class_mapping_retccl.json contiene números. Ejecuta CV_KFOLD_RETCCL.py de nuevo.")

print(f"\n      📋 Primeras 3 clases del mapping:")
for i in range(min(3, len(class_mapping))):
    print(f"         Clase {i}: {class_mapping[str(i)]}")

# =====================================================
# CARGAR ANOTACIONES (SIN ENCODING MANUAL)
# =====================================================
print("\n[1/6] 🔧 Cargando anotaciones...")

df_annot = pd.read_csv(ANNOTATIONS)
df_annot['patient'] = df_annot['slide']

temp_annotations = "/tmp/annotations_slide_as_patient_retccl_cv.csv"
df_annot.to_csv(temp_annotations, index=False)

print("      ✅ Anotaciones cargadas correctamente")
print(f"      Total slides: {len(df_annot)}")

# =====================================================
# CARGAR PROYECTO Y DATASET
# =====================================================
print("\n[2/6] 📂 Cargando proyecto...")

P = sf.load_project(PROJECT_PATH)
P.annotations = temp_annotations

dataset = P.dataset(tile_px=TILE_PX, tile_um=TILE_UM)

# Cargar splits generales
splits_file = Path(MIL_OUTDIR) / "cv_splits.csv"
if not splits_file.exists():
    raise FileNotFoundError(f"No se encontró {splits_file}")

df_splits = pd.read_csv(splits_file)

print(f"      ✅ Dataset cargado: {len(dataset.slides())} slides")
print(f"      📊 Splits en cv_splits.csv:")
print(f"         Train: {len(df_splits[df_splits['split'] == 'train'])} slides")
print(f"         Val:   {len(df_splits[df_splits['split'] == 'val'])} slides")

# =====================================================
# ENCONTRAR MODELOS DE CADA FOLD
# =====================================================
print("\n[3/6] 🎯 Encontrando modelos de cada fold...")

fold_dirs = []
for fold_idx in range(N_FOLDS):
    # Buscar la carpeta fold_X
    fold_base_dir = Path(MIL_OUTDIR) / f"fold_{fold_idx}"
    
    if not fold_base_dir.exists():
        raise RuntimeError(f"❌ No se encontró carpeta {fold_base_dir}")
    
    # Buscar carpetas que empiecen con dígitos (formato: 00000-fold0_retccl)
    subfolders = sorted([d for d in fold_base_dir.iterdir() 
                        if d.is_dir() and d.name[0].isdigit()])
    
    if len(subfolders) == 0:
        print(f"      ❌ No hay subcarpetas con modelos en {fold_base_dir}")
        print(f"      Contenido de {fold_base_dir.name}:")
        for item in fold_base_dir.iterdir():
            print(f"         - {item.name}")
        raise RuntimeError(f"❌ No se encontró modelo dentro de {fold_base_dir}")
    
    # Tomar la subcarpeta más reciente (la última alfabéticamente)
    fold_dir = subfolders[-1]
    fold_dirs.append(fold_dir)
    print(f"      ✅ Fold {fold_idx}: {fold_dir.name}")

# =====================================================
# CARGAR KFOLD SPLITS
# =====================================================
print("\n[4/6] 📋 Cargando splits de K-fold...")

kfold_splits_file = Path(MIL_OUTDIR) / "kfold_splits.json"
if not kfold_splits_file.exists():
    raise FileNotFoundError(f"No se encontró {kfold_splits_file}")

with open(kfold_splits_file, "r") as f:
    kfold_splits = json.load(f)

# Cargar test split
test_split_file = Path(MIL_OUTDIR) / "test_split.csv"
if test_split_file.exists():
    df_test_split = pd.read_csv(test_split_file)
    test_slides = df_test_split["slide"].tolist()
    print(f"      ✅ Test set: {len(test_slides)} slides")
else:
    print("      ⚠️  No se encontró test_split.csv")
    test_slides = []

# Obtener slides de train+val (excluir test)
if len(test_slides) > 0:
    train_val_slides = [s for s in df_annot['slide'].tolist() if s not in test_slides]
else:
    train_val_slides = df_splits[df_splits['split'].isin(['train', 'val'])]['slide'].unique().tolist()

print(f"      ✅ Train+Val: {len(train_val_slides)} slides")
print(f"      ✅ K-fold splits cargados: {len(kfold_splits)} folds")

# =====================================================
# GENERAR PREDICCIONES PARA TEST SET
# =====================================================
print("\n[5/6] 🔮 Generando predicciones...")
print("=" * 80)

all_predictions = []

if len(test_slides) > 0:
    print("\n📊 EVALUANDO TEST SET (independiente) CON RETCCL...")
    print(f"   Slides en test: {len(test_slides)}")
    
    test_dataset = dataset.filter({"slide": test_slides})
    
    for fold_idx, fold_dir in enumerate(fold_dirs):
        print(f"\n   🔄 Fold {fold_idx} → Test set...")
        
        try:
            df_pred = P.evaluate_mil(
                str(fold_dir),
                outcomes=OUTCOME,  # "diagnosis" directamente
                dataset=test_dataset,
                bags=BAGS_DIR,
                attention_heatmaps=False,
            )
            
            df_pred["fold"] = fold_idx
            df_pred["split"] = "test"
            all_predictions.append(df_pred)
            
            print(f"      ✅ {len(df_pred)} predicciones generadas")
            
        except Exception as e:
            print(f"      ❌ Error: {e}")

# =====================================================
# GENERAR PREDICCIONES PARA CADA FOLD (TRAIN + VAL)
# =====================================================
print("\n" + "=" * 80)
print("📊 EVALUANDO TRAIN Y VAL DE CADA FOLD - RETCCL...")
print("=" * 80)

for fold_idx, fold_dir in enumerate(fold_dirs):
    print(f"\n{'='*80}")
    print(f"🔥 FOLD {fold_idx} - RETCCL")
    print(f"{'='*80}")
    
    # Obtener índices de train y val de este fold
    fold_key = f"fold_{fold_idx}"
    if fold_key not in kfold_splits:
        print(f"   ⚠️  No se encontró '{fold_key}' en kfold_splits.json, saltando...")
        continue
    
    train_indices = kfold_splits[fold_key]["train"]
    val_indices = kfold_splits[fold_key]["val"]
    
    # Convertir índices a slides
    train_slides_fold = [train_val_slides[i] for i in train_indices if i < len(train_val_slides)]
    val_slides_fold = [train_val_slides[i] for i in val_indices if i < len(train_val_slides)]
    
    print(f"\n   📊 Estadísticas del fold:")
    print(f"      Train: {len(train_slides_fold)} slides")
    print(f"      Val:   {len(val_slides_fold)} slides")
    
    # ============================================
    # PREDICCIONES DE TRAIN
    # ============================================
    print(f"\n   🔄 Generando predicciones de TRAIN...")
    
    if len(train_slides_fold) == 0:
        print(f"      ⚠️  No hay slides de train para fold {fold_idx}")
    else:
        train_dataset_fold = dataset.filter({"slide": train_slides_fold})
        
        try:
            df_pred_train = P.evaluate_mil(
                str(fold_dir),
                outcomes=OUTCOME,  # "diagnosis" directamente
                dataset=train_dataset_fold,
                bags=BAGS_DIR,
                attention_heatmaps=False,
            )
            
            df_pred_train["fold"] = fold_idx
            df_pred_train["split"] = "train"
            all_predictions.append(df_pred_train)
            
            # Calcular accuracy rápida
            prob_cols = [col for col in df_pred_train.columns if col.startswith('y_pred') and len(col) > 6]
            if len(prob_cols) > 0:
                train_acc = (df_pred_train['y_true'] == df_pred_train[prob_cols].values.argmax(axis=1)).mean()
                print(f"      ✅ {len(df_pred_train)} predicciones | Accuracy: {train_acc:.1%}")
            else:
                print(f"      ✅ {len(df_pred_train)} predicciones generadas")
            
        except Exception as e:
            print(f"      ❌ Error en train: {e}")
    
    # ============================================
    # PREDICCIONES DE VAL
    # ============================================
    print(f"\n   🔄 Generando predicciones de VAL...")
    
    if len(val_slides_fold) == 0:
        print(f"      ⚠️  No hay slides de val para fold {fold_idx}")
    else:
        val_dataset_fold = dataset.filter({"slide": val_slides_fold})
        
        try:
            df_pred_val = P.evaluate_mil(
                str(fold_dir),
                outcomes=OUTCOME,  # "diagnosis" directamente
                dataset=val_dataset_fold,
                bags=BAGS_DIR,
                attention_heatmaps=False,
            )
            
            df_pred_val["fold"] = fold_idx
            df_pred_val["split"] = "val"
            all_predictions.append(df_pred_val)
            
            # Calcular accuracy rápida
            prob_cols = [col for col in df_pred_val.columns if col.startswith('y_pred') and len(col) > 6]
            if len(prob_cols) > 0:
                val_acc = (df_pred_val['y_true'] == df_pred_val[prob_cols].values.argmax(axis=1)).mean()
                print(f"      ✅ {len(df_pred_val)} predicciones | Accuracy: {val_acc:.1%}")
            else:
                print(f"      ✅ {len(df_pred_val)} predicciones generadas")
            
        except Exception as e:
            print(f"      ❌ Error en val: {e}")

# =====================================================
# COMBINAR Y GUARDAR RESULTADOS
# =====================================================
print("\n" + "=" * 80)
print("💾 GUARDANDO RESULTADOS - RETCCL CV...")
print("=" * 80)

if len(all_predictions) == 0:
    raise RuntimeError("❌ No se generó ninguna predicción")

# Combinar todas las predicciones
df_all = pd.concat(all_predictions, ignore_index=True)

print(f"\n✅ Predicciones totales: {len(df_all)} registros")
print("\n📊 Distribución por fold y split:")
distribution = df_all.groupby(["fold", "split"]).size()
print(distribution)

# =====================================================
# CALCULAR y_pred SI NO EXISTE
# =====================================================
print("\n📋 Verificando columnas del DataFrame...")

if 'y_pred' not in df_all.columns:
    print("      ⚠️  Columna 'y_pred' no encontrada, calculándola desde probabilidades...")
    
    # Detectar columnas de probabilidad
    prob_cols = [col for col in df_all.columns 
                 if col.startswith('y_pred') and len(col) > 6 and col[6:].isdigit()]
    
    if len(prob_cols) == 0:
        prob_cols = [col for col in df_all.columns if col.startswith('y_pred_')]
    
    if len(prob_cols) == 0:
        prob_cols = [col for col in df_all.columns if col.startswith(f'{OUTCOME}-')]
    
    if len(prob_cols) > 0:
        print(f"      Columnas de probabilidad encontradas: {len(prob_cols)}")
        df_all['y_pred'] = df_all[prob_cols].values.argmax(axis=1)
        print(f"      ✅ y_pred calculada")
    else:
        raise ValueError("No se encontraron columnas de probabilidad")

# Guardar resultados
output_dir = Path(MIL_OUTDIR)
output_parquet = output_dir / "predictions_complete_cv_retccl.parquet"
output_csv = output_dir / "predictions_complete_cv_retccl.csv"

df_all.to_parquet(output_parquet, index=False)
df_all.to_csv(output_csv, index=False)

print(f"\n💾 Guardado:")
print(f"   • {output_parquet.name}")
print(f"   • {output_csv.name}")

# Verificación final
print("\n📈 Verificación final:")
print(f"   • Clases únicas en y_true: {df_all['y_true'].nunique()}")
print(f"   • Rango de y_true: {df_all['y_true'].min()} - {df_all['y_true'].max()}")
print(f"   • Clases únicas en y_pred: {df_all['y_pred'].nunique()}")
print(f"   • Rango de y_pred: {df_all['y_pred'].min()} - {df_all['y_pred'].max()}")
print(f"   • Folds únicos: {sorted(df_all['fold'].unique())}")
print(f"   • Splits únicos: {sorted(df_all['split'].unique())}")

# =====================================================
# GENERAR RESUMEN POR FOLD Y SPLIT
# =====================================================
print("\n" + "=" * 80)
print("📊 RESUMEN DE ACCURACY POR FOLD Y SPLIT - RETCCL")
print("=" * 80)

fold_summary = []

for fold_idx in range(N_FOLDS):
    fold_data = df_all[df_all['fold'] == fold_idx]
    
    for split in ['train', 'val', 'test']:
        split_data = fold_data[fold_data['split'] == split]
        if len(split_data) == 0:
            continue
        
        accuracy = (split_data['y_true'] == split_data['y_pred']).mean()
        
        fold_summary.append({
            'fold': fold_idx,
            'split': split,
            'n_samples': len(split_data),
            'accuracy': accuracy
        })

df_summary = pd.DataFrame(fold_summary)

# Mostrar resumen ordenado
print("\n" + "=" * 80)
for fold_idx in range(N_FOLDS):
    fold_data = df_summary[df_summary['fold'] == fold_idx]
    if len(fold_data) == 0:
        continue
    
    print(f"\n📊 Fold {fold_idx}:")
    for _, row in fold_data.iterrows():
        split_emoji = {"train": "🔵", "val": "🟡", "test": "🟢"}
        emoji = split_emoji.get(row['split'], "⚪")
        print(f"   {emoji} {row['split'].upper():5s}: {row['accuracy']:6.1%} ({row['n_samples']:4d} slides)")

# Calcular promedios
print("\n" + "=" * 80)
print("📊 PROMEDIOS GLOBALES - RETCCL:")
print("=" * 80)

for split in ['train', 'val', 'test']:
    split_data = df_summary[df_summary['split'] == split]
    if len(split_data) > 0:
        mean_acc = split_data['accuracy'].mean()
        std_acc = split_data['accuracy'].std()
        split_emoji = {"train": "🔵", "val": "🟡", "test": "🟢"}
        emoji = split_emoji.get(split, "⚪")
        print(f"\n{emoji} {split.upper()}:")
        print(f"   Accuracy: {mean_acc:.1%} ± {std_acc:.1%}")
        print(f"   Slides:   {split_data['n_samples'].sum():4d} total")

# Guardar resumen
summary_file = output_dir / "fold_summary_retccl.csv"
df_summary.to_csv(summary_file, index=False)
print(f"\n💾 Resumen guardado en: {summary_file.name}")

print("\n" + "=" * 80)
print("✅ GENERACIÓN DE PREDICCIONES COMPLETADA - RETCCL CV")
print("=" * 80)
print(f"\n🧠 Feature extractor: RetCCL (2048 dims)")
print(f"📊 Preentrenado: 32K WSIs histopatológicas")
print(f"\n💡 Siguiente paso:")
print(f"   Ejecutar script de análisis y visualización de resultados CV")
print(f"   Comparar con ResNet18 CV baseline")
print("=" * 80)