import slideflow as sf
from slideflow.mil import mil_config
import os
from pathlib import Path
import pandas as pd
import numpy as np
import json

# =====================================================
# RUTAS
# =====================================================
PROJECT_PATH = "/home/mponcal/TFM/TFM_project"
ANNOTATIONS = "/home/mponcal/TFM/data/annotation_diagnosis.csv"
OUTCOME = "diagnosis"  # ← USAR DIRECTAMENTE diagnosis (sin encoding manual)
BAGS_DIR = "/home/mponcal/TFM/TFM_project/models/bags_resnet18"
MIL_OUTDIR = "/home/mponcal/TFM/TFM_project/models/mil_diagnosis_17classes"

# Parámetros
TILE_PX = 256
TILE_UM = '10x'

# SPLITS (70/15/15)
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# Crear directorios
os.makedirs(BAGS_DIR, exist_ok=True)
os.makedirs(MIL_OUTDIR, exist_ok=True)

# =====================================================
# PASO 1: CARGAR ANOTACIONES (SIN ENCODING MANUAL)
# =====================================================
print("=" * 80)
print("🚀 ENTRENAMIENTO MIL - 17 CLASES (TRAIN/VAL/TEST) - SLIDEFLOW MANEJA ENCODING")
print("=" * 80)

print("\n[1/7] 📂 Preparando anotaciones...")

# Cargar anotaciones
df_annot = pd.read_csv(ANNOTATIONS)
print(f"      Total slides en CSV: {len(df_annot)}")

# Hacer que cada slide sea su propio "paciente"
df_annot['patient'] = df_annot['slide']

# Guardar anotaciones procesadas (SIN diagnosis_encoded)
temp_annotations = "/tmp/annotations_slide_as_patient.csv"
df_annot.to_csv(temp_annotations, index=False)
print(f"      ✅ Anotaciones guardadas en: {temp_annotations}")

# Mostrar distribución de clases
print(f"\n      📋 Distribución de diagnósticos:")
diagnosis_counts = df_annot[OUTCOME].value_counts()
for diagnosis, count in diagnosis_counts.items():
    print(f"         {diagnosis}: {count} slides")

# =====================================================
# PASO 2: CARGAR PROYECTO CON ANOTACIONES PROCESADAS
# =====================================================
print("\n[2/7] 🔧 Cargando proyecto...")

P = sf.load_project(PROJECT_PATH)
P.annotations = temp_annotations
print("      ✅ Proyecto cargado con anotaciones")

# =====================================================
# PASO 3: CARGAR DATASET
# =====================================================
print("\n[3/7] 📊 Cargando dataset...")
print(f"      Configuración: {TILE_PX}px @ {TILE_UM}")

dataset = P.dataset(
    tile_px=TILE_PX,
    tile_um=TILE_UM
)

print("      ✅ Dataset cargado")
total_slides = len(dataset.slides())
print(f"      Total slides: {total_slides}")

# =====================================================
# PASO 4: SPLIT EN TRAIN/VAL/TEST (ESTRATIFICADO)
# =====================================================
print(f"\n[4/7] ✂️  Dividiendo dataset...")
print(f"      Split: {int(TRAIN_FRACTION*100)}% train / {int(VAL_FRACTION*100)}% val / {int(TEST_FRACTION*100)}% test")
print(f"      Estratificado por '{OUTCOME}' (mantiene proporciones)")
print(f"      ⚠️  Split a nivel de SLIDE (cada slide = paciente único)")

# Primera división: train vs (val+test)
train_val_fraction = VAL_FRACTION + TEST_FRACTION

train_ds, val_test_ds = dataset.split(
    labels=OUTCOME,  # ← USAR diagnosis directamente
    val_fraction=train_val_fraction
)

# Segunda división: val vs test
test_from_val_test = TEST_FRACTION / train_val_fraction

val_ds, test_ds = val_test_ds.split(
    labels=OUTCOME,
    val_fraction=test_from_val_test
)

n_train = len(train_ds.slides())
n_val = len(val_ds.slides())
n_test = len(test_ds.slides())

print(f"\n      ✅ Train: {n_train} slides ({n_train/total_slides*100:.1f}%)")
print(f"      ✅ Val:   {n_val} slides ({n_val/total_slides*100:.1f}%)")
print(f"      ✅ Test:  {n_test} slides ({n_test/total_slides*100:.1f}%)")

# Verificar distribución por clase
print(f"\n      📊 Distribución por clase en cada split:")

for split_name, split_ds in [('Train', train_ds), ('Val', val_ds), ('Test', test_ds)]:
    slides, labels = split_ds.labels(OUTCOME)
    unique_classes = len(set(labels))
    print(f"      {split_name}: {unique_classes} clases únicas")

# =====================================================
# PASO 5: GUARDAR SPLITS (PARA REPRODUCIBILIDAD)
# =====================================================
print(f"\n      💾 Guardando splits para reproducibilidad...")

splits_file = Path(MIL_OUTDIR) / "data_splits.csv"
splits_data = []

for slide in train_ds.slides():
    splits_data.append({"slide": slide, "split": "train"})
for slide in val_ds.slides():
    splits_data.append({"slide": slide, "split": "val"})
for slide in test_ds.slides():
    splits_data.append({"slide": slide, "split": "test"})

pd.DataFrame(splits_data).to_csv(splits_file, index=False)
print(f"      ✅ Splits guardados en: {splits_file}")

# =====================================================
# PASO 6: VERIFICAR FEATURE BAGS
# =====================================================
print("\n[5/7] 🧠 Verificando feature bags...")
print("      Feature extractor: ResNet18 (ImageNet)")

existing_bags = len(list(Path(BAGS_DIR).glob("*.pt"))) if Path(BAGS_DIR).exists() else 0

if existing_bags > 0:
    print(f"      ✅ Ya existen {existing_bags} bags")
    print(f"      ⏭️  Reutilizando bags existentes")
    
    # Verificar que existe bags_config.json
    bags_config = Path(BAGS_DIR) / "bags_config.json"
    if bags_config.exists():
        print(f"      ✅ Configuración de bags verificada")
    else:
        print(f"      ⚠️  No se encontró bags_config.json, pero continuando...")
else:
    print(f"      ⚠️  No hay bags, generando...")
    print(f"      🔄 Extrayendo features (esto tomará 2-4 horas)...")
    
    extractor = sf.build_feature_extractor(
        "resnet18_imagenet",
        tile_px=TILE_PX
    )
    
    dataset.generate_feature_bags(
        extractor,
        outdir=BAGS_DIR
    )
    print(f"      ✅ Feature bags generados")

# =====================================================
# PASO 7: ENTRENAR
# =====================================================
print("\n[6/7] 🎯 Configurando modelo MIL...")

config = mil_config(
    model="attention_mil",
    epochs=32,
    batch_size=32,
    lr=1e-4,
    weighted_loss=True,
    fit_one_cycle=True,
)

print("      Configuración:")
print(f"        • Modelo: Attention MIL")
print(f"        • Epochs: 32")
print(f"        • Batch size: 32")
print(f"        • Learning rate: 1e-4")
print(f"        • Weighted loss: ✅ (para desbalanceo)")
print(f"        • Fit one cycle: ✅")
print(f"        • Outcome: {OUTCOME} (Slideflow maneja encoding)")

print("\n[7/7] 🔥 ENTRENANDO...")
print("      ⏱️  Tiempo estimado: 2-3 minutos")
print("")

try:
    # SLIDEFLOW MANEJA EL ENCODING INTERNAMENTE
    results = P.train_mil(
        config=config,
        outcomes=OUTCOME,  # ← USAR diagnosis directamente
        train_dataset=train_ds,
        val_dataset=val_ds,
        bags=BAGS_DIR,
        outdir=MIL_OUTDIR,
        attention_heatmaps=False,
    )
    
    print("\n" + "=" * 80)
    print("✅ ENTRENAMIENTO COMPLETADO EXITOSAMENTE")
    print("=" * 80)
    
except Exception as e:
    print("\n" + "=" * 80)
    print("❌ ERROR DURANTE EL ENTRENAMIENTO")
    print("=" * 80)
    print(f"\nError: {str(e)}")
    print("\n📋 Stack trace:")
    import traceback
    traceback.print_exc()
    exit(1)

# =====================================================
# EXTRAER Y GUARDAR MAPPING REAL DEL MODELO
# =====================================================
print(f"\n📊 Extrayendo mapping de clases usado por Slideflow...")

model_dirs = sorted(Path(MIL_OUTDIR).glob("*-attention_mil-*"))
if len(model_dirs) > 0:
    latest_model = model_dirs[-1]
    
    # MÉTODO 1: Intentar extraer de mil_params.json
    mil_params_file = latest_model / "mil_params.json"
    class_mapping = None
    
    if mil_params_file.exists():
        with open(mil_params_file, 'r') as f:
            mil_params = json.load(f)
        
        print(f"      🔍 Inspeccionando mil_params.json...")
        
        # Intentar extraer outcome_labels
        if 'outcome_labels' in mil_params:
            outcome_labels = mil_params['outcome_labels']
            
            if isinstance(outcome_labels, dict) and OUTCOME in outcome_labels:
                labels = outcome_labels[OUTCOME]
                # Verificar si son strings o números
                if isinstance(labels[0], str):
                    class_mapping = {i: label for i, label in enumerate(labels)}
                    print(f"      ✅ Mapping extraído de mil_params.json")
    
    # MÉTODO 2: Si falló, crear mapping desde las anotaciones (orden alfabético)
    if class_mapping is None:
        print(f"      ⚠️  No se pudo extraer de mil_params.json, usando anotaciones")
        unique_diagnoses = sorted(df_annot[OUTCOME].unique())
        class_mapping = {i: diagnosis for i, diagnosis in enumerate(unique_diagnoses)}
        print(f"      ✅ Mapping creado desde anotaciones (orden alfabético)")
    
    # Guardar el mapping
    class_mapping_file = Path(MIL_OUTDIR) / 'class_mapping.json'
    with open(class_mapping_file, 'w') as f:
        json.dump(class_mapping, f, indent=2)
    
    print(f"\n      ✅ Mapping guardado en: {class_mapping_file}")
    print(f"\n      📋 Orden de clases:")
    for i, diagnosis in class_mapping.items():
        count = len(df_annot[df_annot[OUTCOME] == diagnosis])
        print(f"         Clase {i:2d}: {diagnosis} ({count} slides)")
else:
    print(f"      ❌ No se encontró ningún modelo entrenado")

# =====================================================
# RESUMEN FINAL
# =====================================================
print(f"\n📊 Resumen del entrenamiento:")
print(f"   • Train: {n_train} slides ({n_train/total_slides*100:.1f}%)")
print(f"   • Val:   {n_val} slides ({n_val/total_slides*100:.1f}%)")
print(f"   • Test:  {n_test} slides ({n_test/total_slides*100:.1f}%)")
print(f"   • Clases: {len(set(df_annot[OUTCOME]))}")
print(f"   • Encoding: Automático por Slideflow")

if len(model_dirs) > 0:
    print(f"\n📁 Modelo guardado en:")
    print(f"   {latest_model.name}")
    
    # Verificar archivos generados
    print(f"\n📋 Archivos generados:")
    important_files = [
        'model.pth',
        'predictions.parquet',
        'mil_params.json',
    ]
    
    for fname in important_files:
        fpath = latest_model / fname
        if fpath.exists():
            size_mb = fpath.stat().st_size / (1024*1024)
            print(f"   ✅ {fname} ({size_mb:.1f} MB)")
        else:
            print(f"   ⚠️  {fname} (no encontrado)")

print("\n💡 IMPORTANTE:")
print("   • El modelo usa el encoding interno de Slideflow")
print("   • El mapping real está en class_mapping.json")
print("   • Todos los scripts deben usar este mismo mapping")

print("\n" + "=" * 80)