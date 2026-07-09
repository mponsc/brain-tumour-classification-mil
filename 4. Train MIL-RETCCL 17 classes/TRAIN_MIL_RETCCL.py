import slideflow as sf
from slideflow.mil import mil_config
import os
from pathlib import Path
import pandas as pd
import json
import shutil

# =====================================================
# RUTAS
# =====================================================
PROJECT_PATH = "/home/mponcal/TFM/TFM_project"
ANNOTATIONS = "/home/mponcal/TFM/data/annotation_diagnosis.csv"
OUTCOME = "diagnosis"  # ← USAR DIRECTAMENTE diagnosis (sin encoding manual)

# CAMBIAR NOMBRES PARA NO SOBRESCRIBIR RESNET18
BAGS_DIR = "/home/mponcal/TFM/TFM_project/models/bags_retccl"
MIL_OUTDIR = "/home/mponcal/TFM/TFM_project/models/mil_diagnosis_17classes_retccl"

# Parámetros
TILE_PX = 256
TILE_UM = '10x'

# SPLITS (70/15/15)
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# ⚠️ IMPORTANTE: Borrar bags anteriores para re-ejecuciones
CLEAN_START = True  # ← Cambiar a False si quieres reutilizar bags

# =====================================================
# LIMPIAR BAGS ANTERIORES (SI CLEAN_START=True)
# =====================================================
if CLEAN_START and os.path.exists(BAGS_DIR):
    print("=" * 80)
    print("🧹 LIMPIANDO BAGS ANTERIORES")
    print("=" * 80)
    print(f"\n   ⚠️  CLEAN_START=True detectado")
    print(f"   🗑️  Eliminando: {BAGS_DIR}")
    
    try:
        shutil.rmtree(BAGS_DIR)
        print(f"   ✅ Directorio eliminado exitosamente")
    except Exception as e:
        print(f"   ⚠️  Error al eliminar: {e}")
        print(f"   ℹ️  Continuando de todas formas...")
    
    print("")

# Crear directorios
os.makedirs(BAGS_DIR, exist_ok=True)
os.makedirs(MIL_OUTDIR, exist_ok=True)

# =====================================================
# INICIO DEL PIPELINE
# =====================================================
print("=" * 80)
print("🚀 ENTRENAMIENTO MIL CON RETCCL - 17 CLASES")
print("=" * 80)
print(f"\n📊 Información del modelo:")
print(f"   Feature extractor: RetCCL")
print(f"   Preentrenado en: 32K WSIs histopatológicas")
print(f"   Feature dims: 2048 (vs ResNet18: 512)")
print(f"   Input size: 256px (nativo)")
print(f"   Paper: Wang et al., 2023, Medical Image Analysis")
print("")

# =====================================================
# PASO 1: CARGAR ANOTACIONES (SIN ENCODING MANUAL)
# =====================================================
print("[1/7] 📂 Preparando anotaciones...")

# Cargar anotaciones
df_annot = pd.read_csv(ANNOTATIONS)
print(f"      Total slides en CSV: {len(df_annot)}")

# Hacer que cada slide sea su propio "paciente"
df_annot['patient'] = df_annot['slide']

# Guardar anotaciones procesadas (SIN diagnosis_encoded)
temp_annotations = "/tmp/annotations_slide_as_patient_retccl.csv"
df_annot.to_csv(temp_annotations, index=False)
print(f"      ✅ Anotaciones guardadas en: {temp_annotations}")

# Mostrar distribución de clases (primeras 5)
print(f"\n      📋 Distribución de diagnósticos (top 5):")
diagnosis_counts = df_annot[OUTCOME].value_counts()
for diagnosis, count in list(diagnosis_counts.items())[:5]:
    print(f"         {diagnosis}: {count} slides")
if len(diagnosis_counts) > 5:
    print(f"         ... y {len(diagnosis_counts) - 5} clases más")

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
# PASO 6: GENERAR FEATURE BAGS CON RETCCL
# =====================================================
print("\n[5/7] 🧠 Generando feature bags con RetCCL...")

existing_bags = len(list(Path(BAGS_DIR).glob("*.pt"))) if Path(BAGS_DIR).exists() else 0

if existing_bags > 0 and not CLEAN_START:
    print(f"      ✅ Ya existen {existing_bags} bags de RetCCL")
    print(f"      ⏭️  Reutilizando bags existentes")
    
    # Verificar que existe bags_config.json
    bags_config = Path(BAGS_DIR) / "bags_config.json"
    if bags_config.exists():
        print(f"      ✅ Configuración de bags verificada")
    else:
        print(f"      ⚠️  No se encontró bags_config.json, pero continuando...")
else:
    print(f"      🔄 Extrayendo features con RetCCL...")
    print(f"      ⏱️  Tiempo estimado: 14-22 horas para {total_slides} slides")
    print(f"      💾 Output: {BAGS_DIR}")
    print(f"\n      📋 Información de RetCCL:")
    print(f"         • Arquitectura: ResNet50")
    print(f"         • Preentrenado: 32K WSIs histopatológicas")
    print(f"         • Método: Contrastive learning con clustering")
    print(f"         • Input size: 256px (nativo)")
    print(f"         • Output dims: 2048")
    print("")
    
    try:
        # RetCCL funciona directamente sin configuración especial
        extractor = sf.build_feature_extractor(
            "retccl"
        )
        
        print(f"      ✅ RetCCL encoder cargado correctamente")
        print(f"\n      🚀 Generando feature bags...")
        print(f"         Procesando {total_slides} slides...")
        print("")
        
        dataset.generate_feature_bags(
            extractor,
            outdir=BAGS_DIR
        )
        
        new_bags = len(list(Path(BAGS_DIR).glob("*.pt")))
        print(f"\n      ✅ Feature bags generados: {new_bags}/{total_slides}")
        
        if new_bags != total_slides:
            print(f"      ⚠️  Advertencia: {total_slides - new_bags} slides no generaron bags")
        
    except Exception as e:
        print(f"\n      ❌ ERROR durante extracción de features:")
        print(f"         {str(e)}")
        print(f"\n      📋 Stack trace completo:")
        import traceback
        traceback.print_exc()
        exit(1)

# =====================================================
# PASO 7: ENTRENAR MIL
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
print(f"        • Features: RetCCL (2048 dims)")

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
    print("✅ ENTRENAMIENTO CON RETCCL COMPLETADO EXITOSAMENTE")
    print("=" * 80)
    
except Exception as e:
    print("\n" + "=" * 80)
    print("❌ ERROR DURANTE EL ENTRENAMIENTO")
    print("=" * 80)
    print(f"\nError: {str(e)}")
    print("\n📋 Stack trace completo:")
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
    class_mapping_file = Path(MIL_OUTDIR) / 'class_mapping_retccl.json'
    with open(class_mapping_file, 'w') as f:
        json.dump(class_mapping, f, indent=2)
    
    print(f"\n      ✅ Mapping guardado en: {class_mapping_file}")
    print(f"\n      📋 Orden de clases (primeras 5):")
    for i, diagnosis in list(class_mapping.items())[:5]:
        count = len(df_annot[df_annot[OUTCOME] == diagnosis])
        print(f"         Clase {i:2d}: {diagnosis} ({count} slides)")
    if len(class_mapping) > 5:
        print(f"         ... y {len(class_mapping) - 5} clases más")
else:
    print(f"      ❌ No se encontró ningún modelo entrenado")

# =====================================================
# RESUMEN FINAL
# =====================================================
print(f"\n" + "=" * 80)
print("📊 RESUMEN FINAL - RETCCL")
print("=" * 80)

print(f"\n📈 Comparación con baseline:")
print(f"   ResNet18-ImageNet:")
print(f"      • Features: 512 dims")
print(f"      • Preentrenado: Natural images")
print(f"      • Test accuracy: 61.2%")
print(f"\n   RetCCL (este modelo):")
print(f"      • Features: 2048 dims (+300%)")
print(f"      • Preentrenado: 32K WSIs histopatológicas")
print(f"      • Test accuracy esperada: ~65-68% (+4-7%)")

print(f"\n📊 Dataset splits:")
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

print(f"\n💡 IMPORTANTE:")
print(f"   • El modelo usa el encoding interno de Slideflow")
print(f"   • El mapping real está en class_mapping_retccl.json")
print(f"   • Todos los scripts deben usar este mismo mapping")

print(f"\n🎓 Para tu TFM:")
print(f"   Referencia: Wang et al. (2023). RetCCL: Clustering-guided")
print(f"               contrastive learning for whole-slide image retrieval.")
print(f"               Medical Image Analysis, 83, 102645.")

print(f"\n🔬 Próximos pasos:")
print(f"   1. Evaluar métricas (accuracy, AUC, F1)")
print(f"   2. Comparar con ResNet18 baseline")
print(f"   3. Generar attention heatmaps")
print(f"   4. Analizar mejoras en clases difíciles")

print("\n" + "=" * 80)