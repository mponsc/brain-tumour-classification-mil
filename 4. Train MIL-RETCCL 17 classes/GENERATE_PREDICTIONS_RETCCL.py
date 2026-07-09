import slideflow as sf
from pathlib import Path
import pandas as pd
import numpy as np
import json

# =====================================================
# CONFIGURACIÓN - RETCCL
# =====================================================
PROJECT_PATH = "/home/mponcal/TFM/TFM_project"
ANNOTATIONS = "/home/mponcal/TFM/data/annotation_diagnosis.csv"
OUTCOME = "diagnosis"  # Sin encoding manual
MIL_OUTDIR = "/home/mponcal/TFM/TFM_project/models/mil_diagnosis_17classes_retccl"
BAGS_DIR = "/home/mponcal/TFM/TFM_project/models/bags_retccl"
TILE_PX = 256
TILE_UM = '10x'

print("=" * 80)
print("🔄 GENERANDO PREDICCIONES COMPLETAS - RETCCL (TRAIN / VAL / TEST)")
print("=" * 80)

# =====================================================
# CARGAR MAPPING DE CLASES (CRÍTICO)
# =====================================================
print("\n[0/4] 🔑 Cargando mapping de clases del entrenamiento...")

mapping_file = Path(MIL_OUTDIR) / "class_mapping_retccl.json"
if not mapping_file.exists():
    raise FileNotFoundError(f"No se encontró {mapping_file}")

with open(mapping_file, "r") as f:
    class_mapping = json.load(f)

print("      ✅ Mapping cargado correctamente")
print(f"      Clases: {len(class_mapping)}")

# Verificar que el mapping tiene nombres, no números
if class_mapping["0"] == "0":
    raise ValueError("❌ class_mapping_retccl.json contiene números. Ejecuta train.py de nuevo.")

print(f"\n      📋 Primeras 3 clases del mapping:")
for i in range(min(3, len(class_mapping))):
    print(f"         Clase {i}: {class_mapping[str(i)]}")

# =====================================================
# CARGAR ANOTACIONES (SIN ENCODING MANUAL)
# =====================================================
print("\n[1/4] 🔧 Cargando anotaciones...")

df_annot = pd.read_csv(ANNOTATIONS)
df_annot['patient'] = df_annot['slide']

# NO crear diagnosis_encoded, dejar que Slideflow lo maneje
temp_annotations = "/tmp/annotations_slide_as_patient_retccl.csv"
df_annot.to_csv(temp_annotations, index=False)

print("      ✅ Anotaciones cargadas correctamente")
print(f"      Total slides: {len(df_annot)}")

# =====================================================
# CARGAR PROYECTO Y DATASET
# =====================================================
print("\n[2/4] 📂 Cargando proyecto...")

P = sf.load_project(PROJECT_PATH)
P.annotations = temp_annotations

dataset = P.dataset(tile_px=TILE_PX, tile_um=TILE_UM)

# Cargar splits
splits_file = Path(MIL_OUTDIR) / "data_splits.csv"
if not splits_file.exists():
    raise FileNotFoundError(f"No se encontró {splits_file}")

df_splits = pd.read_csv(splits_file)

print(f"      ✅ Dataset cargado: {len(dataset.slides())} slides")
print(f"      📊 Splits:")
print(f"         Train: {len(df_splits[df_splits['split'] == 'train'])} slides")
print(f"         Val:   {len(df_splits[df_splits['split'] == 'val'])} slides")
print(f"         Test:  {len(df_splits[df_splits['split'] == 'test'])} slides")

# =====================================================
# ENCONTRAR MODELO
# =====================================================
print("\n[3/4] 🎯 Encontrando modelo RetCCL...")

model_dirs = sorted(Path(MIL_OUTDIR).glob("*-attention_mil-*"))
if len(model_dirs) == 0:
    raise RuntimeError("❌ No se encontró ningún modelo entrenado")

model_dir = model_dirs[-1]
print(f"      ✅ Modelo seleccionado: {model_dir.name}")

# =====================================================
# GENERAR PREDICCIONES
# =====================================================
print("\n[4/4] 🔮 Generando predicciones...")

all_predictions = []

for split_name in ["train", "val", "test"]:
    print(f"\n   📊 Procesando {split_name.upper()}...")

    split_slides = df_splits[df_splits["split"] == split_name]["slide"].tolist()
    split_dataset = dataset.filter({"slide": split_slides})

    print(f"      Slides a procesar: {len(split_slides)}")

    try:
        df_pred = P.evaluate_mil(
            str(model_dir),
            outcomes=OUTCOME,  # "diagnosis" directamente
            dataset=split_dataset,
            bags=BAGS_DIR,
            attention_heatmaps=False,
        )

        df_pred["split"] = split_name
        all_predictions.append(df_pred)

        print(f"      ✅ {len(df_pred)} predicciones generadas")

    except Exception as e:
        print(f"      ❌ Error en {split_name}: {e}")
        import traceback
        traceback.print_exc()

# =====================================================
# COMBINAR Y GUARDAR RESULTADOS
# =====================================================
print("\n" + "=" * 80)

if len(all_predictions) == 0:
    raise RuntimeError("❌ No se generó ninguna predicción")

df_all = pd.concat(all_predictions, ignore_index=True)

print(f"✅ Predicciones totales: {len(df_all)} slides")
print("📊 Distribución final:")
print(df_all["split"].value_counts())

# Guardar resultados
output_parquet = model_dir / "predictions_complete.parquet"
output_csv = model_dir / "predictions_complete.csv"

df_all.to_parquet(output_parquet, index=False)
df_all.to_csv(output_csv, index=False)

print(f"\n💾 Guardado:")
print(f"   • {output_parquet}")
print(f"   • {output_csv}")

# Verificación final
print("\n📈 Verificación final:")
print(f"   • Clases únicas en y_true: {df_all['y_true'].nunique()}")
print(f"   • Rango de y_true: {df_all['y_true'].min()} - {df_all['y_true'].max()}")

# Mostrar ejemplo de predicciones
print("\n📋 Ejemplo de predicciones (primeras 5):")
print(df_all[['slide', 'y_true', 'split']].head())

print("\n" + "=" * 80)
print("✅ GENERACIÓN DE PREDICCIONES COMPLETADA CORRECTAMENTE - RETCCL")
print("=" * 80)
print("\n🎯 Siguiente paso: Ejecutar graficas_mil_retccl.py para análisis completo")