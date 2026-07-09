import pandas as pd
from pathlib import Path

# =========================
# CONFIGURACIÓN
# =========================
INPUT_CSV = Path("/media/fragilro/6TB/annotation.csv")
OUTPUT_DIR = Path("/home/mponcal/TFM/data")
SLIDES_DIR = Path("/media/fragilro/6TB/downloaded_images_all")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_CASES = 50  # Justificar en memoria: garantiza suficientes datos por clase

# =========================
# CARGA DE DATOS
# =========================
print("=" * 80)
print("PROCESAMIENTO DE ANOTACIONES DE DIAGNÓSTICO")
print("=" * 80)

print(f"\n📄 Cargando: {INPUT_CSV}")
df = pd.read_csv(INPUT_CSV)
print(f"   Total de filas originales: {len(df)}")
print(f"   Columnas: {list(df.columns)}")

# =========================
# LIMPIEZA BÁSICA
# =========================
print(f"\n🧹 Limpieza básica...")
initial_rows = len(df)

df = df.dropna(subset=["diagnosis"])
df = df[df["diagnosis"].str.strip() != ""]

removed = initial_rows - len(df)
print(f"   ✅ Filas después de eliminar diagnósticos vacíos: {len(df)}")
print(f"   🗑️  Filas eliminadas: {removed}")

# =========================
# CONTEO DE DIAGNÓSTICOS
# =========================
print(f"\n📊 Conteo de diagnósticos...")
diagnosis_counts = df["diagnosis"].value_counts().reset_index()
diagnosis_counts.columns = ["diagnosis", "n_cases"]

print(f"   Total de diagnósticos únicos: {len(diagnosis_counts)}")
print(f"\n   Top 10 diagnósticos más frecuentes:")
for idx, row in diagnosis_counts.head(10).iterrows():
    print(f"      {idx+1}. {row['diagnosis']}: {row['n_cases']} casos")

diagnosis_counts.to_csv(
    OUTPUT_DIR / "diagnosis_counts.csv",
    index=False
)
print(f"\n   💾 Guardado: {OUTPUT_DIR / 'diagnosis_counts.csv'}")

# =========================
# FILTRADO POR FRECUENCIA
# =========================
print(f"\n🔍 Filtrado por frecuencia (mínimo {MIN_CASES} casos)...")
valid_diagnoses = diagnosis_counts[
    diagnosis_counts["n_cases"] >= MIN_CASES
]["diagnosis"]

df_clean = df[df["diagnosis"].isin(valid_diagnoses)]

kept = df_clean["diagnosis"].nunique()
removed_diag = len(diagnosis_counts) - kept
removed_rows = len(df) - len(df_clean)

print(f"   ✅ Diagnósticos conservados: {kept}")
print(f"   🗑️  Diagnósticos eliminados: {removed_diag}")
print(f"   ✅ Filas finales: {len(df_clean)}")
print(f"   🗑️  Filas eliminadas: {removed_rows}")

print(f"\n   📋 Diagnósticos conservados:")
for idx, row in diagnosis_counts[diagnosis_counts["n_cases"] >= MIN_CASES].iterrows():
    print(f"      • {row['diagnosis']}: {row['n_cases']} casos")

# =========================
# AÑADIR COLUMNA 'slide'
# =========================
print(f"\n🔧 Añadiendo columna 'slide' para Slideflow...")

if 'slide' in df_clean.columns:
    print(f"   ⚠️  La columna 'slide' ya existe")
    slide_before = df_clean['slide'].notna().sum()
    print(f"   Valores no nulos antes: {slide_before}")

if 'uuid' in df_clean.columns:
    df_clean['slide'] = df_clean['uuid']
    slide_after = df_clean['slide'].notna().sum()
    print(f"   ✅ Columna 'slide' creada desde 'uuid'")
    print(f"   Valores no nulos: {slide_after}")
elif 'slide' not in df_clean.columns:
    print(f"   ⚠️  ADVERTENCIA: No se encontró columna 'uuid' ni 'slide'")
    print(f"   Necesitarás añadirla manualmente")

# =========================
# VERIFICAR ARCHIVOS .NDPI
# =========================
if SLIDES_DIR.exists():
    print(f"\n🔍 Verificando archivos .ndpi en: {SLIDES_DIR}")
    ndpi_files = list(SLIDES_DIR.glob("*.ndpi"))
    print(f"   Archivos .ndpi encontrados: {len(ndpi_files)}")
    
    if len(ndpi_files) > 0 and 'slide' in df_clean.columns:
        file_stems = {f.stem for f in ndpi_files}
        csv_slides = set(df_clean['slide'].dropna().astype(str))
        
        matches = csv_slides.intersection(file_stems)
        only_csv = csv_slides - file_stems
        only_files = file_stems - csv_slides
        
        print(f"\n   📊 Coincidencias:")
        print(f"      ✅ Slides que coinciden: {len(matches)}")
        print(f"      ⚠️  Solo en CSV: {len(only_csv)}")
        print(f"      ⚠️  Solo en archivos: {len(only_files)}")
        
        if len(matches) > 0:
            print(f"\n   ✅ Ejemplos de slides que se procesarán:")
            for slide in sorted(matches)[:5]:
                diag = df_clean[df_clean['slide'] == slide]['diagnosis'].iloc[0]
                print(f"      ✓ {slide} → {diag}")
            if len(matches) > 5:
                print(f"      ... y {len(matches) - 5} más")
        else:
            print(f"\n   ❌ ¡NO HAY COINCIDENCIAS!")
            print(f"      CSV ejemplo: '{list(csv_slides)[0] if csv_slides else 'N/A'}'")
            print(f"      Archivo ejemplo: '{list(file_stems)[0] if file_stems else 'N/A'}'")
else:
    print(f"\n⚠️  No se encontró directorio: {SLIDES_DIR}")

# =========================
# GUARDAR CSV LIMPIO
# =========================
print(f"\n💾 Guardando CSV limpio...")
output_csv = OUTPUT_DIR / "annotation_diagnosis.csv"
df_clean.to_csv(output_csv, index=False)

print(f"   ✅ Guardado en: {output_csv}")
print(f"   Filas: {len(df_clean)}")
print(f"   Columnas: {len(df_clean.columns)}")

# Crear backup si ya existía
if (OUTPUT_DIR / "annotation_diagnosis_clean.csv.backup").exists():
    print(f"   💾 Ya existe un backup previo")
else:
    print(f"   💾 Se puede crear backup con: cp {output_csv} {output_csv}.backup")

# =========================
# RESUMEN FINAL
# =========================
print("\n" + "=" * 80)
print("RESUMEN FINAL")
print("=" * 80)

print(f"\n📊 Estadísticas:")
print(f"   • Filas originales: {initial_rows}")
print(f"   • Filas después de limpieza: {len(df_clean)}")
print(f"   • Diagnósticos únicos conservados: {kept}")
print(f"   • Mínimo de casos por diagnóstico: {MIN_CASES}")

if 'matches' in locals() and len(matches) > 0:
    print(f"\n✅ CSV listo para Slideflow:")
    print(f"   • Columna 'slide': ✅")
    print(f"   • Slides procesables: {len(matches)}")
   
elif 'slide' in df_clean.columns:
    print(f"\n⚠️  CSV tiene columna 'slide' pero no se verificaron coincidencias")
    print(f"   Verifica que los archivos .ndpi existan en: {SLIDES_DIR}")
else:
    print(f"\n⚠️  El CSV no tiene columna 'slide'")
    print(f"   Ejecuta: python fix_annotations_slide_column.py")

print("\n" + "=" * 80)