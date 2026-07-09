import slideflow as sf
import os
import json
import sys
import pandas as pd
import shutil
import traceback
from slideflow.slide import qc
from typing import Optional


# =========================
# RUTAS
# =========================
PROJECT_PATH = "/home/mponcal/TFM/TFM_project"
SLIDES_DIR = "/media/fragilro/6TB/downloaded_images_all"
ANNOTATIONS = "/home/mponcal/TFM/data/annotation_diagnosis.csv"
SLIDE_COL = "slide"
LABEL_COL = "diagnosis"
PATIENT_COL = "patient"

# =========================
# RELACIÓN PATIENT Y SLIDE (DEPURACIÓN EXTREMA)
# =========================
print("\n📝 Sincronizando CSV con archivos físicos...")
df = pd.read_csv(ANNOTATIONS)

# 1. Obtener lista real de archivos y limpiar nombres
# Quitamos extensiones y posibles espacios en blanco de los archivos reales
archivos_reales = os.listdir(SLIDES_DIR)
slides_en_carpeta = [f.replace(".ndpi", "").strip() for f in archivos_reales if f.endswith(".ndpi")]

print(f"   Archivos detectados en carpeta: {len(archivos_reales)}")
print(f"   Archivos .ndpi válidos: {len(slides_en_carpeta)}")

if len(slides_en_carpeta) > 0:
    print(f"   Ejemplo de nombre en carpeta: '{slides_en_carpeta[0]}'")

# 2. Limpiar nombres en el CSV
df[SLIDE_COL] = df[SLIDE_COL].astype(str).str.strip().str.replace(".ndpi", "", case=False, regex=False)
if not df.empty:
    print(f"   Ejemplo de nombre en CSV:     '{df[SLIDE_COL].iloc[0]}'")

# 3. FILTRADO
df = df[df[SLIDE_COL].isin(slides_en_carpeta)].copy()

# 4. Pacientes
if PATIENT_COL not in df.columns:
    df[PATIENT_COL] = df[SLIDE_COL]
else:
    df[PATIENT_COL] = df[PATIENT_COL].astype(str).str.strip()

df.to_csv(ANNOTATIONS, index=False)
print(f"✅ CSV actualizado: {len(df)} slides coinciden exactamente.")

# =========================
# PARÁMETROS DE TILES
# =========================
TILE_PX = 256
TILE_UM = '10x'
OVERLAP = 0
QC_METHOD = "otsu"
NORMALIZER = "reinhard"
NUM_WORKERS = 12

# =========================
# DIAGNÓSTICO DEL PROYECTO
# =========================
def check_project_structure(path: str) -> bool:
    """Verifica la estructura básica de un proyecto Slideflow."""
    print(f"\n🔍 Diagnosticando proyecto en: {path}")
    print("=" * 60)

    if not os.path.exists(path):
        print(f"❌ El directorio no existe: {path}")
        return False

    print("✅ Directorio existe")

    settings_file = os.path.join(path, "settings.json")
    if not os.path.exists(settings_file):
        print(f"❌ settings.json NO encontrado en {settings_file}")
        return False

    print("✅ settings.json encontrado")
    try:
        with open(settings_file, "r") as f:
            settings = json.load(f)
        print(f"   Claves de settings.json: {list(settings.keys())}")
    except Exception as e:
        print(f"⚠️  Error leyendo settings.json: {e}")
        return False

    print(f"\n📁 Contenido de {path}:")
    try:
        for item in sorted(os.listdir(path)):
            item_path = os.path.join(path, item)
            icon = "📂" if os.path.isdir(item_path) else "📄"
            suffix = "/" if os.path.isdir(item_path) else ""
            print(f"   {icon} {item}{suffix}")
    except Exception as e:
        print(f"⚠️  Error listando directorio: {e}")
        return False

    print("=" * 60)
    return True


def verify_required_paths() -> bool:
    """Verifica que existan los directorios y archivos necesarios."""
    print("\n🔍 Verificando rutas requeridas...")
    all_ok = True
    
    if not os.path.exists(SLIDES_DIR):
        print(f" ERROR: Directorio de slides no encontrado: {SLIDES_DIR}")
        all_ok = False
    else:
        num_slides = len([f for f in os.listdir(SLIDES_DIR) if f.endswith('.ndpi')])
        print(f" Directorio de slides encontrado ({num_slides} archivos .ndpi)")

    if not os.path.exists(ANNOTATIONS):
        print(f" ERROR: Archivo de anotaciones no encontrado: {ANNOTATIONS}")
        all_ok = False
    else:
        print(f"✅ Archivo de anotaciones encontrado")
        
    return all_ok


def create_or_load_project() -> Optional[sf.Project]:
    """Intenta cargar el proyecto existente o crear uno nuevo."""
    try:
        print("\n🔄 Intentando cargar proyecto existente...")
        project = sf.load_project(PROJECT_PATH)
        print("✅ Proyecto cargado exitosamente")
        return project

    except sf.errors.ProjectError as e:
        print(f"\n⚠️  Error al cargar proyecto: {e}")
        print("🚧 Creando nuevo proyecto Slideflow...")

        if not verify_required_paths():
            return None

        if os.path.exists(PROJECT_PATH):
            print(f"⚠️  Eliminando proyecto corrupto en {PROJECT_PATH}")
            shutil.rmtree(PROJECT_PATH)

        os.makedirs(PROJECT_PATH, exist_ok=True)

        try:
            project = sf.create_project(
                root=PROJECT_PATH,
                slides=SLIDES_DIR,
                annotations=ANNOTATIONS
            )
            print("✅ Proyecto creado exitosamente")
            check_project_structure(PROJECT_PATH)
            return project
            
        except Exception as e:
            print(f"❌ Error creando el proyecto: {e}")
            traceback.print_exc()
            return None

    except Exception as e:
        print(f"❌ Error inesperado: {e}")
        traceback.print_exc()
        return None


# =========================
# MAIN
# =========================
def main():
    """Función principal de ejecución."""
    print("\n" + "=" * 60)
    print("INICIANDO PROCESO DE EXTRACCIÓN DE TILES")
    print("=" * 60)

    # Diagnóstico inicial
    check_project_structure(PROJECT_PATH)

    # Cargar o crear proyecto
    project = create_or_load_project()
    if project is None:
        print("\n❌ No se pudo inicializar el proyecto. Abortando.")
        sys.exit(1)

    # =========================
    # DATASET
    # =========================
    print("\n" + "=" * 60)
    print("CONFIGURANDO DATASET")
    print("=" * 60)

    try:
        dataset = project.dataset(
            tile_px=TILE_PX,
            tile_um=TILE_UM
        )
        
        print(f"📊 Configurando filtros del dataset...")
        print(f"   - Columna de etiquetas: {LABEL_COL}")
        print(f"   - Columna de paciente: {PATIENT_COL}")
        print(f"   - Columna de slide: {SLIDE_COL}")

        print("\n📊 Resumen del dataset:")
        dataset.summary()

    except Exception as e:
        print(f"❌ Error creando dataset: {e}")
        traceback.print_exc()
        sys.exit(1)

    # =========================
    # EXTRACCIÓN DE TILES
    # =========================
    print("\n" + "=" * 60)
    print("INICIANDO EXTRACCIÓN DE TILES")
    print("=" * 60)
    print(f"   📐 Tile: {TILE_PX}px / {TILE_UM}")
    print(f"   🔄 Overlap: {OVERLAP}")
    print(f"   🔍 QC: {QC_METHOD}")
    print(f"   🎨 Normalizador: {NORMALIZER}")
    print(f"   👷 Threads: {NUM_WORKERS}")
    print("=" * 60 + "\n")
    
    # PRUEBA DE RUTA (Verificación de seguridad)
    if not df.empty:
        print("\n🔍 Realizando prueba de emparejamiento...")
        first_slide_csv = str(df[SLIDE_COL].iloc[0])
        expected_path = os.path.join(SLIDES_DIR, f"{first_slide_csv}.ndpi")
        
        print(f"   Buscando: {expected_path}")
        if os.path.exists(expected_path):
            print("   ✅ ¡ÉXITO! Las slides coinciden con el CSV.")
        else:
            print("   ❌ ERROR CRÍTICO: El archivo filtrado no existe físicamente.")
            sys.exit(1)
    else:
        print("❌ ERROR: El CSV está vacío tras el filtrado. No hay slides para procesar.")
        sys.exit(1)

    try:
        print("\n Extrayendo tiles con Project.extract_tiles() ...")

        project.extract_tiles(
            tile_px=TILE_PX,
            tile_um=TILE_UM,
            qc=qc.Otsu(),
            normalizer=NORMALIZER,
            num_threads=NUM_WORKERS
        )  

        print("✅ Tiles y TFRecords extraídos correctamente")

        print("\n📊 Creando dataset y mostrando resumen...")
        dataset = project.dataset(tile_px=TILE_PX, tile_um=TILE_UM)
        dataset.summary()

        print("\n📄 Generando informe de TFRecords...")
        dataset.tfrecord_report()

        print("\n" + "=" * 60)
        print("✅ EXTRACCIÓN COMPLETADA EXITOSAMENTE")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error durante la extracción: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()