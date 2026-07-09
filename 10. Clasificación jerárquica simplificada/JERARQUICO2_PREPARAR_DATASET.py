"""
Crear Jerarquía Simplificada de 3 Niveles con RetCCL
====================================================

Nueva estructura:
- Nivel 1: BRAF vs IDH (binario)
- Nivel 2a: Pilocytic vs Ganglioglioma (binario, solo BRAF)
- Nivel 2b: IDH-wildtype vs IDH-mutant (binario, solo IDH)
- Nivel 3a: [GBM+Gliosarcoma] = "High-grade glioma" (fusionados, solo IDH-wildtype)
- Nivel 3b: [Oligodendroglioma+Astrocytoma] = tipos (solo IDH-mutant)

Fecha: Enero 2026
"""

import pandas as pd
from pathlib import Path
import numpy as np

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

ANNOTATION_PATH = "/home/mponcal/TFM/data/annotation_diagnosis.csv"
OUTPUT_DIR = Path("/home/mponcal/TFM_hierarchical_simplified")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("="*100)
print("CREANDO JERARQUÍA SIMPLIFICADA DE 3 NIVELES")
print("="*100)
print()

# ============================================================================
# CARGAR DATOS
# ============================================================================

print("Cargando anotaciones...")
df = pd.read_csv(ANNOTATION_PATH)
print(f"✓ {len(df)} slides cargados")
print()

# ============================================================================
# FILTRAR CLASES CON ≥50 CASOS
# ============================================================================

print("Filtrando diagnósticos con ≥50 casos...")
diagnosis_counts = df['diagnosis'].value_counts()
valid_diagnoses = diagnosis_counts[diagnosis_counts >= 50].index.tolist()

df_filtered = df[df['diagnosis'].isin(valid_diagnoses)].copy()
print(f"✓ {len(df_filtered)} slides tras filtrar")
print(f"✓ {len(valid_diagnoses)} diagnósticos válidos")
print()

# ============================================================================
# DEFINIR MAPEOS DE LA JERARQUÍA
# ============================================================================

# Nivel 1: BRAF vs IDH
BRAF_DIAGNOSES = [
    'Pilocytic astrocytoma',
    'Ganglioglioma'
]

IDH_DIAGNOSES = [
    'Glioblastoma, IDH-wildtype',
    'Gliosarcoma',
    'Oligodendroglioma, IDH-mutant and 1p-19q codeleted',
    'Anaplastic oligodendroglioma, IDH-mutant and 1p-19q codeleted',
    'Diffuse astrocytoma, IDH-mutant',
    'Anaplastic astrocytoma, IDH-mutant',
]

# Nivel 2b: IDH-wildtype vs IDH-mutant
IDH_WILDTYPE = [
    'Glioblastoma, IDH-wildtype',
    'Gliosarcoma'  # Fusionar con GBM
]

IDH_MUTANT = [
    'Oligodendroglioma, IDH-mutant and 1p-19q codeleted',
    'Anaplastic oligodendroglioma, IDH-mutant and 1p-19q codeleted',
    'Diffuse astrocytoma, IDH-mutant',
    'Anaplastic astrocytoma, IDH-mutant'
]

# Nivel 3b: Oligodendroglioma vs Astrocytoma (IDH-mutant)
OLIGODENDROGLIOMA = [
    'Oligodendroglioma, IDH-mutant and 1p-19q codeleted',
    'Anaplastic oligodendroglioma, IDH-mutant and 1p-19q codeleted'
]

ASTROCYTOMA = [
    'Diffuse astrocytoma, IDH-mutant',
    'Anaplastic astrocytoma, IDH-mutant'
]

# ============================================================================
# CREAR NIVEL 1: BRAF vs IDH
# ============================================================================

print("NIVEL 1: BRAF-altered vs IDH-tested")
print("-" * 100)

df_level1 = df_filtered[
    df_filtered['diagnosis'].isin(BRAF_DIAGNOSES + IDH_DIAGNOSES)
].copy()

df_level1['outcome'] = df_level1['diagnosis'].apply(
    lambda x: 'BRAF-altered' if x in BRAF_DIAGNOSES else 'IDH-tested'
)

print(f"Total slides: {len(df_level1)}")
print(f"Distribución:")
print(df_level1['outcome'].value_counts())
print()

df_level1.to_csv(OUTPUT_DIR / "level1_braf_vs_idh.csv", index=False)
print(f"✓ Guardado: {OUTPUT_DIR / 'level1_braf_vs_idh.csv'}")
print()

# ============================================================================
# CREAR NIVEL 2a: Pilocytic vs Ganglioglioma (SOLO BRAF)
# ============================================================================

print("NIVEL 2a: Pilocytic astrocytoma vs Ganglioglioma")
print("-" * 100)

df_level2a = df_filtered[
    df_filtered['diagnosis'].isin(BRAF_DIAGNOSES)
].copy()

df_level2a['outcome'] = df_level2a['diagnosis']

print(f"Total slides: {len(df_level2a)}")
print(f"Distribución:")
print(df_level2a['outcome'].value_counts())
print()

df_level2a.to_csv(OUTPUT_DIR / "level2a_pilocytic_vs_ganglio.csv", index=False)
print(f"✓ Guardado: {OUTPUT_DIR / 'level2a_pilocytic_vs_ganglio.csv'}")
print()

# ============================================================================
# CREAR NIVEL 2b: IDH-wildtype vs IDH-mutant (SOLO IDH)
# ============================================================================

print("NIVEL 2b: IDH-wildtype vs IDH-mutant")
print("-" * 100)

df_level2b = df_filtered[
    df_filtered['diagnosis'].isin(IDH_WILDTYPE + IDH_MUTANT)
].copy()

df_level2b['outcome'] = df_level2b['diagnosis'].apply(
    lambda x: 'IDH-wildtype' if x in IDH_WILDTYPE else 'IDH-mutant'
)

print(f"Total slides: {len(df_level2b)}")
print(f"Distribución:")
print(df_level2b['outcome'].value_counts())
print()

df_level2b.to_csv(OUTPUT_DIR / "level2b_wildtype_vs_mutant.csv", index=False)
print(f"✓ Guardado: {OUTPUT_DIR / 'level2b_wildtype_vs_mutant.csv'}")
print()

# ============================================================================
# CREAR NIVEL 3a: HIGH-GRADE GLIOMA (GBM + Gliosarcoma fusionados)
# ============================================================================

print("NIVEL 3a: High-grade glioma (GBM + Gliosarcoma FUSIONADOS)")
print("-" * 100)

df_level3a = df_filtered[
    df_filtered['diagnosis'].isin(IDH_WILDTYPE)
].copy()

# Fusionar GBM y Gliosarcoma en una sola clase
df_level3a['outcome'] = 'High-grade glioma (IDH-wildtype)'

print(f"Total slides: {len(df_level3a)}")
print(f"Todos son: High-grade glioma (fusión de GBM + Gliosarcoma)")
print()

df_level3a.to_csv(OUTPUT_DIR / "level3a_high_grade_glioma.csv", index=False)
print(f"✓ Guardado: {OUTPUT_DIR / 'level3a_high_grade_glioma.csv'}")
print()

# ============================================================================
# CREAR NIVEL 3b: Oligodendroglioma vs Astrocytoma (SOLO IDH-mutant)
# ============================================================================

print("NIVEL 3b: Oligodendroglioma vs Astrocytoma (IDH-mutant)")
print("-" * 100)

df_level3b = df_filtered[
    df_filtered['diagnosis'].isin(OLIGODENDROGLIOMA + ASTROCYTOMA)
].copy()

df_level3b['outcome'] = df_level3b['diagnosis'].apply(
    lambda x: 'Oligodendroglioma' if x in OLIGODENDROGLIOMA else 'Astrocytoma'
)

print(f"Total slides: {len(df_level3b)}")
print(f"Distribución:")
print(df_level3b['outcome'].value_counts())
print()

df_level3b.to_csv(OUTPUT_DIR / "level3b_oligodendroglioma_vs_astrocytoma.csv", index=False)
print(f"✓ Guardado: {OUTPUT_DIR / 'level3b_oligodendroglioma_vs_astrocytoma.csv'}")
print()

# ============================================================================
# RESUMEN FINAL
# ============================================================================

print("="*100)
print("✅ JERARQUÍA SIMPLIFICADA CREADA")
print("="*100)
print()
print("ESTRUCTURA:")
print("  Nivel 1: BRAF vs IDH")
print(f"    - {len(df_level1)} slides")
print(f"    - 2 clases balanceadas")
print()
print("  Nivel 2a: Pilocytic vs Ganglioglioma")
print(f"    - {len(df_level2a)} slides")
print(f"    - 2 clases (solo BRAF)")
print()
print("  Nivel 2b: IDH-wildtype vs IDH-mutant")
print(f"    - {len(df_level2b)} slides")
print(f"    - 2 clases (solo IDH)")
print()
print("  Nivel 3a: High-grade glioma [FUSIONADO]")
print(f"    - {len(df_level3a)} slides")
print(f"    - 1 clase (GBM + Gliosarcoma)")
print()
print("  Nivel 3b: Oligodendroglioma vs Astrocytoma")
print(f"    - {len(df_level3b)} slides")
print(f"    - 2 clases (solo IDH-mutant)")
print()
print(f"Archivos guardados en: {OUTPUT_DIR}")
print("="*100)