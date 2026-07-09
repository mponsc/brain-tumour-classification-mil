"""
Script 1: Preparar Datasets Jerárquicos
========================================

Este script crea los CSVs necesarios para entrenar cada nivel del clasificador jerárquico:

Nivel 1: BRAF-altered vs IDH-tested (todos los gliomas)
Nivel 2a: Pilocytic vs Ganglioglioma (solo BRAF-altered)
Nivel 2b: IDH-wildtype vs IDH-mutant (solo IDH-tested)
Nivel 3a: GBM vs Gliosarcoma (solo IDH-wildtype)
Nivel 3b: 1p/19q codeleted vs intact (solo IDH-mutant)
Nivel 4: Grade II vs Grade III (solo Oligodendrogliomas)

"""

import pandas as pd
import numpy as np
from pathlib import Path
import json

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

# Rutas
ANNOTATIONS_PATH = "/home/mponcal/TFM/data/annotation_diagnosis.csv"  # Tu CSV original
OUTPUT_DIR = Path("/home/mponcal/TFM_hierarchical/datasets")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("="*100)
print("PREPARANDO DATASETS JERÁRQUICOS")
print("="*100)
print()

# ============================================================================
# CARGAR DATOS ORIGINALES
# ============================================================================

print("Cargando dataset original...")
df = pd.read_csv(ANNOTATIONS_PATH)
print(f"✓ Dataset cargado: {len(df)} slides")
print()

# Filtrar solo gliomas
gliomas_keywords = ['glioblastoma', 'astrocytoma', 'oligodendroglioma', 'gliosarcoma', 'ganglioglioma']
gliomas_mask = df['diagnosis'].str.lower().str.contains('|'.join(gliomas_keywords), na=False)
df_gliomas = df[gliomas_mask].copy()

print(f"Total gliomas filtrados: {len(df_gliomas)} slides")
print()

# ============================================================================
# FUNCIONES DE CLASIFICACIÓN MOLECULAR
# ============================================================================

def classify_molecular_profile(diagnosis):
    """Clasifica el diagnóstico en perfil molecular"""
    if pd.isna(diagnosis):
        return None
    
    diag_lower = diagnosis.lower()
    
    # BRAF-altered (pediátrico)
    if 'pilocytic' in diag_lower or 'ganglioglioma' in diag_lower:
        return 'BRAF-altered'
    
    # IDH-wildtype
    elif 'idh-wildtype' in diag_lower:
        return 'IDH-wildtype'
    
    # IDH-mutant
    elif 'idh-mutant' in diag_lower:
        # Determinar 1p/19q status
        if '1p' in diag_lower and '19q' in diag_lower and 'codeleted' in diag_lower:
            return 'IDH-mutant + 1p/19q codeleted'
        else:
            return 'IDH-mutant + 1p/19q intact'
    
    return None

def classify_braf_subtype(diagnosis):
    """Clasifica BRAF-altered en Pilocytic o Ganglioglioma"""
    if pd.isna(diagnosis):
        return None
    
    diag_lower = diagnosis.lower()
    
    if 'pilocytic' in diag_lower:
        return 'Pilocytic astrocytoma'
    elif 'ganglioglioma' in diag_lower:
        return 'Ganglioglioma'
    
    return None

def classify_idh_wildtype_variant(diagnosis):
    """Clasifica IDH-wildtype en GBM o Gliosarcoma"""
    if pd.isna(diagnosis):
        return None
    
    diag_lower = diagnosis.lower()
    
    if 'gliosarcoma' in diag_lower:
        return 'Gliosarcoma'
    elif 'glioblastoma' in diag_lower:
        return 'Glioblastoma'
    
    return None

# Aplicar clasificaciones
df_gliomas['molecular_profile'] = df_gliomas['diagnosis'].apply(classify_molecular_profile)
df_gliomas['braf_subtype'] = df_gliomas['diagnosis'].apply(classify_braf_subtype)
df_gliomas['idh_wt_variant'] = df_gliomas['diagnosis'].apply(classify_idh_wildtype_variant)

# ============================================================================
# NIVEL 1: BRAF-altered vs IDH-tested
# ============================================================================

print("="*100)
print("NIVEL 1: BRAF-altered vs IDH-tested")
print("="*100)
print()

# Crear columna para Nivel 1
df_gliomas['level1_class'] = df_gliomas['molecular_profile'].apply(
    lambda x: 'BRAF-altered' if x == 'BRAF-altered' else 'IDH-tested'
)

# Filtrar slides válidos para Nivel 1
df_level1 = df_gliomas[df_gliomas['level1_class'].notna()].copy()

# Contar
counts_level1 = df_level1['level1_class'].value_counts()
print("Distribución Nivel 1:")
for cls, count in counts_level1.items():
    print(f"  • {cls}: {count} slides ({count/len(df_level1)*100:.1f}%)")

# Guardar
output_path = OUTPUT_DIR / "level1_braf_vs_idh.csv"
df_level1[['slide', 'patient', 'diagnosis', 'grade', 'level1_class']].to_csv(output_path, index=False)
print(f"\n✓ Guardado: {output_path}")
print()

# ============================================================================
# NIVEL 2a: Pilocytic vs Ganglioglioma (solo BRAF-altered)
# ============================================================================

print("="*100)
print("NIVEL 2a: Pilocytic astrocytoma vs Ganglioglioma (solo BRAF-altered)")
print("="*100)
print()

# Filtrar solo BRAF-altered
df_braf = df_gliomas[df_gliomas['molecular_profile'] == 'BRAF-altered'].copy()
df_braf['level2a_class'] = df_braf['braf_subtype']

# Contar
counts_level2a = df_braf['level2a_class'].value_counts()
print("Distribución Nivel 2a:")
for cls, count in counts_level2a.items():
    print(f"  • {cls}: {count} slides ({count/len(df_braf)*100:.1f}%)")

# Guardar
output_path = OUTPUT_DIR / "level2a_pilocytic_vs_ganglioglioma.csv"
df_braf[['slide', 'patient', 'diagnosis', 'grade', 'level2a_class']].to_csv(output_path, index=False)
print(f"\n✓ Guardado: {output_path}")
print()

# ============================================================================
# NIVEL 2b: IDH-wildtype vs IDH-mutant (solo IDH-tested)
# ============================================================================

print("="*100)
print("NIVEL 2b: IDH-wildtype vs IDH-mutant (solo IDH-tested)")
print("="*100)
print()

# Filtrar solo IDH-tested (no BRAF)
df_idh_tested = df_gliomas[df_gliomas['molecular_profile'] != 'BRAF-altered'].copy()
df_idh_tested['level2b_class'] = df_idh_tested['molecular_profile'].apply(
    lambda x: 'IDH-wildtype' if x == 'IDH-wildtype' else 'IDH-mutant'
)

# Contar
counts_level2b = df_idh_tested['level2b_class'].value_counts()
print("Distribución Nivel 2b:")
for cls, count in counts_level2b.items():
    print(f"  • {cls}: {count} slides ({count/len(df_idh_tested)*100:.1f}%)")

# Guardar
output_path = OUTPUT_DIR / "level2b_idh_wildtype_vs_mutant.csv"
df_idh_tested[['slide', 'patient', 'diagnosis', 'grade', 'level2b_class']].to_csv(output_path, index=False)
print(f"\n✓ Guardado: {output_path}")
print()

# ============================================================================
# NIVEL 3a: GBM vs Gliosarcoma (solo IDH-wildtype)
# ============================================================================

print("="*100)
print("NIVEL 3a: Glioblastoma vs Gliosarcoma (solo IDH-wildtype)")
print("="*100)
print()

# Filtrar solo IDH-wildtype
df_idh_wt = df_gliomas[df_gliomas['molecular_profile'] == 'IDH-wildtype'].copy()
df_idh_wt['level3a_class'] = df_idh_wt['idh_wt_variant']

# Contar
counts_level3a = df_idh_wt['level3a_class'].value_counts()
print("Distribución Nivel 3a:")
for cls, count in counts_level3a.items():
    print(f"  • {cls}: {count} slides ({count/len(df_idh_wt)*100:.1f}%)")

# Guardar
output_path = OUTPUT_DIR / "level3a_gbm_vs_gliosarcoma.csv"
df_idh_wt[['slide', 'patient', 'diagnosis', 'grade', 'level3a_class']].to_csv(output_path, index=False)
print(f"\n✓ Guardado: {output_path}")
print()

# ============================================================================
# NIVEL 3b: 1p/19q codeleted vs intact (solo IDH-mutant)
# ============================================================================

print("="*100)
print("NIVEL 3b: 1p/19q codeleted vs intact (solo IDH-mutant)")
print("="*100)
print()

# Filtrar solo IDH-mutant
df_idh_mut = df_gliomas[df_gliomas['molecular_profile'].str.contains('IDH-mutant', na=False)].copy()
df_idh_mut['level3b_class'] = df_idh_mut['molecular_profile'].apply(
    lambda x: '1p/19q codeleted' if 'codeleted' in x else '1p/19q intact'
)

# Contar
counts_level3b = df_idh_mut['level3b_class'].value_counts()
print("Distribución Nivel 3b:")
for cls, count in counts_level3b.items():
    print(f"  • {cls}: {count} slides ({count/len(df_idh_mut)*100:.1f}%)")

# Guardar
output_path = OUTPUT_DIR / "level3b_1p19q_codeleted_vs_intact.csv"
df_idh_mut[['slide', 'patient', 'diagnosis', 'grade', 'level3b_class']].to_csv(output_path, index=False)
print(f"\n✓ Guardado: {output_path}")
print()

# ============================================================================
# NIVEL 4: Grade II vs Grade III (solo Oligodendrogliomas)
# ============================================================================

print("="*100)
print("NIVEL 4: Grade II vs Grade III (solo Oligodendrogliomas con 1p/19q codeleted)")
print("="*100)
print()

# Filtrar solo Oligodendrogliomas (IDH-mutant + 1p/19q codeleted)
df_oligo = df_gliomas[
    df_gliomas['molecular_profile'] == 'IDH-mutant + 1p/19q codeleted'
].copy()

# Usar grado WHO
df_oligo['level4_class'] = df_oligo['grade'].apply(
    lambda x: f"Grade {x}" if pd.notna(x) else None
)

# Filtrar solo Grade II y III
df_oligo = df_oligo[df_oligo['grade'].isin(['II', 'III'])].copy()

# Contar
counts_level4 = df_oligo['level4_class'].value_counts()
print("Distribución Nivel 4:")
for cls, count in counts_level4.items():
    print(f"  • {cls}: {count} slides ({count/len(df_oligo)*100:.1f}%)")

# Guardar
output_path = OUTPUT_DIR / "level4_oligodendroglioma_grade2_vs_grade3.csv"
df_oligo[['slide', 'patient', 'diagnosis', 'grade', 'level4_class']].to_csv(output_path, index=False)
print(f"\n✓ Guardado: {output_path}")
print()

# ============================================================================
# GUARDAR METADATA
# ============================================================================

metadata = {
    'level1': {
        'name': 'BRAF-altered vs IDH-tested',
        'n_classes': 2,
        'classes': counts_level1.to_dict(),
        'total_slides': len(df_level1),
        'file': 'level1_braf_vs_idh.csv'
    },
    'level2a': {
        'name': 'Pilocytic vs Ganglioglioma',
        'n_classes': 2,
        'classes': counts_level2a.to_dict(),
        'total_slides': len(df_braf),
        'file': 'level2a_pilocytic_vs_ganglioglioma.csv',
        'parent': 'BRAF-altered'
    },
    'level2b': {
        'name': 'IDH-wildtype vs IDH-mutant',
        'n_classes': 2,
        'classes': counts_level2b.to_dict(),
        'total_slides': len(df_idh_tested),
        'file': 'level2b_idh_wildtype_vs_mutant.csv',
        'parent': 'IDH-tested'
    },
    'level3a': {
        'name': 'Glioblastoma vs Gliosarcoma',
        'n_classes': 2,
        'classes': counts_level3a.to_dict(),
        'total_slides': len(df_idh_wt),
        'file': 'level3a_gbm_vs_gliosarcoma.csv',
        'parent': 'IDH-wildtype'
    },
    'level3b': {
        'name': '1p/19q codeleted vs intact',
        'n_classes': 2,
        'classes': counts_level3b.to_dict(),
        'total_slides': len(df_idh_mut),
        'file': 'level3b_1p19q_codeleted_vs_intact.csv',
        'parent': 'IDH-mutant'
    },
    'level4': {
        'name': 'Oligodendroglioma Grade II vs III',
        'n_classes': 2,
        'classes': counts_level4.to_dict(),
        'total_slides': len(df_oligo),
        'file': 'level4_oligodendroglioma_grade2_vs_grade3.csv',
        'parent': '1p/19q codeleted'
    }
}

metadata_path = OUTPUT_DIR / "hierarchical_metadata.json"
with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=2)

print("="*100)
print("✅ DATASETS JERÁRQUICOS CREADOS EXITOSAMENTE")
print("="*100)
print()
print(f"Todos los archivos guardados en: {OUTPUT_DIR}")
print(f"Metadata guardado en: {metadata_path}")
print()
print("Archivos generados:")
for level, info in metadata.items():
    print(f"  • {info['file']}: {info['total_slides']} slides, {info['n_classes']} clases")
print()
print("Siguiente paso: Ejecutar 2_train_hierarchical_models.py")