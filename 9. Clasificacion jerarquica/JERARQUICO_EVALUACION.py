"""
Script de Evaluación Jerárquica CORREGIDO
==========================================

CORRECCIÓN: Mapea correctamente y_pred (0,1) a nombres de clases
usando los CSVs originales de cada nivel.

Autor: Noé
Fecha: Enero 2026
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

HIERARCHICAL_ROOT = Path("/home/mponcal/TFM_hierarchical")
PREDICTIONS_DIR = HIERARCHICAL_ROOT / "predictions_full"
DATASETS_DIR = HIERARCHICAL_ROOT / "datasets"
OUTPUT_DIR = HIERARCHICAL_ROOT / "evaluation_fixed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ANNOTATIONS_FILE = "/home/mponcal/TFM/data/annotation_diagnosis.csv"

print("="*100)
print("EVALUACIÓN JERÁRQUICA CORREGIDA - CON MAPEO CORRECTO")
print("="*100)
print()

# ============================================================================
# CARGAR ANOTACIONES Y DATASETS DE CADA NIVEL
# ============================================================================

print("Cargando datasets originales para obtener mappings...")

# Cargar CSVs de cada nivel para saber qué clases son 0 y 1
level_datasets = {}

datasets_files = {
    '1': 'level1_braf_vs_idh.csv',
    '2a': 'level2a_pilocytic_vs_ganglioglioma.csv',
    '2b': 'level2b_idh_wildtype_vs_mutant.csv',
    '3a': 'level3a_gbm_vs_gliosarcoma.csv',
    '3b': 'level3b_1p19q_codeleted_vs_intact.csv',
    '4': 'level4_oligodendroglioma_grade2_vs_grade3.csv'
}

outcome_cols = {
    '1': 'level1_class',
    '2a': 'level2a_class',
    '2b': 'level2b_class',
    '3a': 'level3a_class',
    '3b': 'level3b_class',
    '4': 'level4_class'
}

# Cargar y crear mappings
class_mappings = {}

for level, csv_file in datasets_files.items():
    csv_path = DATASETS_DIR / csv_file
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        outcome_col = outcome_cols[level]
        
        # Obtener clases únicas en orden alfabético (así las codifica Slideflow)
        unique_classes = sorted(df[outcome_col].unique())
        
        # Crear mapping: índice → nombre
        mapping = {i: cls for i, cls in enumerate(unique_classes)}
        class_mappings[level] = mapping
        
        print(f"  ✓ Nivel {level}: {mapping}")
    else:
        class_mappings[level] = {}
        print(f"  ⚠️  Nivel {level}: archivo no encontrado")

print()

# ============================================================================
# CARGAR ANOTACIONES ORIGINALES
# ============================================================================

print("Cargando anotaciones originales...")
df_annot = pd.read_csv(ANNOTATIONS_FILE)
print(f"✓ {len(df_annot)} slides")
print()

# ============================================================================
# FUNCIÓN PARA CLASIFICAR DIAGNÓSTICO
# ============================================================================

def classify_diagnosis_path(diagnosis):
    """Determina el path jerárquico que un diagnóstico DEBE seguir"""
    if pd.isna(diagnosis):
        return None
    
    diag_lower = diagnosis.lower()
    
    # BRAF-altered
    if 'pilocytic' in diag_lower:
        return {
            'level1': 'BRAF-altered',
            'level2a': 'Pilocytic astrocytoma',
            'final': 'Pilocytic astrocytoma'
        }
    
    if 'ganglioglioma' in diag_lower:
        return {
            'level1': 'BRAF-altered',
            'level2a': 'Ganglioglioma',
            'final': 'Ganglioglioma'
        }
    
    # IDH-wildtype
    if 'gliosarcoma' in diag_lower:
        return {
            'level1': 'IDH-tested',
            'level2b': 'IDH-wildtype',
            'level3a': 'Gliosarcoma',
            'final': 'Gliosarcoma'
        }
    
    if 'glioblastoma' in diag_lower and 'idh-wildtype' in diag_lower:
        return {
            'level1': 'IDH-tested',
            'level2b': 'IDH-wildtype',
            'level3a': 'Glioblastoma',
            'final': 'Glioblastoma, IDH-wildtype'
        }
    
    # IDH-mutant + 1p/19q codeleted
    if 'oligodendroglioma' in diag_lower and 'idh-mutant' in diag_lower and 'codeleted' in diag_lower:
        if 'anaplastic' in diag_lower or 'grade iii' in diag_lower:
            return {
                'level1': 'IDH-tested',
                'level2b': 'IDH-mutant',
                'level3b': '1p/19q codeleted',
                'level4': 'Grade III',
                'final': 'Anaplastic oligodendroglioma, IDH-mutant and 1p/19q-codeleted'
            }
        else:
            return {
                'level1': 'IDH-tested',
                'level2b': 'IDH-mutant',
                'level3b': '1p/19q codeleted',
                'level4': 'Grade II',
                'final': 'Oligodendroglioma, IDH-mutant and 1p/19q-codeleted, Grade II'
            }
    
    # IDH-mutant + 1p/19q intact
    if 'diffuse astrocytoma' in diag_lower and 'idh-mutant' in diag_lower:
        return {
            'level1': 'IDH-tested',
            'level2b': 'IDH-mutant',
            'level3b': '1p/19q intact',
            'final': 'Diffuse astrocytoma, IDH-mutant'
        }
    
    return None

df_annot['path_info'] = df_annot['diagnosis'].apply(classify_diagnosis_path)
df_valid = df_annot[df_annot['path_info'].notna()].copy()

print(f"Slides con path válido: {len(df_valid)}")
print()

# ============================================================================
# CARGAR PREDICCIONES
# ============================================================================

print("Cargando predicciones...")
predictions = {}

for level in ['1', '2a', '2b', '3a', '3b', '4']:
    pred_file = PREDICTIONS_DIR / f"level_{level}_predictions_full.parquet"
    if pred_file.exists():
        df = pd.read_parquet(pred_file)
        
        if 'y_pred' not in df.columns:
            prob_cols = [col for col in df.columns if col.startswith('y_pred')]
            if len(prob_cols) > 0:
                df['y_pred'] = df[prob_cols].values.argmax(axis=1)
        
        # CRÍTICO: Mapear y_pred a nombres de clases
        if level in class_mappings and len(class_mappings[level]) > 0:
            df['y_pred_name'] = df['y_pred'].map(class_mappings[level])
        else:
            df['y_pred_name'] = df['y_pred'].apply(lambda x: f"Class_{x}")
        
        predictions[level] = df
        print(f"  ✓ Nivel {level}: {len(df)} predicciones")
    else:
        predictions[level] = None

print()

# ============================================================================
# EVALUAR
# ============================================================================

def evaluate_hierarchical_fixed(split='test'):
    """Evalúa con mappings correctos"""
    
    print(f"{'='*100}")
    print(f"EVALUACIÓN: {split.upper()}")
    print(f"{'='*100}")
    print()
    
    results = []
    
    for _, row in df_valid.iterrows():
        slide = row['slide']
        path_info = row['path_info']
        
        # Nivel 1
        if predictions['1'] is None:
            continue
        
        pred1 = predictions['1'][(predictions['1']['slide'] == slide) & 
                                  (predictions['1']['split'] == split)]
        
        if len(pred1) == 0:
            continue
        
        pred1 = pred1.iloc[0]
        
        result = {
            'slide': slide,
            'split': split,
            'diagnosis': row['diagnosis'],
            'ground_truth_path': path_info.get('final'),
            'level1_gt': path_info.get('level1'),
            'level1_pred': pred1['y_pred_name'],
        }
        
        # Nivel 2a o 2b según ground truth
        if path_info.get('level1') == 'BRAF-altered':
            if predictions['2a'] is not None:
                pred2a = predictions['2a'][(predictions['2a']['slide'] == slide) & 
                                           (predictions['2a']['split'] == split)]
                if len(pred2a) > 0:
                    pred2a = pred2a.iloc[0]
                    result['level2a_gt'] = path_info.get('level2a')
                    result['level2a_pred'] = pred2a['y_pred_name']
                    result['final_diagnosis'] = pred2a['y_pred_name']
        
        elif path_info.get('level1') == 'IDH-tested':
            if predictions['2b'] is not None:
                pred2b = predictions['2b'][(predictions['2b']['slide'] == slide) & 
                                           (predictions['2b']['split'] == split)]
                if len(pred2b) > 0:
                    pred2b = pred2b.iloc[0]
                    result['level2b_gt'] = path_info.get('level2b')
                    result['level2b_pred'] = pred2b['y_pred_name']
                    
                    # Nivel 3a (IDH-wildtype)
                    if path_info.get('level2b') == 'IDH-wildtype':
                        if predictions['3a'] is not None:
                            pred3a = predictions['3a'][(predictions['3a']['slide'] == slide) & 
                                                       (predictions['3a']['split'] == split)]
                            if len(pred3a) > 0:
                                pred3a = pred3a.iloc[0]
                                result['level3a_gt'] = path_info.get('level3a')
                                result['level3a_pred'] = pred3a['y_pred_name']
                                result['final_diagnosis'] = pred3a['y_pred_name']
                    
                    # Nivel 3b (IDH-mutant)
                    elif path_info.get('level2b') == 'IDH-mutant':
                        if predictions['3b'] is not None:
                            pred3b = predictions['3b'][(predictions['3b']['slide'] == slide) & 
                                                       (predictions['3b']['split'] == split)]
                            if len(pred3b) > 0:
                                pred3b = pred3b.iloc[0]
                                result['level3b_gt'] = path_info.get('level3b')
                                result['level3b_pred'] = pred3b['y_pred_name']
                                
                                # Nivel 4 (si es codeleted)
                                if path_info.get('level3b') == '1p/19q codeleted':
                                    if predictions['4'] is not None:
                                        pred4 = predictions['4'][(predictions['4']['slide'] == slide) & 
                                                                 (predictions['4']['split'] == split)]
                                        if len(pred4) > 0:
                                            pred4 = pred4.iloc[0]
                                            result['level4_gt'] = path_info.get('level4')
                                            result['level4_pred'] = pred4['y_pred_name']
                                            result['final_diagnosis'] = pred4['y_pred_name']
                                
                                elif path_info.get('level3b') == '1p/19q intact':
                                    result['final_diagnosis'] = 'Diffuse astrocytoma'
        
        results.append(result)
    
    df_results = pd.DataFrame(results)
    
    print(f"Total slides evaluados: {len(df_results)}")
    
    # Calcular accuracies
    print()
    print("ACCURACY POR NIVEL:")
    print("-" * 100)
    
    levels = [
        ('Nivel 1', 'level1_gt', 'level1_pred'),
        ('Nivel 2a', 'level2a_gt', 'level2a_pred'),
        ('Nivel 2b', 'level2b_gt', 'level2b_pred'),
        ('Nivel 3a', 'level3a_gt', 'level3a_pred'),
        ('Nivel 3b', 'level3b_gt', 'level3b_pred'),
        ('Nivel 4', 'level4_gt', 'level4_pred'),
    ]
    
    for level_name, gt_col, pred_col in levels:
        # Verificar que las columnas existen
        if gt_col not in df_results.columns or pred_col not in df_results.columns:
            continue
        
        df_level = df_results[df_results[gt_col].notna() & df_results[pred_col].notna()]
        
        if len(df_level) > 0:
            acc = accuracy_score(df_level[gt_col], df_level[pred_col])
            print(f"  {level_name}: {acc:.1%} (n={len(df_level)})")
    
    # End-to-end
    df_final = df_results[df_results['final_diagnosis'].notna() & 
                          df_results['ground_truth_path'].notna()]
    
    if len(df_final) > 0:
        final_acc = accuracy_score(df_final['ground_truth_path'], df_final['final_diagnosis'])
        print()
        print(f"  END-TO-END: {final_acc:.1%} (n={len(df_final)})")
    
    print()
    
    return df_results

# ============================================================================
# EVALUAR TODOS LOS SPLITS
# ============================================================================

all_results = {}

for split in ['training', 'validation', 'test']:
    df_results = evaluate_hierarchical_fixed(split=split)
    all_results[split] = df_results
    
    output_file = OUTPUT_DIR / f"hierarchical_evaluation_{split}_fixed.csv"
    df_results.to_csv(output_file, index=False)
    print(f"✓ Guardado: {output_file}")
    print()

# Combinar
df_all = pd.concat([
    all_results['training'].assign(split='training'),
    all_results['validation'].assign(split='validation'),
    all_results['test'].assign(split='test')
], ignore_index=True)

output_all = OUTPUT_DIR / "hierarchical_evaluation_all_fixed.csv"
df_all.to_csv(output_all, index=False)

print(f"✓ Guardado combinado: {output_all}")
print()

print("="*100)
print("✅ EVALUACIÓN CORREGIDA COMPLETADA")
print("="*100)