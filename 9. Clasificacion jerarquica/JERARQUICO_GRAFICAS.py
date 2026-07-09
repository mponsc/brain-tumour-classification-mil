"""
Script Completo de Análisis Jerárquico
=======================================

Incluye:
- Métricas completas (accuracy, precision, recall, F1)
- Análisis de errores por nivel
- Confusion matrices jerárquicas
- Sankey diagram del flujo de casos
- Árbol de decisión con métricas
- Comparación con baseline

Autor: Noé
Fecha: Enero 2026
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (accuracy_score, classification_report, 
                            confusion_matrix, precision_recall_fscore_support)
import matplotlib.pyplot as plt
import seaborn as sns
import json
import warnings
warnings.filterwarnings('ignore')

# Para Sankey
try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("⚠️  Plotly no disponible, Sankey diagram se saltará")

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

HIERARCHICAL_ROOT = Path("/home/mponcal/TFM_hierarchical")
EVALUATION_DIR = HIERARCHICAL_ROOT / "evaluation_fixed"  # CORREGIDO
OUTPUT_DIR = HIERARCHICAL_ROOT / "results_complete"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Baseline
BASELINE_RESULTS = {
    'test_accuracy': 0.612,
    'test_auc': 0.956,
    'model': 'ResNet18-ImageNet + Attention MIL'
}

print("="*100)
print("ANÁLISIS COMPLETO - CLASIFICADOR JERÁRQUICO")
print("="*100)
print()

# ============================================================================
# CARGAR DATOS
# ============================================================================

print("Cargando resultados...")
df_all = pd.read_csv(EVALUATION_DIR / "hierarchical_evaluation_all_fixed.csv")  # CORREGIDO
print(f"✓ {len(df_all)} slides evaluados")
print()

# ============================================================================
# CONFIGURACIÓN DE NIVELES
# ============================================================================

LEVELS_CONFIG = [
    {
        'name': 'Nivel 1',
        'full_name': 'BRAF-altered vs IDH-tested',
        'gt_col': 'level1_gt',
        'pred_col': 'level1_pred'
    },
    {
        'name': 'Nivel 2a',
        'full_name': 'Pilocytic vs Ganglioglioma',
        'gt_col': 'level2a_gt',
        'pred_col': 'level2a_pred'
    },
    {
        'name': 'Nivel 2b',
        'full_name': 'IDH-wildtype vs IDH-mutant',
        'gt_col': 'level2b_gt',
        'pred_col': 'level2b_pred'
    },
    {
        'name': 'Nivel 3a',
        'full_name': 'Glioblastoma vs Gliosarcoma',
        'gt_col': 'level3a_gt',
        'pred_col': 'level3a_pred'
    },
    {
        'name': 'Nivel 3b',
        'full_name': '1p/19q codeleted vs intact',
        'gt_col': 'level3b_gt',
        'pred_col': 'level3b_pred'
    },
    {
        'name': 'Nivel 4',
        'full_name': 'Oligodendroglioma Grade II vs III',
        'gt_col': 'level4_gt',
        'pred_col': 'level4_pred'
    }
]

# ============================================================================
# FUNCIÓN: MÉTRICAS DETALLADAS POR NIVEL
# ============================================================================

def calculate_detailed_metrics(df, level_config):
    """Calcula métricas detalladas para un nivel"""
    
    gt_col = level_config['gt_col']
    pred_col = level_config['pred_col']
    
    # Filtrar slides con este nivel
    df_level = df[df[gt_col].notna() & df[pred_col].notna()].copy()
    
    if len(df_level) == 0:
        return None
    
    y_true = df_level[gt_col]
    y_pred = df_level[pred_col]
    
    # Accuracy
    accuracy = accuracy_score(y_true, y_pred)
    
    # Precision, Recall, F1 por clase
    classes = sorted(y_true.unique())
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average=None, zero_division=0
    )
    
    # Métricas por clase
    class_metrics = []
    for i, cls in enumerate(classes):
        class_metrics.append({
            'class': cls,
            'precision': precision[i],
            'recall': recall[i],
            'f1': f1[i],
            'support': support[i]
        })
    
    # Macro average
    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    
    return {
        'level_name': level_config['name'],
        'full_name': level_config['full_name'],
        'n_samples': len(df_level),
        'n_classes': len(classes),
        'classes': classes,
        'accuracy': accuracy,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'class_metrics': class_metrics,
        'confusion_matrix': cm.tolist(),
        'y_true': y_true.tolist(),
        'y_pred': y_pred.tolist()
    }

# ============================================================================
# FUNCIÓN: ANÁLISIS DE ERRORES
# ============================================================================

def analyze_errors(df, level_config):
    """Analiza los errores de un nivel"""
    
    gt_col = level_config['gt_col']
    pred_col = level_config['pred_col']
    
    df_level = df[df[gt_col].notna() & df[pred_col].notna()].copy()
    
    if len(df_level) == 0:
        return None
    
    # Identificar errores
    df_level['is_error'] = df_level[gt_col] != df_level[pred_col]
    errors = df_level[df_level['is_error']]
    
    if len(errors) == 0:
        return {
            'level_name': level_config['name'],
            'n_errors': 0,
            'error_rate': 0.0,
            'error_types': []
        }
    
    # Tipos de error
    error_types = errors.groupby([gt_col, pred_col]).size().reset_index(name='count')
    error_types = error_types.sort_values('count', ascending=False)
    
    error_list = []
    for _, row in error_types.iterrows():
        error_list.append({
            'true_class': row[gt_col],
            'predicted_class': row[pred_col],
            'count': int(row['count']),
            'percentage': row['count'] / len(errors) * 100
        })
    
    return {
        'level_name': level_config['name'],
        'n_errors': len(errors),
        'error_rate': len(errors) / len(df_level),
        'error_types': error_list
    }

# ============================================================================
# ANÁLISIS POR SPLIT
# ============================================================================

def analyze_split_complete(split_name):
    """Análisis completo de un split"""
    
    print(f"{'='*100}")
    print(f"ANÁLISIS COMPLETO: {split_name.upper()}")
    print(f"{'='*100}")
    print()
    
    df_split = df_all[df_all['split'] == split_name].copy()
    
    all_metrics = []
    all_errors = []
    
    # Analizar cada nivel
    for level_config in LEVELS_CONFIG:
        print(f"{level_config['full_name']}")
        print("-" * 100)
        
        # Métricas
        metrics = calculate_detailed_metrics(df_split, level_config)
        
        if metrics:
            all_metrics.append(metrics)
            
            print(f"  Samples: {metrics['n_samples']}")
            print(f"  Accuracy: {metrics['accuracy']:.1%}")
            print(f"  Macro F1: {metrics['macro_f1']:.3f}")
            print()
            
            print("  Per-class metrics:")
            for cm in metrics['class_metrics']:
                print(f"    • {cm['class']}: "
                      f"P={cm['precision']:.3f}, "
                      f"R={cm['recall']:.3f}, "
                      f"F1={cm['f1']:.3f}, "
                      f"n={cm['support']}")
            print()
            
            # Análisis de errores
            errors = analyze_errors(df_split, level_config)
            if errors and errors['n_errors'] > 0:
                all_errors.append(errors)
                
                print(f"  Errors: {errors['n_errors']} ({errors['error_rate']:.1%})")
                print("  Most common errors:")
                for err in errors['error_types'][:3]:
                    print(f"    • {err['true_class']} → {err['predicted_class']}: "
                          f"{err['count']} cases ({err['percentage']:.1f}%)")
                print()
        else:
            print(f"  No hay datos para este nivel")
            print()
    
    # Accuracy final (end-to-end)
    print("="*100)
    print("DIAGNÓSTICO FINAL (END-TO-END)")
    print("="*100)
    
    df_final = df_split[df_split['final_diagnosis'].notna() & 
                        df_split['ground_truth_path'].notna()].copy()
    
    if len(df_final) > 0:
        final_accuracy = accuracy_score(
            df_final['ground_truth_path'], 
            df_final['final_diagnosis']
        )
        
        print(f"  Samples: {len(df_final)}")
        print(f"  Accuracy: {final_accuracy:.1%}")
        print()
        
        # Diagnósticos finales únicos
        unique_diagnoses = df_final['ground_truth_path'].nunique()
        print(f"  Unique diagnoses: {unique_diagnoses}")
        print()
    else:
        final_accuracy = None
        print("  No hay diagnósticos finales completos")
        print()
    
    return {
        'split': split_name,
        'total_slides': len(df_split),
        'metrics_by_level': all_metrics,
        'errors_by_level': all_errors,
        'final_accuracy': final_accuracy,
        'final_samples': len(df_final) if len(df_final) > 0 else 0
    }

# ============================================================================
# ANALIZAR TODOS LOS SPLITS
# ============================================================================

all_results = {}

for split in ['training', 'validation', 'test']:
    all_results[split] = analyze_split_complete(split)

# ============================================================================
# GUARDAR MÉTRICAS
# ============================================================================

print("="*100)
print("GUARDANDO MÉTRICAS")
print("="*100)
print()

# JSON completo
metrics_file = OUTPUT_DIR / "hierarchical_metrics_complete.json"
with open(metrics_file, 'w') as f:
    json.dump(all_results, f, indent=2, default=str)

print(f"✓ Métricas completas: {metrics_file}")

# CSV resumen
summary_rows = []
for split in ['training', 'validation', 'test']:
    for level_metrics in all_results[split]['metrics_by_level']:
        summary_rows.append({
            'split': split,
            'level': level_metrics['level_name'],
            'n_samples': level_metrics['n_samples'],
            'accuracy': level_metrics['accuracy'],
            'macro_f1': level_metrics['macro_f1'],
            'macro_precision': level_metrics['macro_precision'],
            'macro_recall': level_metrics['macro_recall']
        })

df_summary = pd.DataFrame(summary_rows)
summary_file = OUTPUT_DIR / "hierarchical_metrics_summary.csv"
df_summary.to_csv(summary_file, index=False)

print(f"✓ Resumen: {summary_file}")
print()

# ============================================================================
# VISUALIZACIÓN 1: ACCURACY POR NIVEL (TEST)
# ============================================================================

print("Generando visualizaciones...")
print()

test_metrics = all_results['test']['metrics_by_level']

if len(test_metrics) > 0:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Subplot 1: Accuracy
    levels = [m['level_name'] for m in test_metrics]
    accuracies = [m['accuracy'] for m in test_metrics]
    n_samples = [m['n_samples'] for m in test_metrics]
    
    bars = ax1.bar(range(len(levels)), accuracies, color='steelblue', alpha=0.8)
    
    for i, (bar, n) in enumerate(zip(bars, n_samples)):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{accuracies[i]:.1%}\n(n={n})',
                ha='center', va='bottom', fontsize=10)
    
    ax1.axhline(y=BASELINE_RESULTS['test_accuracy'], color='red', 
               linestyle='--', linewidth=2, alpha=0.7,
               label=f'Baseline: {BASELINE_RESULTS["test_accuracy"]:.1%}')
    
    ax1.set_xticks(range(len(levels)))
    ax1.set_xticklabels(levels, rotation=45, ha='right')
    ax1.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax1.set_title('Accuracy por Nivel - Test Set', fontsize=14, fontweight='bold')
    ax1.set_ylim(0, 1.05)
    ax1.legend(fontsize=10)
    ax1.grid(axis='y', alpha=0.3)
    
    # Subplot 2: F1-Score
    f1_scores = [m['macro_f1'] for m in test_metrics]
    
    bars2 = ax2.bar(range(len(levels)), f1_scores, color='darkorange', alpha=0.8)
    
    for i, bar in enumerate(bars2):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{f1_scores[i]:.3f}',
                ha='center', va='bottom', fontsize=10)
    
    ax2.set_xticks(range(len(levels)))
    ax2.set_xticklabels(levels, rotation=45, ha='right')
    ax2.set_ylabel('Macro F1-Score', fontsize=12, fontweight='bold')
    ax2.set_title('F1-Score por Nivel - Test Set', fontsize=14, fontweight='bold')
    ax2.set_ylim(0, 1.05)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plot_file = OUTPUT_DIR / "metrics_by_level.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ metrics_by_level.png")

# ============================================================================
# VISUALIZACIÓN 2: COMPARACIÓN TRAIN/VAL/TEST
# ============================================================================

fig, ax = plt.subplots(figsize=(12, 7))

x = np.arange(len(LEVELS_CONFIG))
width = 0.25

splits = ['training', 'validation', 'test']
colors = ['steelblue', 'darkorange', 'green']

for i, (split, color) in enumerate(zip(splits, colors)):
    metrics = all_results[split]['metrics_by_level']
    
    # Alinear accuracies con niveles
    accuracies = []
    for level_config in LEVELS_CONFIG:
        found = False
        for m in metrics:
            if m['level_name'] == level_config['name']:
                accuracies.append(m['accuracy'])
                found = True
                break
        if not found:
            accuracies.append(0)
    
    offset = width * (i - 1)
    bars = ax.bar(x + offset, accuracies, width, label=split.capitalize(), 
                  color=color, alpha=0.8)

ax.axhline(y=BASELINE_RESULTS['test_accuracy'], color='red', 
           linestyle='--', linewidth=2, alpha=0.7,
           label=f'Baseline (test): {BASELINE_RESULTS["test_accuracy"]:.1%}')

ax.set_xlabel('Nivel', fontsize=12, fontweight='bold')
ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
ax.set_title('Comparación Accuracy: Train/Val/Test por Nivel', 
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([lc['name'] for lc in LEVELS_CONFIG])
ax.set_ylim(0, 1.05)
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plot_file2 = OUTPUT_DIR / "train_val_test_comparison.png"
plt.savefig(plot_file2, dpi=300, bbox_inches='tight')
plt.close()

print(f"  ✓ train_val_test_comparison.png")

# ============================================================================
# VISUALIZACIÓN 3: CONFUSION MATRICES
# ============================================================================

# Crear confusion matrices para test
test_metrics = all_results['test']['metrics_by_level']

n_levels = len(test_metrics)
if n_levels > 0:
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, metrics in enumerate(test_metrics):
        if idx >= 6:
            break
        
        ax = axes[idx]
        cm = np.array(metrics['confusion_matrix'])
        classes = metrics['classes']
        
        # Normalizar
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_norm = np.nan_to_num(cm_norm)
        
        sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=classes, yticklabels=classes,
                   ax=ax, cbar=True, square=True)
        
        ax.set_title(f"{metrics['level_name']}: {metrics['full_name']}\n"
                    f"Accuracy: {metrics['accuracy']:.1%}", 
                    fontsize=11, fontweight='bold')
        ax.set_ylabel('True', fontsize=10)
        ax.set_xlabel('Predicted', fontsize=10)
        
        # Rotar labels si son largos
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    
    # Ocultar axes vacíos
    for idx in range(len(test_metrics), 6):
        axes[idx].axis('off')
    
    plt.suptitle('Confusion Matrices - Test Set', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    
    cm_file = OUTPUT_DIR / "confusion_matrices.png"
    plt.savefig(cm_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ confusion_matrices.png")

# ============================================================================
# VISUALIZACIÓN 4: ANÁLISIS DE ERRORES
# ============================================================================

test_errors = all_results['test']['errors_by_level']

if len(test_errors) > 0:
    fig, ax = plt.subplots(figsize=(12, 6))
    
    levels = [e['level_name'] for e in test_errors]
    error_rates = [e['error_rate'] * 100 for e in test_errors]
    n_errors = [e['n_errors'] for e in test_errors]
    
    bars = ax.bar(range(len(levels)), error_rates, color='salmon', alpha=0.8)
    
    for i, (bar, n) in enumerate(zip(bars, n_errors)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{error_rates[i]:.1f}%\n({n} errors)',
                ha='center', va='bottom', fontsize=10)
    
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels(levels, rotation=45, ha='right')
    ax.set_ylabel('Error Rate (%)', fontsize=12, fontweight='bold')
    ax.set_title('Error Rate por Nivel - Test Set', fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(error_rates) * 1.3 if len(error_rates) > 0 else 100)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    error_file = OUTPUT_DIR / "error_rates.png"
    plt.savefig(error_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ error_rates.png")

# ============================================================================
# VISUALIZACIÓN 5: SANKEY DIAGRAM
# ============================================================================

if PLOTLY_AVAILABLE:
    print()
    print("Generando Sankey diagram...")
    
    # Usar test set
    df_test = df_all[df_all['split'] == 'test'].copy()
    
    # Contar flujos
    flows = []
    
    # Nivel 1 → Nivel 2
    level1_counts = df_test['level1_pred'].value_counts()
    
    for pred1, count1 in level1_counts.items():
        # Si es BRAF → Nivel 2a
        if 'braf' in str(pred1).lower() or pred1 == 'Class_0':
            df_2a = df_test[df_test['level1_pred'] == pred1]
            level2a_counts = df_2a['level2a_pred'].value_counts()
            
            for pred2a, count2a in level2a_counts.items():
                if pd.notna(pred2a):
                    flows.append({
                        'source': f"L1: {pred1}",
                        'target': f"L2a: {pred2a}",
                        'value': count2a
                    })
        
        # Si es IDH → Nivel 2b
        else:
            df_2b = df_test[df_test['level1_pred'] == pred1]
            level2b_counts = df_2b['level2b_pred'].value_counts()
            
            for pred2b, count2b in level2b_counts.items():
                if pd.notna(pred2b):
                    flows.append({
                        'source': f"L1: {pred1}",
                        'target': f"L2b: {pred2b}",
                        'value': count2b
                    })
    
    if len(flows) > 0:
        # Crear nodos únicos
        all_nodes = set()
        for flow in flows:
            all_nodes.add(flow['source'])
            all_nodes.add(flow['target'])
        
        node_list = sorted(list(all_nodes))
        node_dict = {node: idx for idx, node in enumerate(node_list)}
        
        # Preparar datos para Sankey
        sources = [node_dict[f['source']] for f in flows]
        targets = [node_dict[f['target']] for f in flows]
        values = [f['value'] for f in flows]
        
        fig = go.Figure(data=[go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=node_list,
                color="steelblue"
            ),
            link=dict(
                source=sources,
                target=targets,
                value=values
            )
        )])
        
        fig.update_layout(
            title_text="Flujo de Clasificación Jerárquica - Test Set",
            font_size=12,
            height=600
        )
        
        sankey_file = OUTPUT_DIR / "sankey_diagram.html"
        fig.write_html(str(sankey_file))
        
        print(f"  ✓ sankey_diagram.html")

# ============================================================================
# VISUALIZACIÓN 6: ÁRBOL DE DECISIÓN CON MÉTRICAS
# ============================================================================

print()
print("Generando árbol de decisión...")

fig, ax = plt.subplots(figsize=(18, 12))
ax.axis('off')

# Definir posiciones de nodos
positions = {
    'root': (0.5, 0.95),
    'braf': (0.25, 0.75),
    'idh': (0.75, 0.75),
    'pilocytic': (0.15, 0.55),
    'ganglioglioma': (0.35, 0.55),
    'idh_wt': (0.65, 0.55),
    'idh_mut': (0.85, 0.55),
    'gbm': (0.55, 0.35),
    'gliosarcoma': (0.75, 0.35),
    'codeleted': (0.80, 0.35),
    'intact': (0.90, 0.35),
    'grade2': (0.75, 0.15),
    'grade3': (0.85, 0.15)
}

# Función para dibujar nodo
def draw_node(ax, pos, text, metrics_text, color='lightblue'):
    circle = plt.Circle(pos, 0.04, color=color, ec='black', linewidth=2, zorder=10)
    ax.add_patch(circle)
    ax.text(pos[0], pos[1], text, ha='center', va='center', 
            fontsize=9, fontweight='bold', zorder=11)
    ax.text(pos[0], pos[1]-0.06, metrics_text, ha='center', va='top',
            fontsize=7, style='italic', zorder=11)

# Función para dibujar arista
def draw_edge(ax, pos1, pos2, label=''):
    ax.plot([pos1[0], pos2[0]], [pos1[1], pos2[1]], 
            'k-', linewidth=1.5, alpha=0.5, zorder=1)
    if label:
        mid_x, mid_y = (pos1[0] + pos2[0])/2, (pos1[1] + pos2[1])/2
        ax.text(mid_x, mid_y, label, fontsize=7, ha='center',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Obtener métricas de test
test_metrics = all_results['test']['metrics_by_level']

# Función helper para obtener accuracy de un nivel
def get_accuracy(level_name):
    for m in test_metrics:
        if m['level_name'] == level_name:
            return m['accuracy']
    return 0.0

# Dibujar árbol
draw_node(ax, positions['root'], 'INICIO', 
          f"n={all_results['test']['total_slides']}", 'lightgreen')

# Nivel 1
acc1 = get_accuracy('Nivel 1')
draw_node(ax, positions['braf'], 'BRAF', f'Acc: {acc1:.1%}', 'lightblue')
draw_node(ax, positions['idh'], 'IDH', f'Acc: {acc1:.1%}', 'lightblue')
draw_edge(ax, positions['root'], positions['braf'])
draw_edge(ax, positions['root'], positions['idh'])

# Nivel 2a
acc2a = get_accuracy('Nivel 2a')
draw_node(ax, positions['pilocytic'], 'Pilocytic', f'Acc: {acc2a:.1%}', 'lightcoral')
draw_node(ax, positions['ganglioglioma'], 'Ganglio', f'Acc: {acc2a:.1%}', 'lightcoral')
draw_edge(ax, positions['braf'], positions['pilocytic'])
draw_edge(ax, positions['braf'], positions['ganglioglioma'])

# Nivel 2b
acc2b = get_accuracy('Nivel 2b')
draw_node(ax, positions['idh_wt'], 'IDH-WT', f'Acc: {acc2b:.1%}', 'lightyellow')
draw_node(ax, positions['idh_mut'], 'IDH-MUT', f'Acc: {acc2b:.1%}', 'lightyellow')
draw_edge(ax, positions['idh'], positions['idh_wt'])
draw_edge(ax, positions['idh'], positions['idh_mut'])

# Nivel 3a
acc3a = get_accuracy('Nivel 3a')
draw_node(ax, positions['gbm'], 'GBM', f'Acc: {acc3a:.1%}', 'plum')
draw_node(ax, positions['gliosarcoma'], 'Gliosarc', f'Acc: {acc3a:.1%}', 'plum')
draw_edge(ax, positions['idh_wt'], positions['gbm'])
draw_edge(ax, positions['idh_wt'], positions['gliosarcoma'])

# Nivel 3b
acc3b = get_accuracy('Nivel 3b')
draw_node(ax, positions['codeleted'], '1p/19q\nCodel', f'Acc: {acc3b:.1%}', 'lightsteelblue')
draw_node(ax, positions['intact'], '1p/19q\nIntact', f'Acc: {acc3b:.1%}', 'lightsteelblue')
draw_edge(ax, positions['idh_mut'], positions['codeleted'])
draw_edge(ax, positions['idh_mut'], positions['intact'])

# Nivel 4
acc4 = get_accuracy('Nivel 4')
draw_node(ax, positions['grade2'], 'Grade II', f'Acc: {acc4:.1%}', 'wheat')
draw_node(ax, positions['grade3'], 'Grade III', f'Acc: {acc4:.1%}', 'wheat')
draw_edge(ax, positions['codeleted'], positions['grade2'])
draw_edge(ax, positions['codeleted'], positions['grade3'])

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_title('Árbol de Decisión Jerárquico con Métricas (Test Set)', 
             fontsize=16, fontweight='bold', pad=20)

tree_file = OUTPUT_DIR / "decision_tree.png"
plt.savefig(tree_file, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(f"  ✓ decision_tree.png")

# ============================================================================
# RESUMEN FINAL
# ============================================================================

print()
print("="*100)
print("✅ ANÁLISIS COMPLETO FINALIZADO")
print("="*100)
print()

print("RESULTADOS TEST SET:")
print("-"*100)

for level_metrics in all_results['test']['metrics_by_level']:
    print(f"{level_metrics['level_name']}: {level_metrics['full_name']}")
    print(f"  • Accuracy: {level_metrics['accuracy']:.1%}")
    print(f"  • Macro F1: {level_metrics['macro_f1']:.3f}")
    print(f"  • Samples: {level_metrics['n_samples']}")
    print()

final_acc = all_results['test']['final_accuracy']
if final_acc:
    print(f"END-TO-END ACCURACY: {final_acc:.1%}")
    print(f"Baseline (17 clases): {BASELINE_RESULTS['test_accuracy']:.1%}")
    
    diff = final_acc - BASELINE_RESULTS['test_accuracy']
    if diff > 0:
        print(f"🎉 MEJORA: +{diff:.1%}")
    else:
        print(f"Diferencia: {diff:.1%}")
    print()

print("="*100)
print("ARCHIVOS GENERADOS:")
print("-"*100)
print(f"  • hierarchical_metrics_complete.json")
print(f"  • hierarchical_metrics_summary.csv")
print(f"  • metrics_by_level.png")
print(f"  • train_val_test_comparison.png")
print(f"  • confusion_matrices.png")
print(f"  • error_rates.png")
print(f"  • sankey_diagram.html")
print(f"  • decision_tree.png")
print()
print(f"📁 Todos los archivos en: {OUTPUT_DIR}")
print("="*100)