#!/usr/bin/env python3
"""
Script COMPLETO de análisis CV con TODAS las gráficas - RetCCL
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

# Configurar matplotlib
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

# =====================================================
# CONFIGURACIÓN - RETCCL CV
# =====================================================
MIL_OUTDIR = "/home/mponcal/TFM/TFM_project/models/mil_retccl_cv_diagnosis_17classes"
OUTPUT_DIR = Path(MIL_OUTDIR) / "analysis_cv_results"
OUTPUT_DIR.mkdir(exist_ok=True)

N_FOLDS = 5

print("=" * 90)
print("📊 ANÁLISIS COMPLETO - K-FOLD CROSS-VALIDATION - RETCCL")
print("=" * 90)
print(f"   🧠 Feature extractor: RetCCL (2048 dims)")
print(f"   📊 Preentrenado: 32K WSIs histopatológicas")
print("=" * 90)

# =====================================================
# CARGAR DATOS
# =====================================================
print("\n[1/11] 📂 Cargando datos...")

# Cargar mapeo de clases
with open(Path(MIL_OUTDIR) / 'class_mapping_retccl.json', 'r') as f:
    class_mapping = json.load(f)

n_classes = len(class_mapping)
class_names = [class_mapping[str(i)] for i in range(n_classes)]
class_names_short = [name[:50] + "..." if len(name) > 50 else name for name in class_names]

print(f"      ✅ {n_classes} clases cargadas")

# Cargar predicciones de CV
predictions_file = Path(MIL_OUTDIR) / "predictions_complete_cv_retccl.parquet"
if not predictions_file.exists():
    predictions_file = Path(MIL_OUTDIR) / "predictions_complete_cv_retccl.csv"
    df_all = pd.read_csv(predictions_file)
else:
    df_all = pd.read_parquet(predictions_file)

print(f"      ✅ Predicciones: {len(df_all)} registros")
print(f"\n      📊 Distribución:")
print(df_all.groupby(['split', 'fold']).size())

# =====================================================
# FUNCIÓN: CALCULAR MÉTRICAS POR FOLD
# =====================================================
def calculate_metrics_per_fold(df, n_classes):
    results = []
    prob_cols = [col for col in df.columns if col.startswith('y_pred') and len(col) > 6 and col[6:].isdigit()]
    prob_cols_sorted = sorted(prob_cols, key=lambda x: int(x.replace('y_pred', '')))
    
    for split in df['split'].unique():
        for fold in df['fold'].unique():
            fold_data = df[(df['split'] == split) & (df['fold'] == fold)]
            if len(fold_data) == 0:
                continue
            
            y_true = fold_data['y_true'].values
            y_pred = fold_data['y_pred'].values
            y_prob = fold_data[prob_cols_sorted].values if len(prob_cols_sorted) > 0 else None
            
            # Métricas básicas
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true, y_pred, labels=range(n_classes), zero_division=0
            )
            acc = accuracy_score(y_true, y_pred)
            
            # AUC por clase
            auc_scores = {}
            if y_prob is not None:
                y_true_bin = label_binarize(y_true, classes=range(n_classes))
                for i in range(n_classes):
                    try:
                        if i in y_true and np.sum(y_true_bin[:, i] == 1) > 0 and np.sum(y_true_bin[:, i] == 0) > 0:
                            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
                            auc_scores[i] = auc(fpr, tpr)
                        else:
                            auc_scores[i] = np.nan
                    except:
                        auc_scores[i] = np.nan
            
            # Por clase
            for class_idx in range(n_classes):
                results.append({
                    'fold': fold, 'split': split, 'class_id': class_idx,
                    'class_name': class_names[class_idx],
                    'precision': precision[class_idx], 'recall': recall[class_idx],
                    'f1': f1[class_idx], 'support': support[class_idx],
                    'auc': auc_scores.get(class_idx, np.nan) if y_prob is not None else np.nan
                })
            
            # Global
            results.append({
                'fold': fold, 'split': split, 'class_id': -1, 'class_name': 'Overall',
                'precision': np.nan, 'recall': np.nan, 'f1': np.mean(f1),
                'support': len(y_true), 'accuracy': acc,
                'auc': np.nanmean(list(auc_scores.values())) if auc_scores else np.nan
            })
    
    return pd.DataFrame(results)

print("\n[2/11] 🔍 Calculando métricas...")
metrics_df = calculate_metrics_per_fold(df_all, n_classes)
overall_metrics = metrics_df[metrics_df['class_id'] == -1].copy()
print(f"      ✅ Métricas calculadas: {len(metrics_df)} registros")

# =====================================================
# GRÁFICA 1: BOXPLOTS ACCURACY (NUEVA)
# =====================================================
print("\n[3/11] 📊 Boxplots de accuracy...")

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
colors = {'train': 'skyblue', 'val': 'lightcoral', 'test': 'lightgreen'}

for idx, split in enumerate(['train', 'val', 'test']):
    ax = axes[idx]
    split_data = overall_metrics[overall_metrics['split'] == split]
    
    if len(split_data) == 0:
        continue
    
    bp = ax.boxplot([split_data['accuracy'].values], widths=0.6, patch_artist=True,
                     boxprops=dict(facecolor=colors[split], alpha=0.7),
                     medianprops=dict(color='red', linewidth=2))
    ax.scatter([1]*len(split_data), split_data['accuracy'].values, 
               alpha=0.6, s=100, color='darkblue', zorder=3)
    
    mean_val = split_data['accuracy'].mean()
    std_val = split_data['accuracy'].std()
    ax.axhline(mean_val, color='green', linestyle='--', linewidth=2)
    
    ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax.set_title(f'{split.upper()}\n(μ={mean_val:.3f}, σ={std_val:.3f})', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)

plt.suptitle('Accuracy Distribution Across Folds - RetCCL', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'boxplot_accuracy_per_split_retccl.png', dpi=300, bbox_inches='tight')
print(f"      ✅ boxplot_accuracy_per_split_retccl.png")
plt.close()

# =====================================================
# GRÁFICA 2: BOXPLOTS F1/AUC/PRECISION/RECALL POR CLASE
# =====================================================
print("\n[4/11] 📊 Boxplots completos por clase...")

test_class_metrics = metrics_df[(metrics_df['class_id'] != -1) & (metrics_df['split'] == 'test')]

if len(test_class_metrics) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(28, 20))  # 2x2 grid
    
    # Preparar datos
    f1_by_class = []
    auc_by_class = []
    precision_by_class = []
    recall_by_class = []
    labels = []
    
    for class_id in range(n_classes):
        class_data = test_class_metrics[test_class_metrics['class_id'] == class_id]
        if len(class_data) > 0:
            f1_by_class.append(class_data['f1'].values)
            auc_by_class.append(class_data['auc'].values)
            precision_by_class.append(class_data['precision'].values)
            recall_by_class.append(class_data['recall'].values)
            labels.append(f"{class_id}: {class_names_short[class_id]}")
    
    # F1-Score
    ax = axes[0, 0]
    bp = ax.boxplot(f1_by_class, vert=False, patch_artist=True,
                   boxprops=dict(facecolor='lightblue', alpha=0.7),
                   medianprops=dict(color='red', linewidth=2))
    ax.set_yticks(range(1, len(labels)+1))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('F1-Score', fontsize=13, fontweight='bold')
    ax.set_title('F1-Score Distribution (TEST) - RetCCL', fontsize=15, fontweight='bold')
    ax.set_xlim([0, 1])
    ax.grid(axis='x', alpha=0.3)
    
    # AUC
    ax = axes[0, 1]
    bp = ax.boxplot(auc_by_class, vert=False, patch_artist=True,
                   boxprops=dict(facecolor='lightyellow', alpha=0.7),
                   medianprops=dict(color='red', linewidth=2))
    ax.set_yticks(range(1, len(labels)+1))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('AUC', fontsize=13, fontweight='bold')
    ax.set_title('AUC Distribution (TEST) - RetCCL', fontsize=15, fontweight='bold')
    ax.set_xlim([0, 1])
    ax.grid(axis='x', alpha=0.3)
    
    # Precision
    ax = axes[1, 0]
    bp = ax.boxplot(precision_by_class, vert=False, patch_artist=True,
                   boxprops=dict(facecolor='lightcoral', alpha=0.7),
                   medianprops=dict(color='red', linewidth=2))
    ax.set_yticks(range(1, len(labels)+1))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('Precision', fontsize=13, fontweight='bold')
    ax.set_title('Precision Distribution (TEST) - RetCCL', fontsize=15, fontweight='bold')
    ax.set_xlim([0, 1])
    ax.grid(axis='x', alpha=0.3)
    
    # Recall
    ax = axes[1, 1]
    bp = ax.boxplot(recall_by_class, vert=False, patch_artist=True,
                   boxprops=dict(facecolor='lightgreen', alpha=0.7),
                   medianprops=dict(color='red', linewidth=2))
    ax.set_yticks(range(1, len(labels)+1))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('Recall', fontsize=13, fontweight='bold')
    ax.set_title('Recall Distribution (TEST) - RetCCL', fontsize=15, fontweight='bold')
    ax.set_xlim([0, 1])
    ax.grid(axis='x', alpha=0.3)
    
    plt.suptitle('Comprehensive Metrics Distribution by Class (TEST SET) - RetCCL', 
                fontsize=18, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'boxplot_all_metrics_per_class_test_retccl.png', dpi=300, bbox_inches='tight')
    print(f"      ✅ boxplot_all_metrics_per_class_test_retccl.png")
    plt.close()

# =====================================================
# GRÁFICA 3: CONFUSION MATRICES AGREGADAS (NUEVA)
# =====================================================
print("\n[5/11] 📈 Confusion matrices agregadas...")

for split in ['train', 'val', 'test']:
    split_data = df_all[df_all['split'] == split]
    if len(split_data) == 0:
        continue
    
    cm_total = confusion_matrix(split_data['y_true'], split_data['y_pred'], labels=range(n_classes))
    cm_normalized = cm_total.astype('float') / (cm_total.sum(axis=1)[:, np.newaxis] + 1e-10)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(28, 12))
    
    # Absoluta
    sns.heatmap(cm_total, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names_short, yticklabels=class_names_short,
                ax=ax1, cbar_kws={'label': 'Count'}, annot_kws={'size': 8})
    ax1.set_xlabel('Predicted', fontsize=14, fontweight='bold')
    ax1.set_ylabel('True', fontsize=14, fontweight='bold')
    ax1.set_title(f'Confusion Matrix - {split.upper()} (All Folds Aggregated) - RetCCL', fontsize=16, fontweight='bold')
    plt.setp(ax1.get_xticklabels(), rotation=45, ha='right', fontsize=10)
    plt.setp(ax1.get_yticklabels(), rotation=0, fontsize=10)
    
    # Normalizada
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names_short, yticklabels=class_names_short,
                ax=ax2, vmin=0, vmax=1, cbar_kws={'label': 'Recall'}, annot_kws={'size': 8})
    ax2.set_xlabel('Predicted', fontsize=14, fontweight='bold')
    ax2.set_ylabel('True', fontsize=14, fontweight='bold')
    ax2.set_title(f'Confusion Matrix - {split.upper()} (Normalized) - RetCCL', fontsize=16, fontweight='bold')
    plt.setp(ax2.get_xticklabels(), rotation=45, ha='right', fontsize=10)
    plt.setp(ax2.get_yticklabels(), rotation=0, fontsize=10)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f'confusion_matrix_aggregated_{split}_retccl.png', dpi=300, bbox_inches='tight')
    print(f"      ✅ confusion_matrix_aggregated_{split}_retccl.png")
    plt.close()

# =====================================================
# GRÁFICA 4: COMPARACIÓN CON ERROR BARS (NUEVA)
# =====================================================
print("\n[6/11] 📊 Comparación train/val/test con error bars...")

agg_data = []
for split in ['train', 'val', 'test']:
    split_overall = overall_metrics[overall_metrics['split'] == split]
    if len(split_overall) > 0:
        agg_data.append({
            'split': split,
            'accuracy_mean': split_overall['accuracy'].mean(),
            'accuracy_std': split_overall['accuracy'].std(),
            'f1_mean': split_overall['f1'].mean(),
            'f1_std': split_overall['f1'].std(),
            'auc_mean': split_overall['auc'].mean(),
            'auc_std': split_overall['auc'].std()
        })

agg_df = pd.DataFrame(agg_data)

if len(agg_df) > 0:
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    splits_list = agg_df['split'].values
    colors_list = [colors[s] for s in splits_list]
    
    # Accuracy
    ax = axes[0]
    bars = ax.bar(splits_list, agg_df['accuracy_mean'], color=colors_list, 
                  edgecolor='black', linewidth=1.5, alpha=0.8)
    ax.errorbar(splits_list, agg_df['accuracy_mean'], yerr=agg_df['accuracy_std'],
               fmt='none', ecolor='black', capsize=10, linewidth=2)
    for bar, mean, std in zip(bars, agg_df['accuracy_mean'], agg_df['accuracy_std']):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + std + 0.02,
               f'{mean:.3f}±{std:.3f}', ha='center', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=13, fontweight='bold')
    ax.set_title('Accuracy (Mean ± Std) - RetCCL', fontsize=15, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    # F1-Score
    ax = axes[1]
    bars = ax.bar(splits_list, agg_df['f1_mean'], color=colors_list,
                 edgecolor='black', linewidth=1.5, alpha=0.8)
    ax.errorbar(splits_list, agg_df['f1_mean'], yerr=agg_df['f1_std'],
               fmt='none', ecolor='black', capsize=10, linewidth=2)
    for bar, mean, std in zip(bars, agg_df['f1_mean'], agg_df['f1_std']):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + std + 0.02,
               f'{mean:.3f}±{std:.3f}', ha='center', fontsize=12, fontweight='bold')
    ax.set_ylabel('F1-Score', fontsize=13, fontweight='bold')
    ax.set_title('F1-Score (Mean ± Std) - RetCCL', fontsize=15, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    # AUC
    ax = axes[2]
    bars = ax.bar(splits_list, agg_df['auc_mean'], color=colors_list,
                 edgecolor='black', linewidth=1.5, alpha=0.8)
    ax.errorbar(splits_list, agg_df['auc_mean'], yerr=agg_df['auc_std'],
               fmt='none', ecolor='black', capsize=10, linewidth=2)
    for bar, mean, std in zip(bars, agg_df['auc_mean'], agg_df['auc_std']):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + std + 0.02,
               f'{mean:.3f}±{std:.3f}', ha='center', fontsize=12, fontweight='bold')
    ax.set_ylabel('AUC', fontsize=13, fontweight='bold')
    ax.set_title('AUC (Mean ± Std) - RetCCL', fontsize=15, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    plt.suptitle('Train/Val/Test Comparison - RetCCL', fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'comparison_train_val_test_retccl.png', dpi=300, bbox_inches='tight')
    print(f"      ✅ comparison_train_val_test_retccl.png")
    plt.close()

# =====================================================
# GRÁFICA 5: LÍNEAS POR FOLD (NUEVA)
# =====================================================
print("\n[7/11] 📉 Métricas por fold (líneas)...")

fig, axes = plt.subplots(2, 2, figsize=(20, 14))

for split in ['train', 'val', 'test']:
    split_overall = overall_metrics[overall_metrics['split'] == split]
    if len(split_overall) == 0:
        continue
    fold_nums = sorted(split_overall['fold'].unique())
    
    # Accuracy
    ax = axes[0, 0]
    acc_values = [split_overall[split_overall['fold'] == f]['accuracy'].values[0] for f in fold_nums]
    ax.plot(fold_nums, acc_values, marker='o', linewidth=2.5, markersize=10, label=split.capitalize(), alpha=0.8)
    
    # F1
    ax = axes[0, 1]
    f1_values = [split_overall[split_overall['fold'] == f]['f1'].values[0] for f in fold_nums]
    ax.plot(fold_nums, f1_values, marker='s', linewidth=2.5, markersize=10, label=split.capitalize(), alpha=0.8)
    
    # AUC
    ax = axes[1, 0]
    auc_values = [split_overall[split_overall['fold'] == f]['auc'].values[0] for f in fold_nums]
    ax.plot(fold_nums, auc_values, marker='^', linewidth=2.5, markersize=10, label=split.capitalize(), alpha=0.8)
    
    # Support
    ax = axes[1, 1]
    support_values = [split_overall[split_overall['fold'] == f]['support'].values[0] for f in fold_nums]
    ax.plot(fold_nums, support_values, marker='D', linewidth=2.5, markersize=10, label=split.capitalize(), alpha=0.8)

axes[0, 0].set_title('Accuracy per Fold - RetCCL', fontsize=14, fontweight='bold')
axes[0, 0].set_ylim([0, 1])
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].set_title('F1-Score per Fold - RetCCL', fontsize=14, fontweight='bold')
axes[0, 1].set_ylim([0, 1])
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].set_title('AUC per Fold - RetCCL', fontsize=14, fontweight='bold')
axes[1, 0].set_ylim([0, 1])
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

axes[1, 1].set_title('Sample Size per Fold - RetCCL', fontsize=14, fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.suptitle('Metrics Evolution Across Folds - RetCCL', fontsize=18, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'metrics_per_fold_lines_retccl.png', dpi=300, bbox_inches='tight')
print(f"      ✅ metrics_per_fold_lines_retccl.png")
plt.close()

# =====================================================
# GRÁFICA 6: ROC CURVES AGREGADAS
# =====================================================
print("\n[8/11] 📉 ROC curves agregadas...")

test_data = df_all[df_all['split'] == 'test']
if len(test_data) > 0:
    prob_cols = [col for col in test_data.columns if col.startswith('y_pred') and len(col) > 6 and col[6:].isdigit()]
    prob_cols_sorted = sorted(prob_cols, key=lambda x: int(x.replace('y_pred', '')))
    
    if len(prob_cols_sorted) > 0:
        y_true = test_data['y_true'].values
        y_prob = test_data[prob_cols_sorted].values
        y_true_bin = label_binarize(y_true, classes=range(n_classes))
        
        n_rows = (n_classes + 3) // 4
        fig, axes = plt.subplots(n_rows, 4, figsize=(28, 7*n_rows))
        axes = axes.flatten()
        
        for class_idx in range(n_classes):
            ax = axes[class_idx]
            if class_idx in y_true and np.sum(y_true_bin[:, class_idx]) > 0:
                fpr, tpr, _ = roc_curve(y_true_bin[:, class_idx], y_prob[:, class_idx])
                auc_val = auc(fpr, tpr)
                ax.plot(fpr, tpr, 'b-', lw=2.5, label=f'AUC={auc_val:.3f}', alpha=0.8)
            ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random', alpha=0.5)
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('FPR', fontsize=11)
            ax.set_ylabel('TPR', fontsize=11)
            ax.set_title(f'{class_idx}: {class_names_short[class_idx]}', fontsize=12, fontweight='bold')
            ax.legend(loc="lower right", fontsize=9)
            ax.grid(True, alpha=0.3)
        
        for i in range(n_classes, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle('ROC Curves - TEST (All Folds) - RetCCL', fontsize=20, fontweight='bold')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'roc_curves_test_aggregated_retccl.png', dpi=300, bbox_inches='tight')
        print(f"      ✅ roc_curves_test_aggregated_retccl.png")
        plt.close()

# =====================================================
# GRÁFICA 7: PER-CLASS CON ERROR BARS
# =====================================================
print("\n[9/11] 📊 Métricas por clase con error bars...")

test_class = metrics_df[(metrics_df['class_id'] != -1) & (metrics_df['split'] == 'test')]

if len(test_class) > 0:
    class_stats = test_class.groupby('class_id').agg({
        'precision': ['mean', 'std'],
        'recall': ['mean', 'std'],
        'f1': ['mean', 'std'],
        'auc': ['mean', 'std']
    }).reset_index()
    
    class_stats_sorted = class_stats.sort_values(('f1', 'mean'))
    sorted_ids = class_stats_sorted['class_id'].values
    
    fig, axes = plt.subplots(2, 2, figsize=(24, 16))
    y_pos = np.arange(len(sorted_ids))
    
    # Precision
    ax = axes[0, 0]
    prec_mean = [class_stats_sorted[class_stats_sorted['class_id'] == i][('precision', 'mean')].values[0] for i in sorted_ids]
    prec_std = [class_stats_sorted[class_stats_sorted['class_id'] == i][('precision', 'std')].values[0] for i in sorted_ids]
    ax.barh(y_pos, prec_mean, xerr=prec_std, color='skyblue', edgecolor='black', linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{int(i)}: {class_names_short[int(i)]}" for i in sorted_ids], fontsize=9)
    ax.set_xlabel('Precision (Mean ± Std)', fontsize=13, fontweight='bold')
    ax.set_title('Precision by Class (TEST) - RetCCL', fontsize=15, fontweight='bold')
    ax.set_xlim([0, 1])
    ax.grid(axis='x', alpha=0.3)
    
    # Recall
    ax = axes[0, 1]
    rec_mean = [class_stats_sorted[class_stats_sorted['class_id'] == i][('recall', 'mean')].values[0] for i in sorted_ids]
    rec_std = [class_stats_sorted[class_stats_sorted['class_id'] == i][('recall', 'std')].values[0] for i in sorted_ids]
    ax.barh(y_pos, rec_mean, xerr=rec_std, color='lightcoral', edgecolor='black', linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{int(i)}: {class_names_short[int(i)]}" for i in sorted_ids], fontsize=9)
    ax.set_xlabel('Recall (Mean ± Std)', fontsize=13, fontweight='bold')
    ax.set_title('Recall by Class (TEST) - RetCCL', fontsize=15, fontweight='bold')
    ax.set_xlim([0, 1])
    ax.grid(axis='x', alpha=0.3)
    
    # F1
    ax = axes[1, 0]
    f1_mean = [class_stats_sorted[class_stats_sorted['class_id'] == i][('f1', 'mean')].values[0] for i in sorted_ids]
    f1_std = [class_stats_sorted[class_stats_sorted['class_id'] == i][('f1', 'std')].values[0] for i in sorted_ids]
    ax.barh(y_pos, f1_mean, xerr=f1_std, color='lightgreen', edgecolor='black', linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{int(i)}: {class_names_short[int(i)]}" for i in sorted_ids], fontsize=9)
    ax.set_xlabel('F1-Score (Mean ± Std)', fontsize=13, fontweight='bold')
    ax.set_title('F1-Score by Class (TEST) - RetCCL', fontsize=15, fontweight='bold')
    ax.set_xlim([0, 1])
    ax.grid(axis='x', alpha=0.3)
    
    # AUC
    ax = axes[1, 1]
    auc_mean = [class_stats_sorted[class_stats_sorted['class_id'] == i][('auc', 'mean')].values[0] for i in sorted_ids]
    auc_std = [class_stats_sorted[class_stats_sorted['class_id'] == i][('auc', 'std')].values[0] for i in sorted_ids]
    auc_mean = [0 if np.isnan(v) else v for v in auc_mean]
    auc_std = [0 if np.isnan(v) else v for v in auc_std]
    ax.barh(y_pos, auc_mean, xerr=auc_std, color='lightyellow', edgecolor='black', linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{int(i)}: {class_names_short[int(i)]}" for i in sorted_ids], fontsize=9)
    ax.set_xlabel('AUC (Mean ± Std)', fontsize=13, fontweight='bold')
    ax.set_title('AUC by Class (TEST) - RetCCL', fontsize=15, fontweight='bold')
    ax.set_xlim([0, 1])
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'per_class_metrics_test_aggregated_retccl.png', dpi=300, bbox_inches='tight')
    print(f"      ✅ per_class_metrics_test_aggregated_retccl.png")
    plt.close()

# =====================================================
# GRÁFICA 8: COMPARACIÓN F1/AUC/SUPPORT
# =====================================================
print("\n[10/11] 📊 Comparación métricas summary...")

if len(test_class) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(24, 16))
    x = np.arange(n_classes)
    
    # F1 por clase
    ax = axes[0, 0]
    f1_means = [class_stats[class_stats['class_id'] == i][('f1', 'mean')].values[0] 
               if i in class_stats['class_id'].values else 0 for i in range(n_classes)]
    ax.bar(x, f1_means, color='lightgreen', edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Class ID', fontsize=13, fontweight='bold')
    ax.set_ylabel('F1-Score (Mean)', fontsize=13, fontweight='bold')
    ax.set_title('F1-Score by Class - RetCCL', fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}" for i in range(n_classes)], fontsize=10)
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    # AUC por clase
    ax = axes[0, 1]
    auc_means = [class_stats[class_stats['class_id'] == i][('auc', 'mean')].values[0] 
                if i in class_stats['class_id'].values else 0 for i in range(n_classes)]
    auc_means = [0 if np.isnan(v) else v for v in auc_means]
    ax.bar(x, auc_means, color='lightyellow', edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Class ID', fontsize=13, fontweight='bold')
    ax.set_ylabel('AUC (Mean)', fontsize=13, fontweight='bold')
    ax.set_title('AUC by Class - RetCCL', fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}" for i in range(n_classes)], fontsize=10)
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    # Support
    ax = axes[1, 0]
    support_mean = test_class.groupby('class_id')['support'].mean()
    support_vals = [support_mean[i] if i in support_mean.index else 0 for i in range(n_classes)]
    ax.bar(x, support_vals, color='skyblue', edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Class ID', fontsize=13, fontweight='bold')
    ax.set_ylabel('Samples (Mean)', fontsize=13, fontweight='bold')
    ax.set_title('Sample Distribution - RetCCL', fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}" for i in range(n_classes)], fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    
    # Overall accuracy
    ax = axes[1, 1]
    bars = ax.bar(agg_df['split'], agg_df['accuracy_mean'], 
                 color=[colors[s] for s in agg_df['split']], 
                 edgecolor='black', linewidth=1.5, width=0.6)
    for bar, acc in zip(bars, agg_df['accuracy_mean']):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
               f'{acc:.3f}', ha='center', fontsize=16, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=13, fontweight='bold')
    ax.set_title('Overall Accuracy - RetCCL', fontsize=15, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'metrics_comparison_summary_retccl.png', dpi=300, bbox_inches='tight')
    print(f"      ✅ metrics_comparison_summary_retccl.png")
    plt.close()

# =====================================================
# GUARDAR CSV
# =====================================================
print("\n[11/11] 💾 Guardando CSVs...")

metrics_df.to_csv(OUTPUT_DIR / 'metrics_per_fold_complete_retccl.csv', index=False)
agg_df.to_csv(OUTPUT_DIR / 'metrics_aggregated_summary_retccl.csv', index=False)

if len(test_class) > 0:
    # Crear nuevo DataFrame para evitar conflictos
    class_stats_export = pd.DataFrame()
    class_stats_export['class_id'] = class_stats['class_id'].values
    class_stats_export['class_name'] = [class_names[int(i)] for i in class_stats['class_id'].values]
    class_stats_export['precision_mean'] = class_stats[('precision', 'mean')].values
    class_stats_export['precision_std'] = class_stats[('precision', 'std')].values
    class_stats_export['recall_mean'] = class_stats[('recall', 'mean')].values
    class_stats_export['recall_std'] = class_stats[('recall', 'std')].values
    class_stats_export['f1_mean'] = class_stats[('f1', 'mean')].values
    class_stats_export['f1_std'] = class_stats[('f1', 'std')].values
    class_stats_export['auc_mean'] = class_stats[('auc', 'mean')].values
    class_stats_export['auc_std'] = class_stats[('auc', 'std')].values
    
    class_stats_export.to_csv(OUTPUT_DIR / 'metrics_per_class_test_retccl.csv', index=False)

print(f"      ✅ metrics_per_fold_complete_retccl.csv")
print(f"      ✅ metrics_aggregated_summary_retccl.csv")
print(f"      ✅ metrics_per_class_test_retccl.csv")

# =====================================================
# RESUMEN FINAL
# =====================================================
print("\n" + "=" * 90)
print("✅ ANÁLISIS COMPLETADO - RETCCL CV")
print("=" * 90)

print(f"\n📁 Resultados: {OUTPUT_DIR}/")
print(f"\n📊 Archivos generados:")
print(f"   🔹 BOXPLOTS:")
print(f"      • boxplot_accuracy_per_split_retccl.png")
print(f"      • boxplot_all_metrics_per_class_test_retccl.png")
print(f"   🔹 CONFUSION MATRICES:")
print(f"      • confusion_matrix_aggregated_train_retccl.png")
print(f"      • confusion_matrix_aggregated_val_retccl.png")
print(f"      • confusion_matrix_aggregated_test_retccl.png")
print(f"   🔹 COMPARACIONES:")
print(f"      • comparison_train_val_test_retccl.png")
print(f"      • metrics_comparison_summary_retccl.png")
print(f"   🔹 EVOLUCIÓN:")
print(f"      • metrics_per_fold_lines_retccl.png")
print(f"   🔹 ROC CURVES:")
print(f"      • roc_curves_test_aggregated_retccl.png")
print(f"   🔹 PER-CLASS:")
print(f"      • per_class_metrics_test_aggregated_retccl.png")
print(f"   🔹 CSV:")
print(f"      • metrics_per_fold_complete_retccl.csv")
print(f"      • metrics_aggregated_summary_retccl.csv")
print(f"      • metrics_per_class_test_retccl.csv")

print(f"\n📈 MÉTRICAS (CROSS-VALIDATION) - RETCCL:")
print("=" * 90)

for _, row in agg_df.iterrows():
    split = row['split'].upper()
    print(f"\n{split}:")
    print(f"   Accuracy: {row['accuracy_mean']:.3f} ± {row['accuracy_std']:.3f}")
    print(f"   F1-Score: {row['f1_mean']:.3f} ± {row['f1_std']:.3f}")
    print(f"   AUC:      {row['auc_mean']:.3f} ± {row['auc_std']:.3f}")

if len(test_class) > 0:
    test_class_avg = test_class.groupby(['class_id', 'class_name'])['f1'].mean().reset_index()
    test_class_avg_sorted = test_class_avg.sort_values('f1')
    
    print(f"\n🔴 Top 5 PEOR F1-Score (TEST):")
    for _, row in test_class_avg_sorted.head(5).iterrows():
        support_avg = test_class[test_class['class_id'] == row['class_id']]['support'].mean()
        print(f"   • Clase {int(row['class_id'])}: {row['class_name'][:60]} (F1={row['f1']:.3f}, n≈{support_avg:.0f})")
    
    print(f"\n✅ Top 5 MEJOR F1-Score (TEST):")
    for _, row in test_class_avg_sorted.tail(5).iterrows():
        support_avg = test_class[test_class['class_id'] == row['class_id']]['support'].mean()
        print(f"   • Clase {int(row['class_id'])}: {row['class_name'][:60]} (F1={row['f1']:.3f}, n≈{support_avg:.0f})")

print("\n" + "=" * 90)
print("💡 INTERPRETACIÓN:")
print("=" * 90)
print("📦 Boxplots pequeños = Modelo consistente (✅)")
print("📦 Boxplots grandes = Modelo variable (⚠️)")
print("📊 Error bars (±std) = Incertidumbre del modelo")
print("📈 Líneas paralelas = Splits consistentes")
print("🎯 Matrices agregadas = Más robustas que individuales")
print("\n🧠 RetCCL (2048 dims) vs ResNet18 (512 dims):")
print("   • Preentrenado en histopatología → Mejor rendimiento esperado")
print("   • Features más ricas → Mayor capacidad discriminativa")
print("=" * 90)