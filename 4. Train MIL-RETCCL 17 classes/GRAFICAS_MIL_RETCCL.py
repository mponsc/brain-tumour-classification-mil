import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, accuracy_score
from sklearn.preprocessing import label_binarize
from sklearn.metrics import precision_recall_fscore_support
import warnings
warnings.filterwarnings('ignore')

# Configurar matplotlib para mejor calidad
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

# =====================================================
# CONFIGURACIÓN - RETCCL
# =====================================================
MIL_OUTDIR = "/home/mponcal/TFM/TFM_project/models/mil_diagnosis_17classes_retccl"
OUTPUT_DIR = Path(MIL_OUTDIR) / "analysis_results"
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 80)
print("📊 ANÁLISIS Y VISUALIZACIÓN DE RESULTADOS MIL - RETCCL")
print("=" * 80)

# =====================================================
# CARGAR DATOS
# =====================================================
print("\n[1/7] 📂 Cargando datos...")

# Encontrar modelo más reciente
model_dirs = sorted(Path(MIL_OUTDIR).glob("*-attention_mil-*"))
if len(model_dirs) == 0:
    print("❌ No se encontró ningún modelo")
    exit(1)

model_dir = model_dirs[-1]
print(f"      Modelo: {model_dir.name}")

# Cargar mapeo de clases
with open(Path(MIL_OUTDIR) / 'class_mapping_retccl.json', 'r') as f:
    class_mapping = json.load(f)

n_classes = len(class_mapping)
class_names = [class_mapping[str(i)] for i in range(n_classes)]

# Verificar que tenemos nombres, no números
if class_names[0] == "0":
    raise ValueError("❌ class_mapping_retccl.json contiene números. Ejecuta train.py de nuevo.")

print(f"      ✅ {n_classes} clases cargadas")
print(f"      ✅ Nombres verificados (ej: {class_names[0][:50]}...)")

# Cargar predicciones completas (train + val + test)
predictions_file = model_dir / "predictions_complete.parquet"

# Verificar que existe
if not predictions_file.exists():
    raise FileNotFoundError(f"❌ No se encontró {predictions_file}. Ejecuta generate_predictions_retccl.py primero.")

df_all = pd.read_parquet(predictions_file)
print(f"      ✅ Predicciones cargadas: {len(df_all)} slides")

# Cargar splits
splits_file = Path(MIL_OUTDIR) / "data_splits.csv"
df_splits = pd.read_csv(splits_file)

# Verificar si df_all ya tiene columna 'split'
if 'split' not in df_all.columns:
    # Merge predicciones con splits
    df_all = df_all.merge(df_splits, on='slide', how='left')
    print(f"      ✅ Merged con splits")

# Verificar que tenemos datos de los 3 splits
has_train = 'train' in df_all['split'].values
has_val = 'val' in df_all['split'].values
has_test = 'test' in df_all['split'].values

print(f"\n      📊 Distribución:")
if has_train:
    print(f"      Train: {len(df_all[df_all['split']=='train'])} slides")
if has_val:
    print(f"      Val:   {len(df_all[df_all['split']=='val'])} slides")
if has_test:
    print(f"      Test:  {len(df_all[df_all['split']=='test'])} slides")

# =====================================================
# FUNCIÓN: EXTRAER Y_TRUE Y Y_PRED
# =====================================================
def extract_predictions(df):
    """Extrae y_true, y_pred, y_prob de un DataFrame"""
    # Identificar columnas de predicción
    pred_cols = [col for col in df.columns if col.startswith('y_pred')]
    pred_cols_sorted = sorted(pred_cols, key=lambda x: int(x.replace('y_pred', '')))
    
    # Matriz de probabilidades
    y_prob = df[pred_cols_sorted].values
    
    # Predicciones (clase con mayor probabilidad)
    y_pred_class = np.argmax(y_prob, axis=1)
    
    # Etiquetas verdaderas
    if 'y_true' in df.columns:
        y_true = df['y_true'].values
    elif 'diagnosis_encoded' in df.columns:
        y_true = df['diagnosis_encoded'].values
    else:
        possible_cols = [col for col in df.columns if 'true' in col.lower() or 'label' in col.lower()]
        if len(possible_cols) > 0:
            y_true = df[possible_cols[0]].values
        else:
            raise ValueError("No se encontró columna de ground truth")
    
    return y_true, y_pred_class, y_prob

# =====================================================
# FUNCIÓN: CALCULAR MÉTRICAS (CORREGIDA)
# =====================================================
def calculate_metrics(y_true, y_pred, y_prob, n_classes, dataset_name=""):
    """Calcula todas las métricas para un conjunto de datos"""
    # Métricas básicas
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(n_classes), zero_division=0
    )
    
    # AUC por clase (con manejo de errores)
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    roc_auc = {}
    
    for i in range(n_classes):
        try:
            # Verificar que la clase existe en y_true
            if i not in y_true:
                print(f"      ⚠️  [{dataset_name}] Clase {i} no está presente")
                roc_auc[i] = np.nan
                continue
            
            # Verificar que hay al menos 1 positivo y 1 negativo
            n_positives = np.sum(y_true_bin[:, i] == 1)
            n_negatives = np.sum(y_true_bin[:, i] == 0)
            
            if n_positives == 0 or n_negatives == 0:
                print(f"      ⚠️  [{dataset_name}] Clase {i} tiene solo {'positivos' if n_negatives == 0 else 'negativos'} ({n_positives} pos, {n_negatives} neg)")
                roc_auc[i] = np.nan
                continue
            
            # Calcular ROC
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
            roc_auc[i] = auc(fpr, tpr)
            
        except Exception as e:
            print(f"      ⚠️  [{dataset_name}] Error calculando AUC para clase {i}: {str(e)}")
            roc_auc[i] = np.nan
    
    # Calcular AUC promedio ignorando NaN
    auc_values = [v for v in roc_auc.values() if not np.isnan(v)]
    auc_mean = np.mean(auc_values) if len(auc_values) > 0 else np.nan
    
    # Accuracy global
    acc = accuracy_score(y_true, y_pred)
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'support': support,
        'roc_auc': roc_auc,
        'auc_mean': auc_mean,
        'accuracy': acc
    }

# =====================================================
# EXTRAER DATOS DE TRAIN/VAL/TEST
# =====================================================
print("\n[2/7] 🔍 Procesando predicciones...")

# Preparar diccionario para métricas
datasets = {}
metrics_dict = {}

if has_train:
    train_data = df_all[df_all['split']=='train']
    y_true_train, y_pred_train, y_prob_train = extract_predictions(train_data)
    metrics_train = calculate_metrics(y_true_train, y_pred_train, y_prob_train, n_classes, "TRAIN")
    datasets['train'] = ('train', y_true_train, y_pred_train, y_prob_train)
    metrics_dict['train'] = metrics_train
    print(f"      ✅ Train: {len(y_true_train)} slides procesados")

if has_val:
    val_data = df_all[df_all['split']=='val']
    y_true_val, y_pred_val, y_prob_val = extract_predictions(val_data)
    metrics_val = calculate_metrics(y_true_val, y_pred_val, y_prob_val, n_classes, "VAL")
    datasets['val'] = ('val', y_true_val, y_pred_val, y_prob_val)
    metrics_dict['val'] = metrics_val
    print(f"      ✅ Val:   {len(y_true_val)} slides procesados")

if has_test:
    test_data = df_all[df_all['split']=='test']
    y_true_test, y_pred_test, y_prob_test = extract_predictions(test_data)
    metrics_test = calculate_metrics(y_true_test, y_pred_test, y_prob_test, n_classes, "TEST")
    datasets['test'] = ('test', y_true_test, y_pred_test, y_prob_test)
    metrics_dict['test'] = metrics_test
    print(f"      ✅ Test:  {len(y_true_test)} slides procesados")

# =====================================================
# GRÁFICA 1: CONFUSION MATRICES SEPARADAS
# =====================================================
print("\n[3/7] 📈 Generando matrices de confusión individuales...")

for split_name, (name, y_true, y_pred, y_prob) in datasets.items():
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-10)
    
    # Crear figura con 2 subplots (absoluta y normalizada)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(28, 12))
    
    # Matriz absoluta
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=ax1, cbar_kws={'label': 'Count'}, annot_kws={'size': 8})
    ax1.set_xlabel('Predicted', fontsize=14, fontweight='bold')
    ax1.set_ylabel('True', fontsize=14, fontweight='bold')
    ax1.set_title(f'Confusion Matrix - {name.upper()} SET (Counts) - RetCCL', fontsize=16, fontweight='bold', pad=20)
    plt.setp(ax1.get_xticklabels(), rotation=45, ha='right', fontsize=10)
    plt.setp(ax1.get_yticklabels(), rotation=0, fontsize=10)
    
    # Matriz normalizada
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=ax2, vmin=0, vmax=1, cbar_kws={'label': 'Recall'}, annot_kws={'size': 8})
    ax2.set_xlabel('Predicted', fontsize=14, fontweight='bold')
    ax2.set_ylabel('True', fontsize=14, fontweight='bold')
    ax2.set_title(f'Confusion Matrix - {name.upper()} SET (Normalized) - RetCCL', fontsize=16, fontweight='bold', pad=20)
    plt.setp(ax2.get_xticklabels(), rotation=45, ha='right', fontsize=10)
    plt.setp(ax2.get_yticklabels(), rotation=0, fontsize=10)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f'confusion_matrix_{name}_retccl.png', dpi=300, bbox_inches='tight')
    print(f"      ✅ Guardado: confusion_matrix_{name}_retccl.png")
    plt.close()

# =====================================================
# GRÁFICA 2: ROC CURVES COMPARISON
# =====================================================
print("\n[4/7] 📉 Generando curvas ROC comparativas...")

# Crear figura con subplots para cada clase
fig, axes = plt.subplots(5, 4, figsize=(28, 28))
axes = axes.flatten()

colors = {'train': 'b', 'val': 'g', 'test': 'r'}
labels_map = {'train': 'Train', 'val': 'Val', 'test': 'Test'}

for class_idx in range(n_classes):
    ax = axes[class_idx]
    
    for split_name, (name, y_true, y_pred, y_prob) in datasets.items():
        y_true_bin = label_binarize(y_true, classes=range(n_classes))
        if class_idx in y_true and np.sum(y_true_bin[:, class_idx]) > 0:
            fpr, tpr, _ = roc_curve(y_true_bin[:, class_idx], y_prob[:, class_idx])
            auc_val = auc(fpr, tpr)
            ax.plot(fpr, tpr, f'{colors[split_name]}-', lw=2.5, 
                   label=f'{labels_map[split_name]} (AUC={auc_val:.3f})', alpha=0.8)
    
    # Random baseline
    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random', alpha=0.5)
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title(f'Class {class_idx}: {class_names[class_idx]}', fontsize=12, fontweight='bold')
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)

# Ocultar ejes sobrantes
for i in range(n_classes, len(axes)):
    axes[i].axis('off')

plt.suptitle('ROC Curves Comparison - Train/Val/Test (RetCCL)', fontsize=20, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'roc_curves_comparison_retccl.png', dpi=300, bbox_inches='tight')
print(f"      ✅ Guardado: roc_curves_comparison_retccl.png")
plt.close()

# =====================================================
# GRÁFICA 3: METRICS COMPARISON (TRAIN/VAL/TEST)
# =====================================================
print("\n[5/7] 📊 Generando comparación de métricas...")

# Preparar datos para comparación
metrics_comparison = []
for i in range(n_classes):
    row = {
        'Class_ID': i,
        'Class': class_names[i],
    }
    
    if has_train:
        row['Train_F1'] = metrics_dict['train']['f1'][i]
        row['Train_AUC'] = metrics_dict['train']['roc_auc'][i] if not np.isnan(metrics_dict['train']['roc_auc'][i]) else 0
        row['Train_Support'] = metrics_dict['train']['support'][i]
    
    if has_val:
        row['Val_F1'] = metrics_dict['val']['f1'][i]
        row['Val_AUC'] = metrics_dict['val']['roc_auc'][i] if not np.isnan(metrics_dict['val']['roc_auc'][i]) else 0
        row['Val_Support'] = metrics_dict['val']['support'][i]
    
    if has_test:
        row['Test_F1'] = metrics_dict['test']['f1'][i]
        row['Test_AUC'] = metrics_dict['test']['roc_auc'][i] if not np.isnan(metrics_dict['test']['roc_auc'][i]) else 0
        row['Test_Support'] = metrics_dict['test']['support'][i]
    
    metrics_comparison.append(row)

comparison_df = pd.DataFrame(metrics_comparison)

# Crear gráfica
fig, axes = plt.subplots(2, 2, figsize=(24, 16))

# F1-Score comparison
ax = axes[0, 0]
x = np.arange(n_classes)
width = 0.25

bars_data = []
colors_list = []
labels_list = []

if has_train:
    bars_data.append(comparison_df['Train_F1'])
    colors_list.append('skyblue')
    labels_list.append('Train')

if has_val:
    bars_data.append(comparison_df['Val_F1'])
    colors_list.append('lightcoral')
    labels_list.append('Val')

if has_test:
    bars_data.append(comparison_df['Test_F1'])
    colors_list.append('lightgreen')
    labels_list.append('Test')

n_bars = len(bars_data)
for i, (data, color, label) in enumerate(zip(bars_data, colors_list, labels_list)):
    offset = (i - n_bars/2 + 0.5) * width
    ax.bar(x + offset, data, width, label=label, color=color, edgecolor='black', linewidth=0.5)

ax.set_xlabel('Class ID', fontsize=13, fontweight='bold')
ax.set_ylabel('F1-Score', fontsize=13, fontweight='bold')
ax.set_title('F1-Score Comparison by Class (RetCCL)', fontsize=15, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels([f"{i}" for i in range(n_classes)], fontsize=10)
ax.legend(fontsize=12, loc='upper right')
ax.set_ylim([0, 1])
ax.grid(axis='y', alpha=0.3, linestyle='--')

# AUC comparison
ax = axes[0, 1]
bars_data = []

if has_train:
    bars_data.append(comparison_df['Train_AUC'])

if has_val:
    bars_data.append(comparison_df['Val_AUC'])

if has_test:
    bars_data.append(comparison_df['Test_AUC'])

for i, (data, color, label) in enumerate(zip(bars_data, colors_list, labels_list)):
    offset = (i - n_bars/2 + 0.5) * width
    ax.bar(x + offset, data, width, label=label, color=color, edgecolor='black', linewidth=0.5)

ax.set_xlabel('Class ID', fontsize=13, fontweight='bold')
ax.set_ylabel('AUC', fontsize=13, fontweight='bold')
ax.set_title('AUC Comparison by Class (RetCCL)', fontsize=15, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels([f"{i}" for i in range(n_classes)], fontsize=10)
ax.legend(fontsize=12, loc='upper right')
ax.set_ylim([0, 1])
ax.grid(axis='y', alpha=0.3, linestyle='--')

# Support (samples per class)
ax = axes[1, 0]
bars_data = []

if has_train:
    bars_data.append(comparison_df['Train_Support'])

if has_val:
    bars_data.append(comparison_df['Val_Support'])

if has_test:
    bars_data.append(comparison_df['Test_Support'])

for i, (data, color, label) in enumerate(zip(bars_data, colors_list, labels_list)):
    offset = (i - n_bars/2 + 0.5) * width
    ax.bar(x + offset, data, width, label=label, color=color, edgecolor='black', linewidth=0.5)

ax.set_xlabel('Class ID', fontsize=13, fontweight='bold')
ax.set_ylabel('Number of Samples', fontsize=13, fontweight='bold')
ax.set_title('Sample Distribution by Class (RetCCL)', fontsize=15, fontweight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels([f"{i}" for i in range(n_classes)], fontsize=10)
ax.legend(fontsize=12, loc='upper right')
ax.grid(axis='y', alpha=0.3, linestyle='--')

# Overall accuracy
ax = axes[1, 1]
splits = []
accuracies = []
colors_acc = []

if has_train:
    splits.append('Train')
    accuracies.append(metrics_dict['train']['accuracy'])
    colors_acc.append('skyblue')

if has_val:
    splits.append('Val')
    accuracies.append(metrics_dict['val']['accuracy'])
    colors_acc.append('lightcoral')

if has_test:
    splits.append('Test')
    accuracies.append(metrics_dict['test']['accuracy'])
    colors_acc.append('lightgreen')

bars = ax.bar(splits, accuracies, color=colors_acc, width=0.6, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Accuracy', fontsize=13, fontweight='bold')
ax.set_title('Overall Accuracy Comparison (RetCCL)', fontsize=15, fontweight='bold', pad=15)
ax.set_ylim([0, 1])
ax.grid(axis='y', alpha=0.3, linestyle='--')

for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
            f'{acc:.3f}', ha='center', va='bottom', fontsize=16, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'metrics_comparison_retccl.png', dpi=300, bbox_inches='tight')
print(f"      ✅ Guardado: metrics_comparison_retccl.png")
plt.close()

# =====================================================
# GRÁFICA 4: PER-CLASS DETAILED METRICS
# =====================================================
print("\n[6/7] 📊 Generando métricas detalladas por clase...")

# Ordenar por F1 de test (o val si no hay test, o train si no hay val)
sort_col = 'Test_F1' if has_test else ('Val_F1' if has_val else 'Train_F1')
comparison_df_sorted = comparison_df.sort_values(sort_col, ascending=True)

fig, axes = plt.subplots(2, 2, figsize=(24, 16))

# Precision comparison (sorted)
ax = axes[0, 0]
y_pos = np.arange(n_classes)

offset_val = 0
if has_train:
    precision_train = [metrics_dict['train']['precision'][i] for i in comparison_df_sorted['Class_ID']]
    ax.barh(y_pos - 0.2, precision_train, 0.35, label='Train', color='skyblue', edgecolor='black', linewidth=0.5)
    offset_val = 0.2

if has_val:
    precision_val = [metrics_dict['val']['precision'][i] for i in comparison_df_sorted['Class_ID']]
    ax.barh(y_pos + offset_val, precision_val, 0.35, label='Val', color='lightcoral', edgecolor='black', linewidth=0.5)

if has_test:
    precision_test = [metrics_dict['test']['precision'][i] for i in comparison_df_sorted['Class_ID']]
    ax.barh(y_pos + 0.4, precision_test, 0.35, label='Test', color='lightgreen', edgecolor='black', linewidth=0.5)

ax.set_yticks(y_pos)
ax.set_yticklabels([f"{row['Class_ID']}: {row['Class']}" for _, row in comparison_df_sorted.iterrows()], fontsize=9)
ax.set_xlabel('Precision', fontsize=13, fontweight='bold')
ax.set_title('Precision by Class (Sorted by F1) - RetCCL', fontsize=15, fontweight='bold', pad=15)
ax.set_xlim([0, 1])
ax.legend(fontsize=11, loc='lower right')
ax.grid(axis='x', alpha=0.3, linestyle='--')

# Recall comparison (sorted)
ax = axes[0, 1]

offset_val = 0
if has_train:
    recall_train = [metrics_dict['train']['recall'][i] for i in comparison_df_sorted['Class_ID']]
    ax.barh(y_pos - 0.2, recall_train, 0.35, label='Train', color='skyblue', edgecolor='black', linewidth=0.5)
    offset_val = 0.2

if has_val:
    recall_val = [metrics_dict['val']['recall'][i] for i in comparison_df_sorted['Class_ID']]
    ax.barh(y_pos + offset_val, recall_val, 0.35, label='Val', color='lightcoral', edgecolor='black', linewidth=0.5)

if has_test:
    recall_test = [metrics_dict['test']['recall'][i] for i in comparison_df_sorted['Class_ID']]
    ax.barh(y_pos + 0.4, recall_test, 0.35, label='Test', color='lightgreen', edgecolor='black', linewidth=0.5)

ax.set_yticks(y_pos)
ax.set_yticklabels([f"{row['Class_ID']}: {row['Class']}" for _, row in comparison_df_sorted.iterrows()], fontsize=9)
ax.set_xlabel('Recall', fontsize=13, fontweight='bold')
ax.set_title('Recall by Class (Sorted by F1) - RetCCL', fontsize=15, fontweight='bold', pad=15)
ax.set_xlim([0, 1])
ax.legend(fontsize=11, loc='lower right')
ax.grid(axis='x', alpha=0.3, linestyle='--')

# F1-Score (sorted)
ax = axes[1, 0]

offset_val = 0
if has_train:
    f1_train = [metrics_dict['train']['f1'][i] for i in comparison_df_sorted['Class_ID']]
    ax.barh(y_pos - 0.2, f1_train, 0.35, label='Train', color='skyblue', edgecolor='black', linewidth=0.5)
    offset_val = 0.2

if has_val:
    f1_val = [metrics_dict['val']['f1'][i] for i in comparison_df_sorted['Class_ID']]
    ax.barh(y_pos + offset_val, f1_val, 0.35, label='Val', color='lightcoral', edgecolor='black', linewidth=0.5)

if has_test:
    f1_test = [metrics_dict['test']['f1'][i] for i in comparison_df_sorted['Class_ID']]
    ax.barh(y_pos + 0.4, f1_test, 0.35, label='Test', color='lightgreen', edgecolor='black', linewidth=0.5)

ax.set_yticks(y_pos)
ax.set_yticklabels([f"{row['Class_ID']}: {row['Class']}" for _, row in comparison_df_sorted.iterrows()], fontsize=9)
ax.set_xlabel('F1-Score', fontsize=13, fontweight='bold')
ax.set_title('F1-Score by Class (Sorted) - RetCCL', fontsize=15, fontweight='bold', pad=15)
ax.set_xlim([0, 1])
ax.legend(fontsize=11, loc='lower right')
ax.grid(axis='x', alpha=0.3, linestyle='--')

# AUC (sorted, excluding NaN)
ax = axes[1, 1]

offset_val = 0
if has_train:
    auc_train = [metrics_dict['train']['roc_auc'][i] if not np.isnan(metrics_dict['train']['roc_auc'][i]) else 0 for i in comparison_df_sorted['Class_ID']]
    ax.barh(y_pos - 0.2, auc_train, 0.35, label='Train', color='skyblue', edgecolor='black', linewidth=0.5)
    offset_val = 0.2

if has_val:
    auc_val = [metrics_dict['val']['roc_auc'][i] if not np.isnan(metrics_dict['val']['roc_auc'][i]) else 0 for i in comparison_df_sorted['Class_ID']]
    ax.barh(y_pos + offset_val, auc_val, 0.35, label='Val', color='lightcoral', edgecolor='black', linewidth=0.5)

if has_test:
    auc_test = [metrics_dict['test']['roc_auc'][i] if not np.isnan(metrics_dict['test']['roc_auc'][i]) else 0 for i in comparison_df_sorted['Class_ID']]
    ax.barh(y_pos + 0.4, auc_test, 0.35, label='Test', color='lightgreen', edgecolor='black', linewidth=0.5)

ax.set_yticks(y_pos)
ax.set_yticklabels([f"{row['Class_ID']}: {row['Class']}" for _, row in comparison_df_sorted.iterrows()], fontsize=9)
ax.set_xlabel('AUC', fontsize=13, fontweight='bold')
ax.set_title('AUC by Class (Sorted by F1) - RetCCL', fontsize=15, fontweight='bold', pad=15)
ax.set_xlim([0, 1])
ax.legend(fontsize=11, loc='lower right')
ax.grid(axis='x', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'per_class_metrics_detailed_retccl.png', dpi=300, bbox_inches='tight')
print(f"      ✅ Guardado: per_class_metrics_detailed_retccl.png")
plt.close()

# =====================================================
# GRÁFICA 5: TRAINING HISTORY
# =====================================================
print("\n[7/7] 📈 Generando gráfica de training history...")

# Buscar archivo de training history
history_files = list(model_dir.glob("*history*.csv"))
if len(history_files) == 0:
    history_files = list(model_dir.glob("*log*.csv"))

if len(history_files) > 0:
    history_df = pd.read_csv(history_files[0])
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    # Loss
    ax = axes[0]
    if 'train_loss' in history_df.columns and 'valid_loss' in history_df.columns:
        ax.plot(history_df.index, history_df['train_loss'], 'b-', label='Train Loss', linewidth=2.5, marker='o', markersize=4)
        ax.plot(history_df.index, history_df['valid_loss'], 'r-', label='Val Loss', linewidth=2.5, marker='s', markersize=4)
        ax.set_xlabel('Epoch', fontsize=13, fontweight='bold')
        ax.set_ylabel('Loss', fontsize=13, fontweight='bold')
        ax.set_title('Training and Validation Loss (RetCCL)', fontsize=15, fontweight='bold', pad=15)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3, linestyle='--')
    
    # AUC
    ax = axes[1]
    if 'roc_auc_score' in history_df.columns:
        ax.plot(history_df.index, history_df['roc_auc_score'], 'g-', label='Val AUC', linewidth=2.5, marker='D', markersize=4)
        ax.set_xlabel('Epoch', fontsize=13, fontweight='bold')
        ax.set_ylabel('AUC', fontsize=13, fontweight='bold')
        ax.set_title('Validation AUC (RetCCL)', fontsize=15, fontweight='bold', pad=15)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'training_history_retccl.png', dpi=300, bbox_inches='tight')
    print(f"      ✅ Guardado: training_history_retccl.png")
    plt.close()
else:
    print("      ⚠️  No se encontró archivo de training history")

# =====================================================
# GUARDAR MÉTRICAS EN CSV
# =====================================================
print("\n💾 Guardando métricas en CSV...")

comparison_df.to_csv(OUTPUT_DIR / 'metrics_comparison_retccl.csv', index=False)
print(f"      ✅ Guardado: metrics_comparison_retccl.csv")

# =====================================================
# RESUMEN FINAL
# =====================================================
print("\n" + "=" * 80)
print("✅ ANÁLISIS COMPLETADO - RETCCL")
print("=" * 80)

print(f"\n📁 Resultados guardados en: {OUTPUT_DIR}/")
print(f"\n📊 Archivos generados:")

if has_train:
    print(f"   • confusion_matrix_train_retccl.png")
if has_val:
    print(f"   • confusion_matrix_val_retccl.png")
if has_test:
    print(f"   • confusion_matrix_test_retccl.png")

print(f"   • roc_curves_comparison_retccl.png")
print(f"   • metrics_comparison_retccl.png")
print(f"   • per_class_metrics_detailed_retccl.png")
print(f"   • training_history_retccl.png")
print(f"   • metrics_comparison_retccl.csv")

print(f"\n📈 Resumen de métricas:")

if has_train:
    print(f"\n   TRAIN:")
    print(f"   • Accuracy: {metrics_dict['train']['accuracy']:.3f}")
    print(f"   • AUC promedio: {metrics_dict['train']['auc_mean']:.3f}")
    print(f"   • F1-Score promedio: {np.mean(metrics_dict['train']['f1']):.3f}")

if has_val:
    print(f"\n   VALIDATION:")
    print(f"   • Accuracy: {metrics_dict['val']['accuracy']:.3f}")
    print(f"   • AUC promedio: {metrics_dict['val']['auc_mean']:.3f}")
    print(f"   • F1-Score promedio: {np.mean(metrics_dict['val']['f1']):.3f}")

if has_test:
    print(f"\n   TEST:")
    print(f"   • Accuracy: {metrics_dict['test']['accuracy']:.3f}")
    print(f"   • AUC promedio: {metrics_dict['test']['auc_mean']:.3f}")
    print(f"   • F1-Score promedio: {np.mean(metrics_dict['test']['f1']):.3f}")

# Mostrar clases problemáticas (con NaN en AUC)
print(f"\n⚠️  Clases con AUC problemático (muy pocos samples o solo una clase presente):")
any_problems = False

for split_name in ['train', 'val', 'test']:
    if split_name not in metrics_dict:
        continue
    
    metrics = metrics_dict[split_name]
    nan_classes = [i for i, auc_val in metrics['roc_auc'].items() if np.isnan(auc_val)]
    
    if len(nan_classes) > 0:
        any_problems = True
        print(f"\n   {split_name.upper()}:")
        for class_idx in nan_classes:
            support = metrics['support'][class_idx]
            print(f"   • Clase {class_idx} ({class_names[class_idx]}): {support} samples")

if not any_problems:
    print("   ✅ No hay problemas detectados")

# Identificar clases con peor rendimiento
print(f"\n🔴 Top 5 clases con PEOR F1-Score ({'Test' if has_test else 'Val' if has_val else 'Train'}):")
worst_classes = comparison_df_sorted.head(5)
for _, row in worst_classes.iterrows():
    if has_test:
        f1_score = row['Test_F1']
        support = row['Test_Support']
    elif has_val:
        f1_score = row['Val_F1']
        support = row['Val_Support']
    else:
        f1_score = row['Train_F1']
        support = row['Train_Support']
    print(f"   • Clase {row['Class_ID']}: {row['Class']} (F1={f1_score:.3f}, n={support})")

print(f"\n✅ Top 5 clases con MEJOR F1-Score ({'Test' if has_test else 'Val' if has_val else 'Train'}):")
best_classes = comparison_df_sorted.tail(5)
for _, row in best_classes.iterrows():
    if has_test:
        f1_score = row['Test_F1']
        support = row['Test_Support']
    elif has_val:
        f1_score = row['Val_F1']
        support = row['Val_Support']
    else:
        f1_score = row['Train_F1']
        support = row['Train_Support']
    print(f"   • Clase {row['Class_ID']}: {row['Class']} (F1={f1_score:.3f}, n={support})")

print("\n" + "=" * 80)