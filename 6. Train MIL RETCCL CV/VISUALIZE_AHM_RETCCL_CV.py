import slideflow as sf
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import warnings
warnings.filterwarnings('ignore')

# =====================================================
# CONFIGURACIÓN
# =====================================================
PROJECT_PATH = "/home/mponcal/TFM/TFM_project"
ANNOTATIONS = "/home/mponcal/TFM/data/annotation_diagnosis.csv"
MIL_OUTDIR = "/home/mponcal/TFM/TFM_project/models/mil_retccl_cv_diagnosis_17classes"
SLIDES_ROOT = "/media/fragilro/6TB/downloaded_images_all"

# Seleccionar fold específico o 'all' para todos
SELECTED_FOLD = 'all'  # Cambiar a 0, 1, 2, 3, 4 para fold específico

OUTPUT_DIR = Path(MIL_OUTDIR) / "attention_heatmaps_visualization_retccl_cv"
OUTPUT_DIR.mkdir(exist_ok=True)

TILE_PX = 256
TILE_UM = '10x'

print("=" * 80)
print("🔬 P2: EXPLICABILIDAD - ATTENTION HEATMAPS RETCCL CV")
print("=" * 80)

# =====================================================
# CARGAR CLASS MAPPING
# =====================================================
print("\n[1/7] 📂 Cargando class mapping...")

mapping_file = Path(MIL_OUTDIR) / 'class_mapping_retccl.json'
with open(mapping_file, 'r') as f:
    class_mapping = json.load(f)

print(f"      ✅ {len(class_mapping)} clases cargadas")

# =====================================================
# DETERMINAR FOLDS A PROCESAR
# =====================================================
print(f"\n[2/7] 🔍 Determinando folds a procesar...")

if SELECTED_FOLD == 'all':
    folds_to_process = [0, 1, 2, 3, 4]
    print(f"      ✅ Procesando TODOS los folds: {folds_to_process}")
else:
    folds_to_process = [int(SELECTED_FOLD)]
    print(f"      ✅ Procesando solo fold {SELECTED_FOLD}")

# =====================================================
# CARGAR PREDICCIONES COMPLETAS
# =====================================================
print("\n[3/7] 🎯 Cargando predicciones CV completas...")

predictions_file = Path(MIL_OUTDIR) / "predictions_complete_cv_retccl.parquet"
if not predictions_file.exists():
    raise FileNotFoundError(f"❌ No se encontró {predictions_file}")

df_all = pd.read_parquet(predictions_file)

print(f"      ✅ Total predicciones: {len(df_all)}")
print(f"      Splits: {df_all['split'].unique()}")
print(f"      Folds: {sorted(df_all['fold'].unique())}")

# ✅ USAR VAL SET (attention solo se generó en val durante training)
df_val = df_all[df_all['split'] == 'val'].copy()

print(f"\n      ⚠️  NOTA: Usando VALIDATION set (attention solo disponible para val)")
print(f"      Total validation slides: {len(df_val)}")

# Identificar y_pred (columnas de probabilidades por clase)
pred_cols = [col for col in df_val.columns if col.startswith('y_pred') and col != 'y_pred']
if not pred_cols:
    raise ValueError("❌ No se encontraron columnas y_pred en el DataFrame")

pred_cols_sorted = sorted(pred_cols, key=lambda x: int(x.replace('y_pred', '')))

# Si ya existe y_pred_class, usarla; si no, calcularla
if 'y_pred_class' in df_val.columns:
    print(f"      ℹ️  Usando columna y_pred_class existente")
elif 'y_pred' in df_val.columns:
    df_val['y_pred_class'] = df_val['y_pred'].astype(int)
    print(f"      ℹ️  Usando columna y_pred existente")
else:
    df_val['y_pred_class'] = df_val[pred_cols_sorted].values.argmax(axis=1)
    print(f"      ℹ️  Calculando y_pred_class desde probabilidades")
df_val['correct'] = df_val['y_true'] == df_val['y_pred_class']

print(f"      Correctas: {df_val['correct'].sum()}")
print(f"      Incorrectas: {(~df_val['correct']).sum()}")

# =====================================================
# MAPEAR ARCHIVOS DE ATTENTION POR FOLD
# =====================================================
print("\n[4/7] 🗂️  Mapeando archivos de attention por fold...")

fold_attention_maps = {}

for fold_id in folds_to_process:
    fold_dir = Path(MIL_OUTDIR) / f"fold_{fold_id}"
    
    # Buscar subdirectorio del modelo
    model_subdirs = sorted(fold_dir.glob("*-fold*_retccl"))
    
    if len(model_subdirs) == 0:
        print(f"      ⚠️  Fold {fold_id}: No se encontró directorio de modelo")
        continue
    
    model_dir = model_subdirs[0]
    attention_dir = model_dir / "attention"
    
    if not attention_dir.exists():
        print(f"      ⚠️  Fold {fold_id}: No existe directorio attention/")
        continue
    
    attention_files = list(attention_dir.glob("*.npz"))
    
    # Crear mapeo slide_id -> archivo
    attention_map = {}
    for att_file in attention_files:
        slide_id = att_file.stem.replace('_att', '')
        attention_map[slide_id] = att_file
    
    fold_attention_maps[fold_id] = attention_map
    
    print(f"      ✅ Fold {fold_id}: {len(attention_map)} archivos de attention")

if len(fold_attention_maps) == 0:
    raise RuntimeError("❌ No se encontraron archivos de attention en ningún fold")

total_attention_files = sum(len(m) for m in fold_attention_maps.values())
print(f"\n      📊 Total archivos de attention: {total_attention_files}")

# =====================================================
# VERIFICAR COINCIDENCIAS
# =====================================================
print("\n[5/7] 🔗 Verificando coincidencias...")

for fold_id, attention_map in fold_attention_maps.items():
    df_fold_val = df_val[df_val['fold'] == fold_id]
    
    val_slide_ids = set(df_fold_val['slide'].values)
    attention_slide_ids = set(attention_map.keys())
    matches = val_slide_ids & attention_slide_ids
    
    print(f"\n      Fold {fold_id}:")
    print(f"         Val slides: {len(val_slide_ids)}")
    print(f"         Attention files: {len(attention_slide_ids)}")
    print(f"         Coincidencias: {len(matches)} ✅")
    
    if len(matches) == 0:
        print(f"         ⚠️  WARNING: No hay coincidencias en fold {fold_id}")

# =====================================================
# SELECCIONAR SLIDES REPRESENTATIVOS
# =====================================================
print("\n[6/7] 📋 Seleccionando slides representativos...")

selected_slides = []

for fold_id in folds_to_process:
    if fold_id not in fold_attention_maps:
        continue
    
    attention_map = fold_attention_maps[fold_id]
    df_fold_val = df_val[df_val['fold'] == fold_id]
    
    for class_id in range(len(class_mapping)):
        class_name = class_mapping[str(class_id)]
        
        # Slides de esta clase EN VALIDATION de este fold
        class_slides = df_fold_val[df_fold_val['y_true'] == class_id]
        
        # ✅ FILTRAR: Solo slides que tienen archivo de attention
        class_slides = class_slides[class_slides['slide'].isin(attention_map.keys())]
        
        if len(class_slides) == 0:
            continue
        
        # 1. Slide correctamente clasificado con MAYOR confianza
        correct_slides = class_slides[class_slides['correct']]
        if len(correct_slides) > 0:
            correct_slides = correct_slides.copy()
            correct_slides['confidence'] = correct_slides.apply(
                lambda row: row[f'y_pred{int(row["y_true"])}'], axis=1
            )
            best_correct = correct_slides.nlargest(1, 'confidence').iloc[0]
            selected_slides.append({
                'fold': fold_id,
                'slide': best_correct['slide'],
                'y_true': class_id,
                'y_pred': best_correct['y_pred_class'],
                'correct': True,
                'confidence': best_correct['confidence'],
                'type': 'correct_high_conf'
            })
        
        # 2. Slide INcorrectamente clasificado
        incorrect_slides = class_slides[~class_slides['correct']]
        if len(incorrect_slides) > 0:
            worst = incorrect_slides.iloc[0]
            selected_slides.append({
                'fold': fold_id,
                'slide': worst['slide'],
                'y_true': class_id,
                'y_pred': worst['y_pred_class'],
                'correct': False,
                'confidence': worst[f'y_pred{int(worst["y_pred_class"])}'],
                'type': 'incorrect'
            })

df_selected = pd.DataFrame(selected_slides)

print(f"\n      ✅ Seleccionados {len(df_selected)} slides:")
print(f"         Correctos: {(df_selected['correct']).sum()}")
print(f"         Incorrectos: {(~df_selected['correct']).sum()}")

# Distribución por fold
if 'fold' in df_selected.columns:
    print(f"\n      📊 Distribución por fold:")
    for fold_id in sorted(df_selected['fold'].unique()):
        n = len(df_selected[df_selected['fold'] == fold_id])
        print(f"         Fold {fold_id}: {n} slides")

df_selected.to_csv(OUTPUT_DIR / 'selected_slides_retccl_cv.csv', index=False)
print(f"      💾 Lista guardada: selected_slides_retccl_cv.csv")

# =====================================================
# GENERAR ATTENTION HEATMAPS
# =====================================================
print("\n[7/7] 🎨 Generando attention heatmaps...")

heatmaps_generated = 0

for idx, row in df_selected.iterrows():
    fold_id = int(row['fold'])
    slide_name = row['slide']
    y_true = int(row['y_true'])
    y_pred = int(row['y_pred'])
    correct = row['correct']
    confidence = row['confidence']
    
    print(f"\n   [{idx+1}/{len(df_selected)}] Fold {fold_id} - {slide_name}")
    print(f"      True: {class_mapping[str(y_true)][:50]}...")
    print(f"      Pred: {class_mapping[str(y_pred)][:50]}...")
    print(f"      {'✅ CORRECTO' if correct else '❌ INCORRECTO'} (conf={confidence:.2%})")
    
    # Buscar archivo de attention en este fold
    if fold_id not in fold_attention_maps:
        print(f"      ⚠️  Fold {fold_id} no disponible")
        continue
    
    attention_map = fold_attention_maps[fold_id]
    
    if slide_name not in attention_map:
        print(f"      ⚠️  No se encontró archivo de attention")
        continue
    
    try:
        # Cargar attention scores
        att_file = attention_map[slide_name]
        data = np.load(att_file, allow_pickle=True)
        
        if 'arr_0' in data:
            attention_scores = data['arr_0']
        elif 'attention' in data:
            attention_scores = data['attention']
        else:
            print(f"      ⚠️  Formato desconocido. Keys: {list(data.keys())}")
            continue
        
        print(f"      ✅ Attention shape: {attention_scores.shape}")
        
        # Si es 1D, reshape a grid cuadrado
        if attention_scores.ndim == 1:
            n_tiles = len(attention_scores)
            grid_size = int(np.ceil(np.sqrt(n_tiles)))
            
            padded = np.full(grid_size * grid_size, np.nan)
            padded[:n_tiles] = attention_scores
            attention_scores = padded.reshape(grid_size, grid_size)
            
            print(f"      ℹ️  Reshaped to {attention_scores.shape}")
        
        # Buscar WSI para thumbnail
        slide_path = Path(SLIDES_ROOT) / f"{slide_name}.ndpi"
        
        has_thumbnail = False
        if slide_path.exists():
            try:
                wsi = sf.WSI(
                    str(slide_path),
                    tile_px=TILE_PX,
                    tile_um=TILE_UM,
                    verbose=False
                )
                
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
                
                # Thumbnail
                thumb = wsi.thumb(mpp=32)
                ax1.imshow(thumb)
                ax1.set_title('Whole Slide Image', fontsize=14, fontweight='bold')
                ax1.axis('off')
                
                ax = ax2
                has_thumbnail = True
                
            except Exception as e:
                print(f"      ⚠️  Error cargando WSI: {e}")
                fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        else:
            print(f"      ⚠️  WSI no encontrada: {slide_path}")
            fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        
        # Attention heatmap
        attention_masked = np.ma.masked_invalid(attention_scores)
        
        im = ax.imshow(
            attention_masked,
            cmap='jet',
            interpolation='bilinear',
            aspect='auto'
        )
        ax.set_title('Attention Heatmap', fontsize=14, fontweight='bold')
        ax.axis('off')
        
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Attention Score', fontsize=12)
        
        # Título
        status = "CORRECT" if correct else "INCORRECT"
        color = "green" if correct else "red"
        
        fig.suptitle(
            f'Fold {fold_id} - {slide_name}\n'
            f'True: {class_mapping[str(y_true)]}\n'
            f'Pred: {class_mapping[str(y_pred)]} ({confidence:.1%}) - {status}',
            fontsize=12,
            fontweight='bold',
            color=color
        )
        
        plt.tight_layout()
        
        # Guardar
        output_filename = f"fold{fold_id}_{slide_name}_class{y_true}_pred{y_pred}_{'correct' if correct else 'incorrect'}.png"
        output_path = OUTPUT_DIR / output_filename
        plt.savefig(output_path, dpi=200, bbox_inches='tight')
        plt.close()
        
        print(f"      ✅ Guardado: {output_filename}")
        heatmaps_generated += 1
        
    except Exception as e:
        print(f"      ❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        continue

# =====================================================
# ANÁLISIS DE ATTENTION SCORES
# =====================================================
print("\n[EXTRA] 📊 Analizando distribución de attention scores...")

all_attention_scores = []

for fold_id, attention_map in fold_attention_maps.items():
    print(f"      Fold {fold_id}: Analizando {len(attention_map)} archivos...")
    
    for att_file in attention_map.values():
        try:
            data = np.load(att_file, allow_pickle=True)
            
            if 'arr_0' in data:
                scores = data['arr_0']
            elif 'attention' in data:
                scores = data['attention']
            else:
                continue
                
            all_attention_scores.extend(scores.flatten())
        except:
            continue

if len(all_attention_scores) > 0:
    all_attention_scores = np.array(all_attention_scores)
    all_attention_scores = all_attention_scores[~np.isnan(all_attention_scores)]
    
    print(f"\n      📊 Estadísticas globales (n={len(all_attention_scores):,}):")
    print(f"         Mean:   {all_attention_scores.mean():.6f}")
    print(f"         Std:    {all_attention_scores.std():.6f}")
    print(f"         Min:    {all_attention_scores.min():.6f}")
    print(f"         Max:    {all_attention_scores.max():.6f}")
    print(f"         Median: {np.median(all_attention_scores):.6f}")
    
    # Histograma
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.hist(all_attention_scores, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax.set_xlabel('Attention Score', fontsize=13, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=13, fontweight='bold')
    ax.set_title('Distribution of Attention Scores - RetCCL CV (Validation Set)', 
                 fontsize=15, fontweight='bold', pad=15)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    textstr = f'Mean: {all_attention_scores.mean():.6f}\nStd: {all_attention_scores.std():.6f}\nMedian: {np.median(all_attention_scores):.6f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.75, 0.95, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'attention_distribution_retccl_cv.png', dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"      ✅ Guardado: attention_distribution_retccl_cv.png")

# =====================================================
# RESUMEN FINAL
# =====================================================
print("\n" + "=" * 80)
print("✅ GENERACIÓN DE ATTENTION HEATMAPS COMPLETADA - RETCCL CV")
print("=" * 80)

print(f"\n📁 Resultados: {OUTPUT_DIR}/")
print(f"\n📊 Archivos generados:")
print(f"   • selected_slides_retccl_cv.csv ({len(df_selected)} slides)")
print(f"   • {heatmaps_generated} heatmaps individuales")
print(f"   • attention_distribution_retccl_cv.png")

if heatmaps_generated < len(df_selected):
    print(f"\n⚠️  Solo {heatmaps_generated}/{len(df_selected)} heatmaps generados")
    print(f"   Algunas WSI pueden no estar disponibles en {SLIDES_ROOT}")

print(f"\n💡 Próximos pasos:")
print(f"   • Revisar heatmaps en: {OUTPUT_DIR}/")
print(f"   • Comparar attention entre folds")
print(f"   • Identificar patrones consistentes")

print("\n" + "=" * 80)