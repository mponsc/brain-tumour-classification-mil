import slideflow as sf
from slideflow.mil import predict_slide
from slideflow.slide import qc
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import json
import cv2
from scipy.ndimage import zoom
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')

# =====================================================
# CONFIGURACIÓN
# =====================================================
PROJECT_PATH = "/home/mponcal/TFM/TFM_project"
MIL_OUTDIR = "/home/mponcal/TFM/TFM_project/models/mil_retccl_cv_diagnosis_17classes"
SLIDES_ROOT = "/media/fragilro/6TB/downloaded_images_all"

# Seleccionar fold específico o 'all' para todos
SELECTED_FOLD = 'all'  # Cambiar a 0, 1, 2, 3, 4 para fold específico

OUTPUT_DIR = Path(MIL_OUTDIR) / "attention_overlays_smooth_retccl_cv"

TILE_PX = 256
TILE_UM = '10x'

# Número de slides a procesar (top correctos + incorrectos por fold)
N_TOP_CORRECT = 3
N_TOP_INCORRECT = 2

# =====================================================
# MAIN EXECUTION (PROTECCIÓN MULTIPROCESSING)
# =====================================================
if __name__ == '__main__':
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    print("=" * 80)
    print("🎨 GENERANDO ATTENTION OVERLAYS SUAVES - RETCCL CV")
    print("=" * 80)
    
    # =====================================================
    # CARGAR CLASS MAPPING
    # =====================================================
    print("\n[1/5] 📂 Cargando class mapping...")
    
    mapping_file = Path(MIL_OUTDIR) / 'class_mapping_retccl.json'
    with open(mapping_file, 'r') as f:
        class_mapping = json.load(f)
    
    print(f"      ✅ {len(class_mapping)} clases cargadas")
    
    # =====================================================
    # DETERMINAR FOLDS A PROCESAR
    # =====================================================
    print(f"\n[2/5] 🔍 Determinando folds a procesar...")
    
    if SELECTED_FOLD == 'all':
        folds_to_process = [0, 1, 2, 3, 4]
        print(f"      ✅ Procesando TODOS los folds: {folds_to_process}")
    else:
        folds_to_process = [int(SELECTED_FOLD)]
        print(f"      ✅ Procesando solo fold {SELECTED_FOLD}")
    
    # =====================================================
    # CARGAR MODELOS POR FOLD
    # =====================================================
    print("\n[3/5] 🧠 Cargando modelos por fold...")
    
    fold_model_dirs = {}
    
    for fold_id in folds_to_process:
        fold_dir = Path(MIL_OUTDIR) / f"fold_{fold_id}"
        
        model_subdirs = sorted(fold_dir.glob("*-fold*_retccl"))
        
        if len(model_subdirs) == 0:
            print(f"      ⚠️  Fold {fold_id}: No se encontró directorio de modelo")
            continue
        
        model_dir = model_subdirs[0]
        fold_model_dirs[fold_id] = model_dir
        
        print(f"      ✅ Fold {fold_id}: {model_dir.name}")
    
    if len(fold_model_dirs) == 0:
        raise RuntimeError("❌ No se encontraron modelos en ningún fold")
    
    # =====================================================
    # SELECCIONAR SLIDES
    # =====================================================
    print("\n[4/5] 🎯 Seleccionando slides...")
    
    predictions_file = Path(MIL_OUTDIR) / "predictions_complete_cv_retccl.parquet"
    df_all = pd.read_parquet(predictions_file)
    df_val = df_all[df_all['split'] == 'val'].copy()
    
    pred_cols = [col for col in df_val.columns if col.startswith('y_pred') and col != 'y_pred']
    
    if len(pred_cols) > 0:
        df_val['y_pred_class'] = df_val[pred_cols].values.argmax(axis=1)
    elif 'y_pred' in df_val.columns:
        df_val['y_pred_class'] = df_val['y_pred'].astype(int)
    else:
        raise ValueError("No se encontró columna de predicciones")
    
    df_val['correct'] = (df_val['y_true'] == df_val['y_pred_class']).astype(int)
    
    # Calcular confidence: probabilidad de la clase predicha
    if len(pred_cols) > 0:
        df_val['confidence'] = df_val[pred_cols].max(axis=1)
    else:
        # Si no hay probabilidades, usar 1.0 como confianza default
        df_val['confidence'] = 1.0
    
    # Seleccionar top slides por fold
    selected_slides = []
    
    for fold_id in folds_to_process:
        df_fold = df_val[df_val['fold'] == fold_id].copy()
        
        # Top correctos
        df_correct = df_fold[df_fold['correct'] == 1].copy()
        if len(df_correct) > 0:
            df_correct = df_correct.sort_values('confidence', ascending=False)
            selected_slides.extend(df_correct.head(N_TOP_CORRECT).to_dict('records'))
        
        # Top incorrectos
        df_incorrect = df_fold[df_fold['correct'] == 0].copy()
        if len(df_incorrect) > 0:
            df_incorrect = df_incorrect.sort_values('confidence', ascending=False)
            selected_slides.extend(df_incorrect.head(N_TOP_INCORRECT).to_dict('records'))
    
    print(f"      ✅ {len(selected_slides)} slides seleccionados")
    print(f"         Correctos: {sum(1 for s in selected_slides if s['correct'] == 1)}")
    print(f"         Incorrectos: {sum(1 for s in selected_slides if s['correct'] == 0)}")
    
    fold_counts = {}
    for slide in selected_slides:
        fold_id = slide['fold']
        fold_counts[fold_id] = fold_counts.get(fold_id, 0) + 1
    
    print(f"\n      📊 Distribución por fold:")
    for fold_id in sorted(fold_counts.keys()):
        print(f"         Fold {fold_id}: {fold_counts[fold_id]} slides")
    
    # =====================================================
    # CREAR COLORMAP PERSONALIZADO
    # =====================================================
    colors = ['#2166ac', '#4393c3', '#92c5de', '#d1e5f0', '#f7f7f7', '#fddbc7', '#f4a582', '#d6604d', '#b2182b']
    n_bins = 256
    cmap = LinearSegmentedColormap.from_list('custom_diverging', colors, N=n_bins)
    
    # =====================================================
    # GENERAR OVERLAYS
    # =====================================================
    print("\n[5/5] 🎨 Generando overlays suaves...")
    
    generated_count = 0
    
    for idx, slide_info in enumerate(selected_slides, 1):
        slide_id = slide_info['slide']
        fold_id = slide_info['fold']
        true_class = slide_info['y_true']
        pred_class = slide_info['y_pred_class']
        confidence = slide_info['confidence']
        correct = slide_info['correct'] == 1
        
        true_name = class_mapping[str(true_class)]
        pred_name = class_mapping[str(pred_class)]
        
        print(f"\n   [{idx}/{len(selected_slides)}] Fold {fold_id} - {slide_id}")
        print(f"      True: {true_name}...")
        print(f"      Pred: {pred_name}...")
        print(f"      {'✅ CORRECTO' if correct else '❌ INCORRECTO'} (conf={confidence*100:.2f}%)")
        
        # Buscar WSI
        slide_path = Path(SLIDES_ROOT) / f"{slide_id}.ndpi"
        if not slide_path.exists():
            print(f"      ⚠️  WSI no encontrada: {slide_path}")
            continue
        
        if fold_id not in fold_model_dirs:
            print(f"      ⚠️  No hay modelo para fold {fold_id}")
            continue
        
        model_dir = fold_model_dirs[fold_id]
        
        try:
            # Cargar WSI
            wsi = sf.WSI(str(slide_path), tile_px=TILE_PX, tile_um=TILE_UM, verbose=False)
            wsi.qc(qc.Otsu())
            
            # Generar predicción y attention
            y_pred_arr, y_att = predict_slide(str(model_dir), wsi, attention=True)
            
            print(f"      ✅ Attention shape: {y_att.shape}")
            
            # Obtener thumbnail
            thumb = wsi.thumb(mpp=4)
            thumb_array = np.array(thumb)
            if thumb_array.shape[2] == 4:
                thumb_array = thumb_array[:, :, :3]
            
            h_thumb, w_thumb = thumb_array.shape[:2]
            
            # Rellenar masked values con 0
            att_filled = y_att.filled(fill_value=0)
            
            # Calcular factor de zoom
            zoom_y = h_thumb / att_filled.shape[0]
            zoom_x = w_thumb / att_filled.shape[1]
            
            print(f"      ℹ️  Zoom: {zoom_y:.2f}x, {zoom_x:.2f}x")
            
            # Redimensionar con interpolación BICUBICA (más suave)
            att_resized = cv2.resize(
                att_filled.astype(np.float32),
                (w_thumb, h_thumb),
                interpolation=cv2.INTER_CUBIC  # BICUBIC para suavidad
            )
            
            # Aplicar Gaussian blur adicional para suavizar más
            att_resized = cv2.GaussianBlur(att_resized, (51, 51), 0)
            
            # Normalizar
            if att_resized.max() > att_resized.min():
                att_norm = (att_resized - att_resized.min()) / (att_resized.max() - att_resized.min())
            else:
                att_norm = np.zeros_like(att_resized)
            
            # Aplicar colormap
            att_colored = cmap(att_norm)
            att_rgb = (att_colored[:, :, :3] * 255).astype(np.uint8)
            
            # Crear máscara (solo donde hay atención > threshold)
            threshold = 0.01
            mask = (att_norm > threshold).astype(np.float32)
            
            # Suavizar bordes de la máscara
            mask = cv2.GaussianBlur(mask, (31, 31), 0)
            mask = np.stack([mask]*3, axis=-1)
            
            # Superponer con transparencia
            alpha = 0.5
            overlay = (thumb_array * (1 - alpha * mask) + att_rgb * alpha * mask).astype(np.uint8)
            
            # Crear figura
            fig, ax = plt.subplots(figsize=(16, 16))
            ax.imshow(overlay)
            ax.axis('off')
            
            # Título
            status = "CORRECT" if correct else "INCORRECT"
            color = "green" if correct else "red"
            
            title = f"{slide_id}\nTrue: {true_name[:50]}\nPred: {pred_name[:50]} ({confidence*100:.1f}%) - {status}"
            ax.set_title(title, fontsize=14, color=color, pad=20)
            
            # Guardar
            suffix = "correct" if correct else "incorrect"
            output_filename = f"fold{fold_id}_{slide_id}_{suffix}.png"
            output_path = OUTPUT_DIR / output_filename
            
            plt.tight_layout()
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"      ✅ Guardado: {output_filename}")
            generated_count += 1
            
        except Exception as e:
            print(f"      ❌ Error: {str(e)}")
            continue
    
    # =====================================================
    # RESUMEN FINAL
    # =====================================================
    print("\n" + "=" * 80)
    print("✅ OVERLAYS GENERADOS - RETCCL CV")
    print("=" * 80)
    print(f"\n📁 Resultados: {OUTPUT_DIR}/")
    print(f"📊 {generated_count}/{len(selected_slides)} overlays generados")
    
    if generated_count < len(selected_slides):
        print(f"\n⚠️  Algunos overlays no pudieron generarse")
        print(f"   Verifica que las WSI estén disponibles en {SLIDES_ROOT}")
    
    print("\n💡 Próximos pasos:")
    print(f"   • Revisar overlays en: {OUTPUT_DIR}/")
    print(f"   • Comparar attention entre folds")
    print(f"   • Identificar regiones consistentemente relevantes")
    print("\n" + "=" * 80)