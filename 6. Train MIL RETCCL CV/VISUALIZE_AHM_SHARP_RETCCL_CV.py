#!/usr/bin/env python3
"""
Generar attention overlays suaves para RetCCL CV - SINGLE BLUR (como ResNet18)
Selecciona top 3 correctos + 2 incorrectos por fold (25 slides totales)
VERSIÓN FINAL - Con nombre de archivo correcto
"""

import slideflow as sf
from slideflow.mil import predict_slide
from slideflow.slide import qc
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import json
import cv2
from matplotlib.colors import LinearSegmentedColormap

if __name__ == '__main__':
    # =====================================================
    # CONFIGURACIÓN
    # =====================================================
    PROJECT_PATH = "/home/mponcal/TFM/TFM_project"
    MIL_OUTDIR = "/home/mponcal/TFM/TFM_project/models/mil_retccl_cv_diagnosis_17classes"
    SLIDES_ROOT = "/media/fragilro/6TB/downloaded_images_all"
    OUTPUT_DIR = Path(MIL_OUTDIR) / "attention_overlays_smooth_retccl_cv_single_blur"
    OUTPUT_DIR.mkdir(exist_ok=True)

    TILE_PX = 256
    TILE_UM = '10x'
    N_TOP_CORRECT = 3
    N_TOP_INCORRECT = 2

    print("=" * 80)
    print("🎨 GENERANDO ATTENTION OVERLAYS - RETCCL CV (SINGLE BLUR)")
    print("=" * 80)

    # =====================================================
    # CARGAR CLASS MAPPING
    # =====================================================
    print("\n[1/4] 📂 Cargando class mapping...")

    # CAMBIO: Usar el nombre correcto del archivo
    mapping_file = Path(MIL_OUTDIR) / 'class_mapping_retccl.json'
    
    if not mapping_file.exists():
        print(f"      ⚠️  Archivo no encontrado: {mapping_file}")
        print(f"      Buscando alternativas...")
        # Buscar class_mapping.json como alternativa
        alt_mapping = Path(MIL_OUTDIR) / 'class_mapping.json'
        if alt_mapping.exists():
            mapping_file = alt_mapping
            print(f"      ✅ Usando: {mapping_file}")
        else:
            raise FileNotFoundError(f"No se encontró class_mapping_retccl.json ni class_mapping.json en {MIL_OUTDIR}")
    
    with open(mapping_file, 'r') as f:
        class_mapping = json.load(f)

    print(f"      ✅ {len(class_mapping)} clases cargadas")

    # =====================================================
    # CARGAR PREDICCIONES
    # =====================================================
    print("\n[2/4] 📊 Cargando predicciones...")

    predictions_file = Path(MIL_OUTDIR) / "predictions_complete_cv_retccl.parquet"
    df_all = pd.read_parquet(predictions_file)
    df_val = df_all[df_all['split'] == 'val'].copy()

    # Calcular clase predicha y confidence
    # Filtrar SOLO columnas con números (y_pred0, y_pred1, ..., no 'y_pred' solo)
    pred_cols = [col for col in df_val.columns if col.startswith('y_pred') and col != 'y_pred']
    
    if len(pred_cols) > 0:
        # Ordenar por número de clase
        pred_cols_sorted = sorted(pred_cols, key=lambda x: int(x.replace('y_pred', '')))
        df_val['y_pred_class'] = df_val[pred_cols_sorted].values.argmax(axis=1)
        df_val['confidence'] = df_val[pred_cols_sorted].max(axis=1)
    else:
        # Fallback si no hay columnas y_pred0, y_pred1, etc.
        if 'y_pred' in df_val.columns:
            df_val['y_pred_class'] = df_val['y_pred']
            df_val['confidence'] = 1.0
        else:
            raise ValueError("No se encontraron columnas de predicción (y_pred0, y_pred1, ... ni y_pred)")

    df_val['correct'] = (df_val['y_true'] == df_val['y_pred_class']).astype(int)

    print(f"      ✅ {len(df_val)} slides en validation")

    # =====================================================
    # SELECCIONAR SLIDES POR FOLD
    # =====================================================
    print("\n[3/4] 🎯 Seleccionando slides por fold...")

    selected_slides = []

    for fold_id in sorted(df_val['fold'].unique()):
        df_fold = df_val[df_val['fold'] == fold_id]
        
        df_correct = df_fold[df_fold['correct'] == 1].copy()
        df_incorrect = df_fold[df_fold['correct'] == 0].copy()
        
        top_correct = df_correct.sort_values('confidence', ascending=False).head(N_TOP_CORRECT)
        top_incorrect = df_incorrect.head(N_TOP_INCORRECT)
        
        selected_slides.append(top_correct)
        selected_slides.append(top_incorrect)
        
        print(f"      Fold {fold_id}: {len(top_correct)} correctos + {len(top_incorrect)} incorrectos")

    df_selected = pd.concat(selected_slides, ignore_index=True)
    print(f"\n      ✅ Total: {len(df_selected)} slides seleccionados")

    # =====================================================
    # GENERAR OVERLAYS
    # =====================================================
    print("\n[4/4] 🎨 Generando overlays...")

    # Colormap azul->blanco->rojo (IGUAL QUE RESNET18)
    colors = ['#08519c', '#3182bd', '#6baed6', '#9ecae1', '#c6dbef', 
              '#ffffff',
              '#fee5d9', '#fcae91', '#fb6a4a', '#de2d26', '#a50f15']
    cmap = LinearSegmentedColormap.from_list('attention', colors, N=256)

    overlays_generated = 0

    for idx, row in df_selected.iterrows():
        slide_name = row['slide']
        y_true = int(row['y_true'])
        y_pred = int(row['y_pred_class'])
        correct = bool(row['correct'])
        confidence = float(row['confidence'])
        fold_id = int(row['fold'])
        
        print(f"\n   [{overlays_generated+1}/{len(df_selected)}] Fold {fold_id} - {slide_name}")
        print(f"      True: {class_mapping[str(y_true)][:50]}...")
        print(f"      Pred: {class_mapping[str(y_pred)][:50]}...")
        print(f"      {'✅ CORRECTO' if correct else '❌ INCORRECTO'} (conf={confidence:.2%})")
        
        slide_path = Path(SLIDES_ROOT) / f"{slide_name}.ndpi"
        
        if not slide_path.exists():
            print(f"      ⚠️  Slide no encontrada")
            continue
        
        try:
            # Determinar qué modelo usar para este fold
            model_dir = Path(MIL_OUTDIR) / f"fold_{fold_id}" / f"00000-fold{fold_id}_retccl"
            
            if not model_dir.exists():
                print(f"      ⚠️  Modelo fold {fold_id} no encontrado")
                continue
            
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
            
            # Redimensionar con interpolación BICUBICA
            att_resized = cv2.resize(
                att_filled.astype(np.float32),
                (w_thumb, h_thumb),
                interpolation=cv2.INTER_CUBIC
            )
            
            # ===================================================
            # SINGLE BLUR (IGUAL QUE RESNET18) - ÚNICO CAMBIO
            # ===================================================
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
            
            # ===================================================
            # SIN SEGUNDO BLUR EN LA MÁSCARA (DIFERENCIA CLAVE)
            # ===================================================
            # mask = cv2.GaussianBlur(mask, (31, 31), 0)  # ← ELIMINADO
            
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
            
            ax.set_title(
                f'{slide_name}\n'
                f'True: {class_mapping[str(y_true)]}\n'
                f'Pred: {class_mapping[str(y_pred)]} ({confidence:.1%}) - {status}',
                fontsize=14,
                fontweight='bold',
                color=color,
                pad=20
            )
            
            plt.tight_layout()
            
            # Guardar con prefijo de fold
            output_filename = f"fold{fold_id}_{slide_name}_{'correct' if correct else 'incorrect'}.png"
            plt.savefig(OUTPUT_DIR / output_filename, dpi=200, bbox_inches='tight')
            plt.close()
            
            print(f"      ✅ Guardado: {output_filename}")
            overlays_generated += 1
            
        except Exception as e:
            print(f"      ❌ Error: {str(e)}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 80)
    print("✅ OVERLAYS GENERADOS - RETCCL CV")
    print("=" * 80)
    print(f"\n📁 Resultados: {OUTPUT_DIR}/")
    print(f"📊 {overlays_generated}/{len(df_selected)} overlays generados")
    print("\n💡 Próximos pasos:")
    print(f"   • Revisar overlays en: {OUTPUT_DIR}/")
    print("   • Comparar attention entre folds")
    print("   • Identificar regiones consistentemente relevantes")
    print("\n" + "=" * 80)