#!/usr/bin/env python3
"""
MEGA ANÁLISIS DE ATTENTION - RetCCL CV
=========================================
1. Análisis cuantitativo de patrones de attention
2. Extracción de top tiles característicos por diagnóstico
3. Comparación side-by-side RetCCL vs ResNet18

Fecha: Febrero 2025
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
from matplotlib.gridspec import GridSpec
import seaborn as sns
from scipy.stats import entropy
from sklearn.metrics import auc
import warnings
warnings.filterwarnings('ignore')

if __name__ == '__main__':
    # =====================================================
    # CONFIGURACIÓN
    # =====================================================
    PROJECT_PATH = "/home/mponcal/TFM/TFM_project"
    
    # Directorios de modelos
    RETCCL_DIR = "/home/mponcal/TFM/TFM_project/models/mil_retccl_cv_diagnosis_17classes"
    RESNET_DIR = "/home/mponcal/TFM/TFM_project/models/mil_diagnosis_17classes"
    
    SLIDES_ROOT = "/media/fragilro/6TB/downloaded_images_all"
    
    # Directorios de salida
    OUTPUT_BASE = Path(RETCCL_DIR) / "mega_analysis"
    OUTPUT_BASE.mkdir(exist_ok=True)
    
    OUTPUT_STATS = OUTPUT_BASE / "quantitative_analysis"
    OUTPUT_TILES = OUTPUT_BASE / "characteristic_tiles"
    OUTPUT_COMPARISON = OUTPUT_BASE / "retccl_vs_resnet18"
    
    OUTPUT_STATS.mkdir(exist_ok=True)
    OUTPUT_TILES.mkdir(exist_ok=True)
    OUTPUT_COMPARISON.mkdir(exist_ok=True)

    TILE_PX = 256
    TILE_UM = '10x'
    
    # Número de tiles característicos a extraer por diagnóstico
    N_TOP_TILES = 10
    
    # Número de slides para comparar ResNet vs RetCCL
    N_COMPARISON_SLIDES = 5

    print("=" * 80)
    print("🔬 MEGA ANÁLISIS DE ATTENTION - RetCCL CV")
    print("=" * 80)
    print(f"\n📁 Salida base: {OUTPUT_BASE}/")
    print(f"   • Análisis cuantitativo: {OUTPUT_STATS.name}/")
    print(f"   • Tiles característicos: {OUTPUT_TILES.name}/")
    print(f"   • Comparación modelos: {OUTPUT_COMPARISON.name}/")

    # =====================================================
    # CARGAR CLASS MAPPINGS
    # =====================================================
    print("\n[1/7] 📂 Cargando class mappings...")

    # RetCCL
    retccl_mapping_file = Path(RETCCL_DIR) / 'class_mapping_retccl.json'
    if not retccl_mapping_file.exists():
        retccl_mapping_file = Path(RETCCL_DIR) / 'class_mapping.json'
    with open(retccl_mapping_file, 'r') as f:
        class_mapping = json.load(f)
    
    # ResNet18
    resnet_mapping_file = Path(RESNET_DIR) / 'class_mapping.json'
    if resnet_mapping_file.exists():
        with open(resnet_mapping_file, 'r') as f:
            resnet_mapping = json.load(f)
        resnet18_available = True
    else:
        print("      ⚠️  ResNet18 class_mapping no encontrado - comparación deshabilitada")
        resnet18_available = False
        resnet_mapping = class_mapping

    print(f"      ✅ {len(class_mapping)} clases")

    # =====================================================
    # CARGAR PREDICCIONES
    # =====================================================
    print("\n[2/7] 📊 Cargando predicciones...")

    # RetCCL
    retccl_pred_file = Path(RETCCL_DIR) / "predictions_complete_cv_retccl.parquet"
    df_retccl = pd.read_parquet(retccl_pred_file)
    df_retccl_val = df_retccl[df_retccl['split'] == 'val'].copy()
    
    # Calcular clase predicha
    pred_cols = [col for col in df_retccl_val.columns if col.startswith('y_pred') and col != 'y_pred']
    if len(pred_cols) > 0:
        pred_cols_sorted = sorted(pred_cols, key=lambda x: int(x.replace('y_pred', '')))
        df_retccl_val['y_pred_class'] = df_retccl_val[pred_cols_sorted].values.argmax(axis=1)
        df_retccl_val['confidence'] = df_retccl_val[pred_cols_sorted].max(axis=1)
    
    df_retccl_val['correct'] = (df_retccl_val['y_true'] == df_retccl_val['y_pred_class']).astype(int)

    # ResNet18 (si existe)
    if resnet18_available:
        resnet_pred_file = Path(RESNET_DIR) / "predictions_complete.parquet"
        if resnet_pred_file.exists():
            df_resnet = pd.read_parquet(resnet_pred_file)
            df_resnet_val = df_resnet[df_resnet['split'] == 'val'].copy()
            
            pred_cols_r = [col for col in df_resnet_val.columns if col.startswith('y_pred') and col != 'y_pred']
            if len(pred_cols_r) > 0:
                pred_cols_r_sorted = sorted(pred_cols_r, key=lambda x: int(x.replace('y_pred', '')))
                df_resnet_val['y_pred_class'] = df_resnet_val[pred_cols_r_sorted].values.argmax(axis=1)
                df_resnet_val['confidence'] = df_resnet_val[pred_cols_r_sorted].max(axis=1)
            
            df_resnet_val['correct'] = (df_resnet_val['y_true'] == df_resnet_val['y_pred_class']).astype(int)
            print(f"      ✅ RetCCL: {len(df_retccl_val)} slides | ResNet18: {len(df_resnet_val)} slides")
        else:
            resnet18_available = False
            print(f"      ✅ RetCCL: {len(df_retccl_val)} slides | ResNet18: no disponible")
    else:
        print(f"      ✅ RetCCL: {len(df_retccl_val)} slides")

    # =====================================================
    # ANÁLISIS CUANTITATIVO DE ATTENTION
    # =====================================================
    print("\n[3/7] 📈 Análisis cuantitativo de attention...")

    # Seleccionar muestra representativa (10 slides por clase)
    analysis_slides = []
    for class_id in sorted(df_retccl_val['y_true'].unique()):
        class_slides = df_retccl_val[df_retccl_val['y_true'] == class_id].head(10)
        analysis_slides.append(class_slides)
    
    df_analysis = pd.concat(analysis_slides, ignore_index=True)
    
    print(f"      📊 Analizando {len(df_analysis)} slides...")

    # Métricas a calcular por cada slide
    attention_metrics = []

    for idx, row in df_analysis.iterrows():
        slide_name = row['slide']
        y_true = int(row['y_true'])
        fold_id = int(row['fold'])
        correct = bool(row['correct'])
        
        slide_path = Path(SLIDES_ROOT) / f"{slide_name}.ndpi"
        
        if not slide_path.exists():
            continue
        
        try:
            model_dir = Path(RETCCL_DIR) / f"fold_{fold_id}" / f"00000-fold{fold_id}_retccl"
            
            wsi = sf.WSI(str(slide_path), tile_px=TILE_PX, tile_um=TILE_UM, verbose=False)
            wsi.qc(qc.Otsu())
            
            # Generar attention
            y_pred_arr, y_att = predict_slide(str(model_dir), wsi, attention=True)
            
            # Rellenar masked values
            att_filled = y_att.filled(fill_value=0)
            att_flat = att_filled.flatten()
            
            # Calcular métricas
            metrics = {
                'slide': slide_name,
                'diagnosis': class_mapping[str(y_true)],
                'class_id': y_true,
                'correct': correct,
                'fold': fold_id,
                
                # Estadísticas básicas
                'att_mean': float(np.mean(att_flat)),
                'att_std': float(np.std(att_flat)),
                'att_max': float(np.max(att_flat)),
                'att_min': float(np.min(att_flat)),
                'att_median': float(np.median(att_flat)),
                
                # Distribución
                'att_q25': float(np.percentile(att_flat, 25)),
                'att_q75': float(np.percentile(att_flat, 75)),
                'att_iqr': float(np.percentile(att_flat, 75) - np.percentile(att_flat, 25)),
                
                # Entropía (medida de dispersión)
                'att_entropy': float(entropy(att_flat + 1e-10)),
                
                # Focalidad (% de attention en top 10% de tiles)
                'att_top10_pct': float(np.sum(att_flat > np.percentile(att_flat, 90)) / len(att_flat)),
                
                # Sparsity (% de tiles con attention casi nula)
                'att_sparse_pct': float(np.sum(att_flat < 0.01) / len(att_flat)),
                
                # Coefficient of variation
                'att_cv': float(np.std(att_flat) / (np.mean(att_flat) + 1e-10)),
                
                # Gini coefficient (medida de desigualdad)
                'att_gini': float(np.sum(np.abs(att_flat[:, None] - att_flat)) / (2 * len(att_flat) * np.sum(att_flat) + 1e-10))
            }
            
            attention_metrics.append(metrics)
            
            if (idx + 1) % 20 == 0:
                print(f"         ... {idx + 1}/{len(df_analysis)} procesados")
        
        except Exception as e:
            print(f"         ⚠️  Error en {slide_name}: {str(e)}")
            continue

    df_metrics = pd.DataFrame(attention_metrics)
    
    # Guardar métricas
    metrics_file = OUTPUT_STATS / "attention_metrics.csv"
    df_metrics.to_csv(metrics_file, index=False)
    print(f"      ✅ Métricas guardadas: {metrics_file.name}")

    # =====================================================
    # VISUALIZACIÓN DE ANÁLISIS CUANTITATIVO
    # =====================================================
    print("\n      📊 Generando visualizaciones...")

    # 1. Comparación correctas vs incorrectas
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Análisis de Attention: Correctas vs Incorrectas', fontsize=16, fontweight='bold')
    
    metrics_to_plot = [
        ('att_mean', 'Attention Media'),
        ('att_std', 'Desviación Estándar'),
        ('att_entropy', 'Entropía'),
        ('att_top10_pct', '% Attention en Top 10%'),
        ('att_sparse_pct', '% Tiles con Baja Attention'),
        ('att_gini', 'Coeficiente Gini')
    ]
    
    for idx, (metric, title) in enumerate(metrics_to_plot):
        ax = axes[idx // 3, idx % 3]
        
        correct_vals = df_metrics[df_metrics['correct'] == True][metric]
        incorrect_vals = df_metrics[df_metrics['correct'] == False][metric]
        
        ax.boxplot([correct_vals, incorrect_vals], labels=['Correctas', 'Incorrectas'])
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_STATS / "correct_vs_incorrect.png", dpi=200, bbox_inches='tight')
    plt.close()
    
    # 2. Comparación por clase (Top 5 clases)
    top_classes = df_metrics.groupby('diagnosis').size().nlargest(5).index
    df_top = df_metrics[df_metrics['diagnosis'].isin(top_classes)]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Patrones de Attention por Diagnóstico (Top 5)', fontsize=16, fontweight='bold')
    
    # Attention media por clase
    ax = axes[0, 0]
    df_top.boxplot(column='att_mean', by='diagnosis', ax=ax, rot=45)
    ax.set_title('Attention Media')
    ax.set_xlabel('')
    
    # Entropía por clase
    ax = axes[0, 1]
    df_top.boxplot(column='att_entropy', by='diagnosis', ax=ax, rot=45)
    ax.set_title('Entropía')
    ax.set_xlabel('')
    
    # Focalidad por clase
    ax = axes[1, 0]
    df_top.boxplot(column='att_top10_pct', by='diagnosis', ax=ax, rot=45)
    ax.set_title('Focalidad (% en Top 10%)')
    ax.set_xlabel('')
    
    # Gini por clase
    ax = axes[1, 1]
    df_top.boxplot(column='att_gini', by='diagnosis', ax=ax, rot=45)
    ax.set_title('Coeficiente Gini')
    ax.set_xlabel('')
    
    plt.suptitle('')  # Remove automatic title
    fig.suptitle('Patrones de Attention por Diagnóstico (Top 5)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_STATS / "attention_by_diagnosis.png", dpi=200, bbox_inches='tight')
    plt.close()
    
    # 3. Correlación entre métricas
    numeric_cols = ['att_mean', 'att_std', 'att_entropy', 'att_top10_pct', 'att_sparse_pct', 'att_gini']
    corr_matrix = df_metrics[numeric_cols].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
    ax.set_title('Correlación entre Métricas de Attention', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_STATS / "metrics_correlation.png", dpi=200, bbox_inches='tight')
    plt.close()

    print(f"      ✅ Visualizaciones guardadas en {OUTPUT_STATS.name}/")

    # =====================================================
    # EXTRACCIÓN DE TOP TILES CARACTERÍSTICOS
    # =====================================================
    print(f"\n[4/7] 🎯 Extrayendo top {N_TOP_TILES} tiles característicos por diagnóstico...")

    # Seleccionar slides con MÁXIMA confianza por clase (correctamente clasificados)
    best_slides_per_class = df_retccl_val[df_retccl_val['correct'] == 1].groupby('y_true').apply(
        lambda x: x.nlargest(1, 'confidence')
    ).reset_index(drop=True)

    print(f"      📊 Procesando {len(best_slides_per_class)} diagnósticos...")

    tiles_extracted = 0

    for idx, row in best_slides_per_class.iterrows():
        slide_name = row['slide']
        y_true = int(row['y_true'])
        fold_id = int(row['fold'])
        diagnosis = class_mapping[str(y_true)]
        
        print(f"\n      [{idx+1}/{len(best_slides_per_class)}] {diagnosis[:40]}...")
        
        slide_path = Path(SLIDES_ROOT) / f"{slide_name}.ndpi"
        
        if not slide_path.exists():
            print(f"         ⚠️  Slide no encontrada")
            continue
        
        try:
            model_dir = Path(RETCCL_DIR) / f"fold_{fold_id}" / f"00000-fold{fold_id}_retccl"
            
            wsi = sf.WSI(str(slide_path), tile_px=TILE_PX, tile_um=TILE_UM, verbose=False)
            wsi.qc(qc.Otsu())
            
            # Generar attention
            y_pred_arr, y_att = predict_slide(str(model_dir), wsi, attention=True)
            
            # Obtener coordenadas de tiles con attention
            att_filled = y_att.filled(fill_value=0)
            
            # Encontrar top N tiles por attention
            att_flat_idx = att_filled.flatten().argsort()[::-1][:N_TOP_TILES]
            
            # Convertir índices flat a coordenadas (i, j)
            top_coords = []
            for flat_idx in att_flat_idx:
                i = flat_idx // att_filled.shape[1]
                j = flat_idx % att_filled.shape[1]
                att_score = att_filled[i, j]
                top_coords.append((i, j, att_score))
            
            # Extraer tiles
            class_output_dir = OUTPUT_TILES / diagnosis.replace('/', '_').replace(' ', '_')
            class_output_dir.mkdir(exist_ok=True)
            
            for rank, (i, j, att_score) in enumerate(top_coords, 1):
                # Obtener tile real de la WSI
                # Convertir coordenadas de grid a coordenadas de píxeles
                x_px = j * TILE_PX
                y_px = i * TILE_PX
                
                # Extraer tile
                tile = wsi.slide.read_region((x_px, y_px), 0, (TILE_PX, TILE_PX))
                tile_rgb = np.array(tile.convert('RGB'))
                
                # Guardar tile
                tile_filename = f"rank{rank:02d}_att{att_score:.4f}_coord{i}x{j}.png"
                tile_path = class_output_dir / tile_filename
                
                plt.figure(figsize=(4, 4))
                plt.imshow(tile_rgb)
                plt.axis('off')
                plt.title(f"Rank {rank} | Att: {att_score:.4f}", fontsize=10)
                plt.tight_layout()
                plt.savefig(tile_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
                plt.close()
            
            print(f"         ✅ {len(top_coords)} tiles extraídos → {class_output_dir.name}/")
            tiles_extracted += len(top_coords)
        
        except Exception as e:
            print(f"         ❌ Error: {str(e)}")
            continue

    print(f"\n      ✅ Total: {tiles_extracted} tiles extraídos en {OUTPUT_TILES.name}/")

    # =====================================================
    # COMPARACIÓN RETCCL vs RESNET18
    # =====================================================
    if resnet18_available and 'df_resnet_val' in locals():
        print(f"\n[5/7] 🔬 Comparando RetCCL vs ResNet18 ({N_COMPARISON_SLIDES} slides)...")

        # Encontrar slides comunes en ambos modelos
        common_slides = set(df_retccl_val['slide']) & set(df_resnet_val['slide'])
        
        # Seleccionar slides interesantes: algunos correctos, algunos incorrectos
        comparison_slides = []
        
        # 3 correctos en ambos
        both_correct = df_retccl_val[
            (df_retccl_val['slide'].isin(common_slides)) &
            (df_retccl_val['correct'] == 1)
        ].head(3)
        
        # 2 incorrectos en al menos uno
        either_incorrect = df_retccl_val[
            (df_retccl_val['slide'].isin(common_slides)) &
            (df_retccl_val['correct'] == 0)
        ].head(2)
        
        comparison_slides = pd.concat([both_correct, either_incorrect]).head(N_COMPARISON_SLIDES)
        
        print(f"      📊 Comparando {len(comparison_slides)} slides comunes...")

        # Colormap
        colors = ['#08519c', '#3182bd', '#6baed6', '#9ecae1', '#c6dbef', 
                  '#ffffff',
                  '#fee5d9', '#fcae91', '#fb6a4a', '#de2d26', '#a50f15']
        cmap = LinearSegmentedColormap.from_list('attention', colors, N=256)

        for idx, row in comparison_slides.iterrows():
            slide_name = row['slide']
            y_true = int(row['y_true'])
            fold_id_retccl = int(row['fold'])
            
            # Info ResNet
            resnet_row = df_resnet_val[df_resnet_val['slide'] == slide_name].iloc[0]
            y_pred_resnet = int(resnet_row['y_pred_class'])
            conf_resnet = float(resnet_row['confidence'])
            correct_resnet = bool(resnet_row['correct'])
            
            # Info RetCCL
            y_pred_retccl = int(row['y_pred_class'])
            conf_retccl = float(row['confidence'])
            correct_retccl = bool(row['correct'])
            
            print(f"\n      [{idx+1}/{len(comparison_slides)}] {slide_name}")
            print(f"         True: {class_mapping[str(y_true)][:40]}...")
            print(f"         RetCCL: {'✅' if correct_retccl else '❌'} ({conf_retccl:.1%}) | ResNet: {'✅' if correct_resnet else '❌'} ({conf_resnet:.1%})")
            
            slide_path = Path(SLIDES_ROOT) / f"{slide_name}.ndpi"
            
            if not slide_path.exists():
                print(f"         ⚠️  Slide no encontrada")
                continue
            
            try:
                # Cargar WSI
                wsi = sf.WSI(str(slide_path), tile_px=TILE_PX, tile_um=TILE_UM, verbose=False)
                wsi.qc(qc.Otsu())
                
                # Generar attention RetCCL
                model_dir_retccl = Path(RETCCL_DIR) / f"fold_{fold_id_retccl}" / f"00000-fold{fold_id_retccl}_retccl"
                y_pred_arr_r, y_att_r = predict_slide(str(model_dir_retccl), wsi, attention=True)
                
                # Generar attention ResNet18
                resnet_models = sorted(Path(RESNET_DIR).glob("*-attention_mil-*"))
                if len(resnet_models) == 0:
                    print(f"         ⚠️  Modelo ResNet18 no encontrado")
                    continue
                model_dir_resnet = resnet_models[-1]
                y_pred_arr_res, y_att_res = predict_slide(str(model_dir_resnet), wsi, attention=True)
                
                # Obtener thumbnail
                thumb = wsi.thumb(mpp=4)
                thumb_array = np.array(thumb)
                if thumb_array.shape[2] == 4:
                    thumb_array = thumb_array[:, :, :3]
                
                h_thumb, w_thumb = thumb_array.shape[:2]
                
                # Procesar attention RetCCL
                att_r_filled = y_att_r.filled(fill_value=0)
                att_r_resized = cv2.resize(att_r_filled.astype(np.float32), (w_thumb, h_thumb), interpolation=cv2.INTER_CUBIC)
                att_r_resized = cv2.GaussianBlur(att_r_resized, (51, 51), 0)
                att_r_norm = (att_r_resized - att_r_resized.min()) / (att_r_resized.max() - att_r_resized.min() + 1e-10)
                
                # Procesar attention ResNet18
                att_res_filled = y_att_res.filled(fill_value=0)
                att_res_resized = cv2.resize(att_res_filled.astype(np.float32), (w_thumb, h_thumb), interpolation=cv2.INTER_CUBIC)
                att_res_resized = cv2.GaussianBlur(att_res_resized, (51, 51), 0)
                att_res_norm = (att_res_resized - att_res_resized.min()) / (att_res_resized.max() - att_res_resized.min() + 1e-10)
                
                # Crear overlays
                att_r_colored = cmap(att_r_norm)
                att_r_rgb = (att_r_colored[:, :, :3] * 255).astype(np.uint8)
                mask_r = (att_r_norm > 0.01).astype(np.float32)
                mask_r = np.stack([mask_r]*3, axis=-1)
                overlay_r = (thumb_array * (1 - 0.5 * mask_r) + att_r_rgb * 0.5 * mask_r).astype(np.uint8)
                
                att_res_colored = cmap(att_res_norm)
                att_res_rgb = (att_res_colored[:, :, :3] * 255).astype(np.uint8)
                mask_res = (att_res_norm > 0.01).astype(np.float32)
                mask_res = np.stack([mask_res]*3, axis=-1)
                overlay_res = (thumb_array * (1 - 0.5 * mask_res) + att_res_rgb * 0.5 * mask_res).astype(np.uint8)
                
                # Crear figura comparativa
                fig = plt.figure(figsize=(20, 7))
                gs = GridSpec(1, 3, figure=fig, wspace=0.02)
                
                # Original
                ax1 = fig.add_subplot(gs[0, 0])
                ax1.imshow(thumb_array)
                ax1.set_title('Original WSI', fontsize=12, fontweight='bold')
                ax1.axis('off')
                
                # RetCCL
                ax2 = fig.add_subplot(gs[0, 1])
                ax2.imshow(overlay_r)
                status_r = "✅ CORRECT" if correct_retccl else "❌ INCORRECT"
                color_r = "green" if correct_retccl else "red"
                ax2.set_title(f'RetCCL: {class_mapping[str(y_pred_retccl)][:30]}\n{status_r} ({conf_retccl:.1%})', 
                             fontsize=12, fontweight='bold', color=color_r)
                ax2.axis('off')
                
                # ResNet18
                ax3 = fig.add_subplot(gs[0, 2])
                ax3.imshow(overlay_res)
                status_res = "✅ CORRECT" if correct_resnet else "❌ INCORRECT"
                color_res = "green" if correct_resnet else "red"
                ax3.set_title(f'ResNet18: {resnet_mapping[str(y_pred_resnet)][:30]}\n{status_res} ({conf_resnet:.1%})', 
                             fontsize=12, fontweight='bold', color=color_res)
                ax3.axis('off')
                
                # Título general
                fig.suptitle(f'{slide_name}\nTrue: {class_mapping[str(y_true)]}', 
                            fontsize=14, fontweight='bold', y=0.98)
                
                plt.tight_layout()
                
                # Guardar
                comparison_filename = f"{slide_name}_comparison.png"
                plt.savefig(OUTPUT_COMPARISON / comparison_filename, dpi=200, bbox_inches='tight')
                plt.close()
                
                print(f"         ✅ Comparación guardada: {comparison_filename}")
            
            except Exception as e:
                print(f"         ❌ Error: {str(e)}")
                import traceback
                traceback.print_exc()
                continue

        print(f"\n      ✅ Comparaciones guardadas en {OUTPUT_COMPARISON.name}/")
    else:
        print("\n[5/7] ⚠️  Comparación ResNet18 vs RetCCL omitida (ResNet18 no disponible)")

    # =====================================================
    # RESUMEN ESTADÍSTICO
    # =====================================================
    print("\n[6/7] 📊 Generando resumen estadístico...")

    summary = {
        'total_slides_analyzed': len(df_metrics),
        'total_tiles_extracted': tiles_extracted,
        'classes_analyzed': len(df_metrics['diagnosis'].unique()),
        
        'mean_attention_correct': float(df_metrics[df_metrics['correct'] == True]['att_mean'].mean()),
        'mean_attention_incorrect': float(df_metrics[df_metrics['correct'] == False]['att_mean'].mean()),
        
        'mean_entropy_correct': float(df_metrics[df_metrics['correct'] == True]['att_entropy'].mean()),
        'mean_entropy_incorrect': float(df_metrics[df_metrics['correct'] == False]['att_entropy'].mean()),
        
        'mean_focality_correct': float(df_metrics[df_metrics['correct'] == True]['att_top10_pct'].mean()),
        'mean_focality_incorrect': float(df_metrics[df_metrics['correct'] == False]['att_top10_pct'].mean()),
    }
    
    summary_file = OUTPUT_BASE / "summary_statistics.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"      ✅ Resumen guardado: {summary_file.name}")

    # =====================================================
    # REPORTE FINAL
    # =====================================================
    print("\n[7/7] 📝 Generando reporte final...")

    report_lines = [
        "=" * 80,
        "REPORTE DE ANÁLISIS DE ATTENTION - RetCCL CV",
        "=" * 80,
        "",
        "📊 ANÁLISIS CUANTITATIVO",
        "-" * 80,
        f"Slides analizados: {len(df_metrics)}",
        f"Clases analizadas: {len(df_metrics['diagnosis'].unique())}",
        "",
        "Attention Media:",
        f"  • Correctas:   {summary['mean_attention_correct']:.6f}",
        f"  • Incorrectas: {summary['mean_attention_incorrect']:.6f}",
        "",
        "Entropía (dispersión):",
        f"  • Correctas:   {summary['mean_entropy_correct']:.4f}",
        f"  • Incorrectas: {summary['mean_entropy_incorrect']:.4f}",
        "",
        "Focalidad (% en top 10%):",
        f"  • Correctas:   {summary['mean_focality_correct']:.2%}",
        f"  • Incorrectas: {summary['mean_focality_incorrect']:.2%}",
        "",
        "🎯 TILES CARACTERÍSTICOS",
        "-" * 80,
        f"Total de tiles extraídos: {tiles_extracted}",
        f"Tiles por diagnóstico: {N_TOP_TILES}",
        f"Diagnósticos procesados: {len(best_slides_per_class)}",
        "",
        "📁 ARCHIVOS GENERADOS",
        "-" * 80,
        f"1. Análisis cuantitativo:",
        f"   {OUTPUT_STATS.relative_to(Path(RETCCL_DIR))}/",
        f"     • attention_metrics.csv",
        f"     • correct_vs_incorrect.png",
        f"     • attention_by_diagnosis.png",
        f"     • metrics_correlation.png",
        "",
        f"2. Tiles característicos:",
        f"   {OUTPUT_TILES.relative_to(Path(RETCCL_DIR))}/",
        f"     • [diagnosis_name]/rank01_att*.png",
        "",
    ]
    
    if resnet18_available and 'df_resnet_val' in locals():
        report_lines.extend([
            f"3. Comparación RetCCL vs ResNet18:",
            f"   {OUTPUT_COMPARISON.relative_to(Path(RETCCL_DIR))}/",
            f"     • [slide_name]_comparison.png",
            "",
        ])
    
    report_lines.extend([
        "=" * 80,
        "✅ ANÁLISIS COMPLETADO",
        "=" * 80,
    ])
    
    report_text = "\n".join(report_lines)
    
    report_file = OUTPUT_BASE / "ANALYSIS_REPORT.txt"
    with open(report_file, 'w') as f:
        f.write(report_text)
    
    print(report_text)
    print(f"\n📝 Reporte completo guardado: {report_file}")
    print("=" * 80)