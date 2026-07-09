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

# =====================================================
# CONFIGURACIÓN
# =====================================================
PROJECT_PATH = "/home/mponcal/TFM/TFM_project"
MIL_OUTDIR = "/home/mponcal/TFM/TFM_project/models/mil_diagnosis_17classes"
SLIDES_ROOT = "/media/fragilro/6TB/downloaded_images_all"
OUTPUT_DIR = Path(MIL_OUTDIR) / "attention_overlays_smooth"
OUTPUT_DIR.mkdir(exist_ok=True)

TILE_PX = 256
TILE_UM = '10x'

print("=" * 80)
print("🎨 GENERANDO ATTENTION OVERLAYS SUAVES")
print("=" * 80)

# =====================================================
# CARGAR MODELO
# =====================================================
print("\n[1/3] 📂 Cargando modelo...")

model_dirs = sorted(Path(MIL_OUTDIR).glob("*-attention_mil-*"))
model_dir = model_dirs[-1]

mapping_file = Path(MIL_OUTDIR) / 'class_mapping.json'
with open(mapping_file, 'r') as f:
    class_mapping = json.load(f)

print(f"      ✅ Modelo: {model_dir.name}")

# =====================================================
# SELECCIONAR SLIDES
# =====================================================
print("\n[2/3] 🎯 Seleccionando slides...")

predictions_file = model_dir / "predictions_complete.parquet"
df_all = pd.read_parquet(predictions_file)
df_val = df_all[df_all['split'] == 'val'].copy()

pred_cols = [col for col in df_val.columns if col.startswith('y_pred')]
pred_cols_sorted = sorted(pred_cols, key=lambda x: int(x.replace('y_pred', '')))
df_val['y_pred_class'] = df_val[pred_cols_sorted].values.argmax(axis=1)
df_val['correct'] = df_val['y_true'] == df_val['y_pred_class']
df_val['confidence'] = df_val.apply(
    lambda row: row[f'y_pred{int(row["y_true"])}'] if row['correct'] else row[f'y_pred{int(row["y_pred_class"])}'], 
    axis=1
)

correct_top5 = df_val[df_val['correct']].nlargest(5, 'confidence')
incorrect_top5 = df_val[~df_val['correct']].head(5)
selected_slides = pd.concat([correct_top5, incorrect_top5])

print(f"      ✅ {len(selected_slides)} slides seleccionados")

# =====================================================
# GENERAR OVERLAYS
# =====================================================
print("\n[3/3] 🎨 Generando overlays suaves...")

# Colormap azul->blanco->rojo
colors = ['#08519c', '#3182bd', '#6baed6', '#9ecae1', '#c6dbef', 
          '#ffffff',
          '#fee5d9', '#fcae91', '#fb6a4a', '#de2d26', '#a50f15']
cmap = LinearSegmentedColormap.from_list('attention', colors, N=256)

overlays_generated = 0

for idx, row in selected_slides.iterrows():
    slide_name = row['slide']
    y_true = int(row['y_true'])
    y_pred = int(row['y_pred_class'])
    correct = row['correct']
    confidence = row['confidence']
    
    print(f"\n   [{overlays_generated+1}/{len(selected_slides)}] {slide_name}")
    print(f"      True: {class_mapping[str(y_true)][:40]}...")
    print(f"      Pred: {class_mapping[str(y_pred)][:40]}...")
    print(f"      {'✅ CORRECTO' if correct else '❌ INCORRECTO'} (conf={confidence:.2%})")
    
    slide_path = Path(SLIDES_ROOT) / f"{slide_name}.ndpi"
    
    if not slide_path.exists():
        print(f"      ⚠️  Slide no encontrada")
        continue
    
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
        
        # Guardar
        output_filename = f"{slide_name}_{'correct' if correct else 'incorrect'}.png"
        plt.savefig(OUTPUT_DIR / output_filename, dpi=200, bbox_inches='tight')
        plt.close()
        
        print(f"      ✅ Guardado: {output_filename}")
        overlays_generated += 1
        
    except Exception as e:
        print(f"      ❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

print("\n" + "=" * 80)
print("✅ OVERLAYS GENERADOS")
print("=" * 80)
print(f"\n📁 Resultados: {OUTPUT_DIR}/")
print(f"📊 {overlays_generated}/{len(selected_slides)} overlays generados")
print("\n" + "=" * 80)