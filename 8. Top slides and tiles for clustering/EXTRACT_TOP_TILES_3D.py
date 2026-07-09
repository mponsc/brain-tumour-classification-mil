#!/usr/bin/env python3
"""
[EXPLICABILIDAD MULTI-DIAGNÓSTICO - PASO 2]
Extrae top N tiles (mayor atención) de cada slide de 3 diagnósticos.
VERSIÓN CORREGIDA: Usa attention maps del modelo MIL (mismo método que GBM)
"""
import slideflow as sf
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import traceback

# =====================================================
# CONFIGURACIÓN
# =====================================================
MIL_OUTDIR = Path(
    "/home/mponcal/TFM/TFM_project/models/mil_retccl_cv_diagnosis_17classes_GUI"
)

SLIDES_ROOT = Path("/media/fragilro/6TB/downloaded_images_all")

SELECTED_SLIDES_CSV = MIL_OUTDIR / "clinical_explainability_3_diagnosis/selected_slides_3dx.csv"

OUTDIR = MIL_OUTDIR / "clinical_explainability_3_diagnosis"
TILES_OUTDIR = OUTDIR / "tiles_3dx"
TILES_OUTDIR.mkdir(parents=True, exist_ok=True)

# Parámetros
TILE_PX = 256
TILE_UM = "10x"
TOP_K = 10

# =====================================================
# FUNCIONES
# =====================================================

def load_feature_extractor():
    """Carga el feature extractor RetCCL."""
    print("🔧 Cargando feature extractor RetCCL...")
    
    extractor = sf.model.build_feature_extractor('retccl')
    
    if hasattr(extractor, 'model'):
        extractor.model.eval()
        if torch.cuda.is_available():
            extractor.model = extractor.model.cuda()
            print("   ✅ GPU detectada y cargada")
    
    return extractor


def get_tile_embedding(tile_img: np.ndarray, extractor) -> np.ndarray:
    """
    Calcula el embedding usando RetCCL.
    
    Args:
        tile_img: numpy array (256, 256, 3) RGB [0-255] o PIL.Image
        
    Returns:
        embedding: numpy array (2048,)
    """
    # Asegurar que sea numpy array uint8
    if isinstance(tile_img, Image.Image):
        tile_img = np.array(tile_img)
    
    if tile_img.dtype != np.uint8:
        tile_img = (tile_img * 255).astype(np.uint8)
    
    if tile_img.shape[:2] != (256, 256):
        tile_img = np.array(Image.fromarray(tile_img).resize((256, 256), Image.BILINEAR))
    
    # Convertir a PIL Image
    pil_img = Image.fromarray(tile_img)
    
    # Transformaciones estándar para RetCCL
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img_tensor = transform(pil_img).unsqueeze(0)
    
    if torch.cuda.is_available():
        img_tensor = img_tensor.cuda()
    
    # Calcular embedding
    with torch.no_grad():
        features = extractor.model(img_tensor)
        
        if isinstance(features, torch.Tensor):
            embedding = features.cpu().numpy().flatten()
        else:
            embedding = np.array(features).flatten()
    
    return embedding


def get_attention_from_model(model_dir: Path, slide_path: Path) -> np.ndarray:
    """
    Genera el attention map usando predict_slide.
    
    Returns:
        attention: np.ndarray (H, W) con attention scores
    """
    from slideflow.mil import predict_slide
    from slideflow.slide import qc
    
    print("   📊 Generando attention map...")
    
    wsi = sf.WSI(
        str(slide_path),
        tile_px=TILE_PX,
        tile_um=TILE_UM,
        verbose=False
    )
    
    wsi.qc(qc.Otsu())
    
    _, attention_masked = predict_slide(
        str(model_dir),
        wsi,
        attention=True
    )
    
    attention = attention_masked.filled(0).astype(np.float32)
    
    return attention


def extract_tiles_from_wsi(wsi, grid_positions: list) -> dict:
    """
    Extrae tiles específicos de una WSI usando el generador interno.
    
    Args:
        wsi: objeto WSI de Slideflow
        grid_positions: lista de tuplas [(gx, gy), ...]
        
    Returns:
        dict: {(gx, gy): tile_array}
    """
    # Crear generador de tiles
    tile_generator_func = wsi.build_generator(
        shuffle=False,
        show_progress=False,
        **{'whitespace_fraction': 1.0, 'whitespace_threshold': 230}
    )
    
    tile_generator = tile_generator_func()
    
    target_positions = set(grid_positions)
    extracted_tiles = {}
    
    for tile_dict in tile_generator:
        gx, gy = tile_dict['grid']
        
        if (gx, gy) in target_positions:
            extracted_tiles[(gx, gy)] = tile_dict['image']
            
            if len(extracted_tiles) == len(target_positions):
                break
    
    return extracted_tiles




def extract_top_tiles_with_embeddings(
    slide_path: Path,
    model_dir: Path,
    extractor,
    diagnosis: str,
    top_k: int = 10
) -> pd.DataFrame:
    """
    Extrae top-K tiles de una slide CON sus embeddings.
    """
    # 1. Generar attention map
    attention = get_attention_from_model(model_dir, slide_path)
    
    # 2. Encontrar top-K posiciones
    H, W = attention.shape
    flat = attention.ravel()
    k = min(top_k, np.sum(flat > 0))
    
    if k == 0:
        print("   ⚠️  No hay tiles con atención > 0")
        return pd.DataFrame()
    
    idx = np.argpartition(-flat, k - 1)[:k]
    idx = idx[np.argsort(-flat[idx])]
    
    ys = idx // W
    xs = idx % W
    scores = flat[idx]
    
    print(f"   🎯 Top-{k} tiles identificados (att máx: {scores[0]:.6f}, mín: {scores[-1]:.6f})")
    
    # 3. Cargar WSI
    from slideflow.slide import qc
    
    wsi = sf.WSI(
        str(slide_path),
        tile_px=TILE_PX,
        tile_um=TILE_UM,
        verbose=False
    )
    
    wsi.qc(qc.Otsu())
    
    # 4. Extraer tiles
    grid_positions = [(int(gx), int(gy)) for gx, gy in zip(xs, ys)]
    extracted_tiles = extract_tiles_from_wsi(wsi, grid_positions)
    
    print(f"   ✅ {len(extracted_tiles)}/{k} tiles extraídos")
    
    # 5. Procesar y guardar
    slide_out = TILES_OUTDIR / slide_path.stem
    slide_out.mkdir(parents=True, exist_ok=True)
    
    rows = []
    
    for rank, (gx, gy, sc) in enumerate(zip(xs, ys, scores), start=1):
        try:
            if (int(gx), int(gy)) not in extracted_tiles:
                continue
            
            tile = extracted_tiles[(int(gx), int(gy))]
            
            # Asegurar numpy array RGB
            if isinstance(tile, Image.Image):
                tile = np.array(tile)
            
            if tile.ndim == 2:
                tile = np.stack([tile] * 3, axis=-1)
            if tile.shape[-1] == 4:
                tile = tile[..., :3]
            
            if tile.shape[:2] != (256, 256):
                tile = np.array(Image.fromarray(tile).resize((256, 256), Image.BILINEAR))
            
            # Calcular embedding
            embedding = get_tile_embedding(tile, extractor)
            
            # Guardar imagen
            fname = f"tile_rank{rank:02d}_gy{gy:04d}_gx{gx:04d}_att{sc:.6f}.png"
            Image.fromarray(tile).save(slide_out / fname)
            
            rows.append({
                "slide": slide_path.stem,
                "diagnosis": diagnosis,
                "rank": rank,
                "grid_y": int(gy),
                "grid_x": int(gx),
                "attention": float(sc),
                "embedding": embedding.tolist(),  # Convertir a lista para Parquet
                "png": str((slide_out / fname).relative_to(OUTDIR.parent))
            })
            
        except Exception as e:
            print(f"   ⚠️  Error rank {rank}: {e}")
            continue
    
    return pd.DataFrame(rows)


# =====================================================
# MAIN
# =====================================================
def main():
    print("=" * 90)
    print("🧠 EXPLICABILIDAD MULTI-DIAGNÓSTICO | PASO 2 - EXTRACCIÓN DE TILES")
    print("=" * 90)
    
    # Cargar feature extractor
    extractor = load_feature_extractor()
    
    # Cargar slides seleccionadas
    print(f"\n📂 Cargando slides: {SELECTED_SLIDES_CSV}")
    
    if not SELECTED_SLIDES_CSV.exists():
        raise FileNotFoundError(f"❌ Ejecuta primero PASO1: {SELECTED_SLIDES_CSV}")
    
    df_sel = pd.read_csv(SELECTED_SLIDES_CSV)
    
    print(f"✅ {len(df_sel)} slides a procesar")
    print(f"🏆 TOP_K tiles por slide: {TOP_K}")
    
    # Mostrar distribución
    print(f"\n📊 Distribución por diagnóstico:")
    for dx_name in df_sel['diagnosis_name'].unique():
        count = len(df_sel[df_sel['diagnosis_name'] == dx_name])
        print(f"   {dx_name}: {count} slides")
    
    print("=" * 90)
    
    all_tiles = []
    ok, fail = 0, 0
    
    for i, row in df_sel.iterrows():
        slide = row["slide"]
        fold = int(row["fold"])
        diagnosis = row["diagnosis_name"]
        
        slide_path = SLIDES_ROOT / f"{slide}.ndpi"
        
        if not slide_path.exists():
            print(f"\n❌ [{i+1}/{len(df_sel)}] Slide no encontrada: {slide}")
            fail += 1
            continue
        
        # Encontrar modelo del fold
        fold_dir = MIL_OUTDIR / f"fold_{fold}"
        model_dirs = sorted(
            [d for d in fold_dir.iterdir() if d.is_dir() and d.name[0].isdigit()]
        )
        
        if not model_dirs:
            print(f"\n❌ [{i+1}/{len(df_sel)}] No hay modelo en fold {fold}")
            fail += 1
            continue
        
        model_dir = model_dirs[-1]
        
        print(f"\n{'─' * 90}")
        print(f"[{i+1}/{len(df_sel)}] {slide} | {diagnosis} | Fold {fold}")
        
        try:
            df_tiles = extract_top_tiles_with_embeddings(
                slide_path=slide_path,
                model_dir=model_dir,
                extractor=extractor,
                diagnosis=diagnosis,
                top_k=TOP_K
            )
            
            if not df_tiles.empty:
                df_tiles['fold'] = fold
                all_tiles.append(df_tiles)
                ok += 1
                print(f"   ✅ {len(df_tiles)} tiles con embeddings guardados")
            else:
                fail += 1
            
        except Exception as e:
            print(f"\n❌ Error procesando {slide}:")
            print(traceback.format_exc())
            fail += 1
    
    if all_tiles:
        df_final = pd.concat(all_tiles, ignore_index=True)
        
        # Guardar resultados
        print("\n💾 Guardando resultados...")
        
        out_parquet = OUTDIR / "tile_table_3dx_with_embeddings.parquet"
        df_final.to_parquet(out_parquet, index=False)
        print(f"   ✅ {out_parquet}")
        
        out_csv = OUTDIR / "tile_table_3dx_summary.csv"
        df_final.drop(columns=['embedding']).to_csv(out_csv, index=False)
        print(f"   ✅ {out_csv}")
        
        # Estadísticas finales
        print("\n" + "=" * 90)
        print("✅ PASO 2 COMPLETADO")
        print("=" * 90)
        print(f"✅ Slides procesadas OK   : {ok}")
        print(f"❌ Slides con errores     : {fail}")
        print(f"📊 Total tiles extraídos  : {len(df_final)}")
        
        print(f"\n📊 Distribución por diagnóstico:")
        for dx_name in df_final['diagnosis'].unique():
            count = len(df_final[df_final['diagnosis'] == dx_name])
            mean_att = df_final[df_final['diagnosis'] == dx_name]['attention'].mean()
            print(f"   {dx_name}: {count} tiles (att: {mean_att:.6f})")
        
        print(f"\n📈 Estadísticas de atención:")
        print(f"   Media  : {df_final['attention'].mean():.6f}")
        print(f"   Mediana: {df_final['attention'].median():.6f}")
        print(f"   Máximo : {df_final['attention'].max():.6f}")
        print(f"   Mínimo : {df_final['attention'].min():.6f}")
        
        print("\n=" * 90)
        print("🔬 SIGUIENTE PASO:")
        print("   Ejecutar PASO3_clustering_3dx.py para clustering morfológico")
        print("=" * 90)
        
    else:
        print("\n❌ ERROR: No se procesó ninguna slide correctamente")


if __name__ == "__main__":
    main()