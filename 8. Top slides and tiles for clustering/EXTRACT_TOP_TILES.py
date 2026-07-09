#!/usr/bin/env python3
"""
[EXPLICABILIDAD - PASO 2 | VERSIÓN FINAL - CORREGIDA v4]
Extrae top-K tiles de alta atención con embeddings RetCCL
CON SKIP de slides ya procesadas
"""

# =============================================================================
# IMPORTS
# =============================================================================
from pathlib import Path
import numpy as np
import pandas as pd
import slideflow as sf
from PIL import Image
import torch
from torchvision import transforms
import traceback

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
PROJECT_PATH = Path("/home/mponcal/TFM/TFM_project")

MIL_OUTDIR = Path(
    "/home/mponcal/TFM/TFM_project/models/mil_retccl_cv_diagnosis_17classes_GUI"
)

SLIDES_ROOT = Path("/media/fragilro/6TB/downloaded_images_all")

SELECTED_CSV = MIL_OUTDIR / "clinical_explainability/selected_slides_GBM_GUI.csv"

OUTDIR = MIL_OUTDIR / "clinical_explainability/tiles_GBM"
OUTDIR.mkdir(parents=True, exist_ok=True)

TILE_PX = 256
TILE_UM = "10x"
TOP_K = 10

# =============================================================================
# FUNCIONES AUXILIARES
# =============================================================================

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
    
    # Transformaciones estándar para RetCCL (ImageNet normalization)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Convertir a tensor y añadir dimensión batch
    img_tensor = transform(pil_img).unsqueeze(0)  # Shape: (1, 3, 256, 256)
    
    # Mover a GPU si está disponible
    if torch.cuda.is_available():
        img_tensor = img_tensor.cuda()
    
    # Calcular embedding
    with torch.no_grad():
        features = extractor.model(img_tensor)  # Usar .model directamente
        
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
    ESTE ES EL MÉTODO CORRECTO que usa extract_tiles().
    
    Args:
        wsi: objeto WSI de Slideflow
        grid_positions: lista de tuplas [(gx, gy), ...]
        
    Returns:
        dict: {(gx, gy): tile_array}
    """
    from slideflow.slide import qc
    
    # Crear generador de tiles (el mismo que usa extract_tiles)
    tile_generator_func = wsi.build_generator(
        shuffle=False,
        show_progress=False,
        **{'whitespace_fraction': 1.0, 'whitespace_threshold': 230}
    )
    
    # CRÍTICO: Llamar la función para obtener el generador real
    tile_generator = tile_generator_func()
    
    # Crear un dict para mapear coordenadas a tiles
    target_positions = set(grid_positions)
    extracted_tiles = {}
    
    # Iterar sobre TODOS los tiles (como hace extract_tiles)
    for tile_dict in tile_generator:
        # tile_dict tiene: 'image', 'grid', 'loc', etc.
        gx, gy = tile_dict['grid']
        
        # Si esta posición es una que queremos, guardarla
        if (gx, gy) in target_positions:
            extracted_tiles[(gx, gy)] = tile_dict['image']
            
            # Si ya tenemos todos, podemos parar
            if len(extracted_tiles) == len(target_positions):
                break
    
    return extracted_tiles


def is_slide_already_processed(slide_name: str, output_dir: Path, expected_tiles: int = 10) -> bool:
    """
    Verifica si una slide ya fue procesada correctamente.
    
    Returns:
        True si ya tiene al menos expected_tiles tiles guardados
    """
    slide_dir = output_dir / slide_name
    if not slide_dir.exists():
        return False
    
    # Contar cuántos PNG hay
    png_files = list(slide_dir.glob("tile_rank*.png"))
    
    return len(png_files) >= expected_tiles


def extract_top_tiles_with_embeddings(
    slide_path: Path,
    model_dir: Path,
    extractor,
    top_k: int = 10
) -> pd.DataFrame:
    """
    Extrae top-K tiles de una slide CON sus embeddings.
    Usa el MISMO método que extract_tiles.py.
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
    
    print(f"   🎯 Top-{k} tiles identificados")
    print(f"      Atención máx: {scores[0]:.6f}")
    print(f"      Atención mín: {scores[-1]:.6f}")
    
    # 3. Cargar WSI con QC (igual que extract_tiles)
    print(f"   🖼️  Extrayendo tiles usando build_generator()...")
    
    from slideflow.slide import qc
    
    wsi = sf.WSI(
        str(slide_path),
        tile_px=TILE_PX,
        tile_um=TILE_UM,
        verbose=False
    )
    
    wsi.qc(qc.Otsu())
    
    # 4. Preparar posiciones a extraer
    grid_positions = [(int(gx), int(gy)) for gx, gy in zip(xs, ys)]
    
    # 5. Extraer tiles usando el generador (MÉTODO CORRECTO)
    extracted_tiles = extract_tiles_from_wsi(wsi, grid_positions)
    
    print(f"   ✅ {len(extracted_tiles)}/{k} tiles extraídos del generador")
    
    # 6. Procesar tiles y calcular embeddings
    slide_out = OUTDIR / slide_path.stem
    slide_out.mkdir(parents=True, exist_ok=True)
    
    rows = []
    
    for rank, (gx, gy, sc) in enumerate(zip(xs, ys, scores), start=1):
        try:
            # Obtener tile del dict
            if (int(gx), int(gy)) not in extracted_tiles:
                print(f"   ⚠️  Tile ({gx}, {gy}) no extraído por el generador (posible QC)")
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
                "rank": rank,
                "grid_y": int(gy),
                "grid_x": int(gx),
                "attention": float(sc),
                "embedding": embedding,
                "png": str((slide_out / fname).relative_to(MIL_OUTDIR))
            })
            
        except Exception as e:
            print(f"   ⚠️  Error procesando tile rank {rank}: {e}")
            continue
    
    print(f"   ✅ {len(rows)} tiles guardados con embeddings")
    
    return pd.DataFrame(rows)


def load_embeddings_from_existing_tiles(slide_name: str, extractor, output_dir: Path) -> pd.DataFrame:
    """
    Carga embeddings de tiles ya extraídos (sin re-extraer).
    """
    slide_dir = output_dir / slide_name
    
    if not slide_dir.exists():
        return pd.DataFrame()
    
    png_files = sorted(slide_dir.glob("tile_rank*.png"))
    
    if len(png_files) == 0:
        return pd.DataFrame()
    
    print(f"   📂 Cargando embeddings de {len(png_files)} tiles ya extraídos...")
    
    rows = []
    
    for png_path in png_files:
        try:
            # Parsear nombre del archivo para obtener metadatos
            # Formato: tile_rank01_gy0042_gx0013_att0.000123.png
            parts = png_path.stem.split('_')
            rank = int(parts[1].replace('rank', ''))
            gy = int(parts[2].replace('gy', ''))
            gx = int(parts[3].replace('gx', ''))
            attention = float(parts[4].replace('att', ''))
            
            # Cargar imagen
            tile = np.array(Image.open(png_path))
            
            # Calcular embedding
            embedding = get_tile_embedding(tile, extractor)
            
            rows.append({
                "slide": slide_name,
                "rank": rank,
                "grid_y": gy,
                "grid_x": gx,
                "attention": attention,
                "embedding": embedding,
                "png": str(png_path.relative_to(MIL_OUTDIR.parent))
            })
            
        except Exception as e:
            print(f"   ⚠️  Error cargando {png_path.name}: {e}")
            continue
    
    print(f"   ✅ {len(rows)} embeddings calculados desde tiles existentes")
    
    return pd.DataFrame(rows)


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 90)
    print("🧠 EXPLICABILIDAD | PASO 2 - EXTRACCIÓN TOP-TILES CON EMBEDDINGS (GBM)")
    print("=" * 90)
    
    extractor = load_feature_extractor()
    
    print(f"📄 Cargando slides: {SELECTED_CSV}")
    
    if not SELECTED_CSV.exists():
        raise FileNotFoundError(f"Ejecuta primero el Paso 1: {SELECTED_CSV}")
    
    df_sel = pd.read_csv(SELECTED_CSV)
    
    print(f"✅ {len(df_sel)} slides a procesar")
    print(f"🏆 TOP_K tiles por slide: {TOP_K}")
    print(f"📊 Total esperado: ~{len(df_sel) * TOP_K} tiles")
    print("=" * 90)
    
    all_tiles = []
    ok, fail, skipped = 0, 0, 0
    
    for i, row in df_sel.iterrows():
        slide = row["slide"]
        fold = int(row["fold"])
        
        slide_path = SLIDES_ROOT / f"{slide}.ndpi"
        
        if not slide_path.exists():
            print(f"\n❌ [{i+1}/{len(df_sel)}] Slide no encontrada: {slide}")
            fail += 1
            continue
        
        # ⭐ VERIFICAR SI YA FUE PROCESADA
        if is_slide_already_processed(slide, OUTDIR, expected_tiles=TOP_K):
            print(f"\n⏭️  [{i+1}/{len(df_sel)}] {slide} | YA PROCESADA - Cargando embeddings...")
            
            try:
                df_tiles = load_embeddings_from_existing_tiles(slide, extractor, OUTDIR)
                
                if not df_tiles.empty:
                    df_tiles['fold'] = fold
                    all_tiles.append(df_tiles)
                    skipped += 1
                else:
                    print("   ⚠️  No se pudieron cargar tiles existentes")
                    fail += 1
                    
            except Exception as e:
                print(f"   ⚠️  Error cargando tiles existentes: {e}")
                fail += 1
            
            continue
        
        # Si no está procesada, extraer normalmente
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
        print(f"[{i+1}/{len(df_sel)}] {slide} | Fold {fold} | Modelo: {model_dir.name}")
        
        try:
            df_tiles = extract_top_tiles_with_embeddings(
                slide_path,
                model_dir,
                extractor,
                top_k=TOP_K
            )
            
            if not df_tiles.empty:
                df_tiles['fold'] = fold
                all_tiles.append(df_tiles)
                ok += 1
            else:
                print("   ⚠️  No se extrajeron tiles para esta slide")
                fail += 1
            
        except Exception as e:
            print(f"\n❌ Error procesando {slide}:")
            print(traceback.format_exc())
            fail += 1
    
    if all_tiles:
        df_final = pd.concat(all_tiles, ignore_index=True)
        
        # ⭐ CRÍTICO: Convertir embeddings a lista Python para Parquet
        df_final['embedding'] = df_final['embedding'].apply(lambda x: x.tolist())
        
        out_table = MIL_OUTDIR / "clinical_explainability/tile_table_GBM_with_embeddings.parquet"
        df_final.to_parquet(out_table, index=False)
        
        df_summary = df_final.drop(columns=['embedding'])
        out_csv = MIL_OUTDIR / "clinical_explainability/tile_table_GBM_summary.csv"
        df_summary.to_csv(out_csv, index=False)
        
        print("\n" + "=" * 90)
        print("✅ PASO 2 COMPLETADO")
        print("=" * 90)
        print(f"✅ Slides procesadas OK   : {ok}")
        print(f"⏭️  Slides ya existentes   : {skipped}")
        print(f"❌ Slides con errores     : {fail}")
        print(f"📊 Total tiles extraídos  : {len(df_final)}")
        print(f"💾 Tabla con embeddings   : {out_table}")
        print(f"📄 Tabla resumen (CSV)    : {out_csv}")
        print(f"📁 Directorio de tiles    : {OUTDIR}")
        
        print("\n📈 Estadísticas de atención:")
        print(f"   Media  : {df_final['attention'].mean():.6f}")
        print(f"   Mediana: {df_final['attention'].median():.6f}")
        print(f"   Máximo : {df_final['attention'].max():.6f}")
        print(f"   Mínimo : {df_final['attention'].min():.6f}")
        
        print("\n📊 Distribución por fold:")
        print(df_final.groupby('fold').size())
        
        print("\n🧬 Verificación de embeddings:")
        # Reconvertir a numpy para verificar shape
        sample_emb = np.array(df_final['embedding'].iloc[0])
        print(f"   Shape primer embedding: {sample_emb.shape}")
        print(f"   Dtype: {sample_emb.dtype}")
        
        print("=" * 90)
        print("\n🎯 SIGUIENTE PASO:")
        print("   Ejecuta el Paso 3 para clustering de tiles por patrones morfológicos")
        print("=" * 90)
        
    else:
        print("\n" + "=" * 90)
        print("❌ ERROR: No se procesó ninguna slide correctamente")
        print("=" * 90)


if __name__ == "__main__":
    main()