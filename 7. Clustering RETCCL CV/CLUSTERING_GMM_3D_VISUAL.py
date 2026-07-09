#!/usr/bin/env python3
"""
[VISUALIZACIÓN TILES GMM - 3 DIAGNÓSTICOS]
Basado en el script de GBM que funcionó correctamente
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

# =====================================================
# CONFIGURACIÓN
# =====================================================
MIL_OUTDIR = Path(
    "/home/mponcal/TFM/TFM_project/models/mil_retccl_cv_diagnosis_17classes_GUI"
)

# Datos con clusters GMM
PARQUET_PATH = MIL_OUTDIR / "clinical_explainability_3_diagnosis/clustering_gmm/tile_table_3dx_gmm_clusters.parquet"

# Directorio base (igual que en GBM)
BASE_DIR = MIL_OUTDIR

# Output
OUTPUT_DIR = MIL_OUTDIR / "clinical_explainability_3_diagnosis/clustering_gmm/tile_visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Parámetros
N_TILES_PER_CLUSTER = 20
GRID_COLS = 5
RANDOM_STATE = 42

# =====================================================
# FUNCIONES (IGUAL QUE GBM)
# =====================================================

def load_data(parquet_path: Path):
    """Carga datos con clusters GMM"""
    print("📂 Cargando datos con clusters GMM...")
    df = pd.read_parquet(parquet_path)
    
    # Renombrar grid_x/grid_y a x/y si es necesario
    if 'x' not in df.columns and 'grid_x' in df.columns:
        df = df.rename(columns={'grid_x': 'x', 'grid_y': 'y'})
        print("   💡 Renombrado grid_x → x, grid_y → y")
    
    print(f"   ✅ {len(df)} tiles cargados")
    print(f"   📊 Clusters: {sorted(df['cluster'].unique())}")
    print(f"   📊 Diagnósticos: {df['diagnosis'].unique()}")
    
    return df


def get_top_tiles_per_cluster(df, n_tiles=20):
    """Obtiene top tiles por cluster (por probabilidad)"""
    print(f"\n🔍 Seleccionando top {n_tiles} tiles por cluster...")
    
    cluster_tiles = {}
    
    for cluster_id in sorted(df['cluster'].unique()):
        df_cluster = df[df['cluster'] == cluster_id].copy()
        
        # Ordenar por probabilidad
        df_cluster = df_cluster.sort_values('max_probability', ascending=False)
        
        # Tomar top N
        top_tiles = df_cluster.head(n_tiles)
        
        cluster_tiles[cluster_id] = top_tiles
        
        # Mostrar distribución
        dx_counts = top_tiles['diagnosis'].value_counts()
        print(f"\n   Cluster {cluster_id}: {len(top_tiles)} tiles (prob media: {top_tiles['max_probability'].mean():.3f})")
        for dx, count in dx_counts.items():
            pct = (count / len(top_tiles)) * 100
            print(f"      {dx}: {count} ({pct:.1f}%)")
    
    return cluster_tiles


def visualize_cluster_tiles(cluster_id, df_cluster_tiles, base_dir, output_dir, n_cols=5):
    """Visualiza tiles de un cluster (IGUAL QUE GBM)"""
    print(f"\n🖼️  Generando visualización Cluster {cluster_id}...")
    
    n_tiles = len(df_cluster_tiles)
    n_rows = int(np.ceil(n_tiles / n_cols))
    
    fig = plt.figure(figsize=(n_cols * 2.5, n_rows * 2.5))
    
    # Colores por diagnóstico
    colors_map = {
        'Glioblastoma, IDH-wildtype': '#2ecc71',      # Verde
        'Schwannoma': '#3498db',                       # Azul
        'Meningothelial meningioma': '#e74c3c'        # Rojo
    }
    
    # Directorio de tiles (IGUAL QUE GBM)
    tiles_dir = base_dir / "clinical_explainability_3_diagnosis/tiles_3dx"
    
    for idx, (_, row) in enumerate(df_cluster_tiles.iterrows()):
        ax = fig.add_subplot(n_rows, n_cols, idx + 1)
        
        # Construir path (IGUAL QUE GBM - usando columna png y estructura de subdirectorios)
        slide_name = row['slide']
        png_filename = Path(row['png']).name
        
        # Buscar en subdirectorio por slide (igual que GBM)
        img_path = tiles_dir / slide_name / png_filename
        
        # Cargar y mostrar tile
        if img_path.exists():
            try:
                img = Image.open(img_path)
                ax.imshow(img)
            except Exception as e:
                ax.text(0.5, 0.5, 'Error\ncargando', 
                       ha='center', va='center', fontsize=8, color='red')
                ax.set_xlim([0, 1])
                ax.set_ylim([0, 1])
        else:
            ax.text(0.5, 0.5, 'Tile\nno encontrado', 
                   ha='center', va='center', fontsize=8, color='red')
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1])
        
        # Color del borde según diagnóstico
        diagnosis = row['diagnosis']
        border_color = colors_map.get(diagnosis, 'gray')
        
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3)
        
        # Título: probabilidad
        prob = row['max_probability']
        ax.set_title(f"{prob:.3f}", fontsize=9, pad=3)
        
        ax.axis('off')
    
    # Leyenda
    diagnoses = df_cluster_tiles['diagnosis'].unique()
    legend_elements = [
        mpatches.Patch(facecolor=colors_map.get(dx, 'gray'), edgecolor='black', label=dx)
        for dx in diagnoses
    ]
    
    # Información del cluster
    majority_dx = df_cluster_tiles['diagnosis'].value_counts().index[0]
    majority_count = df_cluster_tiles['diagnosis'].value_counts().values[0]
    purity = majority_count / len(df_cluster_tiles)
    
    fig.suptitle(
        f'Cluster {cluster_id} - Top {n_tiles} Tiles (Probabilidad Mayor)\n'
        f'Mayoritario: {majority_dx} ({purity*100:.1f}% pureza)',
        fontsize=14, fontweight='bold', y=0.995
    )
    
    fig.legend(handles=legend_elements, loc='lower center', 
              ncol=len(legend_elements), frameon=True, fontsize=10,
              bbox_to_anchor=(0.5, -0.02))
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.99])
    
    output_file = output_dir / f'cluster_{cluster_id}_top_tiles.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"   ✅ {output_file.name}")
    plt.close()


def create_overview_grid(cluster_tiles_dict, base_dir, output_dir):
    """Crea overview con 6 tiles por cluster (IGUAL QUE GBM)"""
    print(f"\n🖼️  Generando visualización resumen (todos los clusters)...")
    
    n_clusters = len(cluster_tiles_dict)
    n_tiles_per_cluster = 6
    
    fig = plt.figure(figsize=(18, 3 * n_clusters))
    
    colors_map = {
        'Glioblastoma, IDH-wildtype': '#2ecc71',
        'Schwannoma': '#3498db',
        'Meningothelial meningioma': '#e74c3c'
    }
    
    tiles_dir = base_dir / "clinical_explainability_3_diagnosis/tiles_3dx"
    
    for cluster_idx, (cluster_id, df_cluster) in enumerate(sorted(cluster_tiles_dict.items())):
        # Tomar top 6
        df_sample = df_cluster.head(n_tiles_per_cluster)
        
        for tile_idx, (_, row) in enumerate(df_sample.iterrows()):
            ax_idx = cluster_idx * n_tiles_per_cluster + tile_idx + 1
            ax = fig.add_subplot(n_clusters, n_tiles_per_cluster, ax_idx)
            
            # Construir path (IGUAL QUE GBM)
            slide_name = row['slide']
            png_filename = Path(row['png']).name
            img_path = tiles_dir / slide_name / png_filename
            
            # Cargar tile
            if img_path.exists():
                try:
                    img = Image.open(img_path)
                    ax.imshow(img)
                except:
                    ax.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=8)
                    ax.set_xlim([0, 1])
                    ax.set_ylim([0, 1])
            else:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=8)
                ax.set_xlim([0, 1])
                ax.set_ylim([0, 1])
            
            # Borde
            diagnosis = row['diagnosis']
            border_color = colors_map.get(diagnosis, 'gray')
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(2)
            
            # Label en primera columna
            if tile_idx == 0:
                majority_dx = df_cluster['diagnosis'].value_counts().index[0]
                majority_count = df_cluster['diagnosis'].value_counts().values[0]
                purity = majority_count / len(df_cluster)
                
                # Nombre corto para diagnóstico
                dx_short = majority_dx.replace('Glioblastoma, IDH-wildtype', 'GBM')
                dx_short = dx_short.replace('Meningothelial meningioma', 'Meningioma')
                
                ax.set_ylabel(
                    f'C{cluster_id}\n{dx_short}\n({purity*100:.0f}%)',
                    fontsize=9, fontweight='bold', rotation=0, 
                    labelpad=40, ha='right', va='center'
                )
            
            ax.axis('off')
    
    # Leyenda
    legend_elements = [
        mpatches.Patch(facecolor=color, edgecolor='black', label=dx.replace('Glioblastoma, IDH-wildtype', 'GBM').replace('Meningothelial meningioma', 'Meningioma'))
        for dx, color in colors_map.items()
    ]
    
    fig.suptitle(
        'Clusters GMM - Top 6 Tiles por Cluster\n'
        '(Ordenados por probabilidad de pertenencia)',
        fontsize=16, fontweight='bold', y=0.995
    )
    
    fig.legend(handles=legend_elements, loc='lower center', 
              ncol=len(legend_elements), frameon=True, fontsize=11,
              bbox_to_anchor=(0.5, -0.01))
    
    plt.tight_layout(rect=[0, 0.02, 1, 0.99])
    
    output_file = output_dir / 'all_clusters_overview.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"   ✅ {output_file.name}")
    plt.close()


def generate_cluster_summary_table(cluster_tiles_dict, output_dir):
    """Genera tabla resumen"""
    print(f"\n📊 Generando tabla resumen...")
    
    summary_data = []
    
    for cluster_id, df_cluster in sorted(cluster_tiles_dict.items()):
        dx_counts = df_cluster['diagnosis'].value_counts()
        total = len(df_cluster)
        
        majority_dx = dx_counts.index[0]
        majority_count = dx_counts.values[0]
        purity = majority_count / total
        
        avg_prob = df_cluster['max_probability'].mean()
        
        summary_data.append({
            'cluster_id': cluster_id,
            'n_tiles_visualized': total,
            'majority_diagnosis': majority_dx,
            'purity': purity,
            'avg_probability': avg_prob,
            'diagnosis_breakdown': ', '.join([f'{dx}: {count}' for dx, count in dx_counts.items()])
        })
    
    df_summary = pd.DataFrame(summary_data)
    
    print("\n" + df_summary.to_string(index=False))
    
    df_summary.to_csv(output_dir / 'cluster_visualization_summary.csv', index=False)
    print(f"\n   ✅ cluster_visualization_summary.csv")
    
    return df_summary


# =====================================================
# MAIN
# =====================================================
def main():
    print("=" * 90)
    print("🖼️  VISUALIZACIÓN TILES GMM - CLUSTERS MORFOLÓGICOS")
    print("=" * 90)
    
    # Cargar datos
    df = load_data(PARQUET_PATH)
    
    # Obtener top tiles por cluster
    cluster_tiles = get_top_tiles_per_cluster(df, n_tiles=N_TILES_PER_CLUSTER)
    
    # Generar visualizaciones individuales
    print("\n" + "=" * 90)
    print("GENERANDO VISUALIZACIONES INDIVIDUALES")
    print("=" * 90)
    
    for cluster_id, df_cluster_tiles in sorted(cluster_tiles.items()):
        visualize_cluster_tiles(cluster_id, df_cluster_tiles, 
                               BASE_DIR, OUTPUT_DIR, n_cols=GRID_COLS)
    
    # Generar overview
    print("\n" + "=" * 90)
    print("GENERANDO VISUALIZACIÓN RESUMEN")
    print("=" * 90)
    
    create_overview_grid(cluster_tiles, BASE_DIR, OUTPUT_DIR)
    
    # Tabla resumen
    print("\n" + "=" * 90)
    print("RESUMEN FINAL")
    print("=" * 90)
    
    df_summary = generate_cluster_summary_table(cluster_tiles, OUTPUT_DIR)
    
    print(f"\n📁 Visualizaciones guardadas en: {OUTPUT_DIR}")
    print("\n✅ VISUALIZACIÓN COMPLETADA")
    print("=" * 90)


if __name__ == "__main__":
    main()