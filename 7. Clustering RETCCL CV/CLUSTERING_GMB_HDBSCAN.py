#!/usr/bin/env python3
"""
[EXPLICABILIDAD - PASO 3 REVISADO]
Clustering con UMAP + HDBSCAN - VERSIÓN SIMPLIFICADA
"""

import sys
import subprocess
from pathlib import Path

# Instalar versión específica compatible
print("🔧 Instalando HDBSCAN versión compatible...")
try:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "hdbscan==0.8.33",  # Versión específica estable
        "--no-deps",  # Sin resolver dependencias
        "--break-system-packages", "-q"
    ])
    print("✅ HDBSCAN instalado")
except:
    print("⚠️  Instalación falló, continuando de todas formas...")

# Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import silhouette_score, davies_bouldin_score

# Intentar importar HDBSCAN
try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
    print("✅ HDBSCAN disponible")
except ImportError as e:
    HDBSCAN_AVAILABLE = False
    print(f"⚠️  HDBSCAN no disponible: {e}")
    print("🔄 Usando sklearn.cluster.DBSCAN como alternativa...")
    from sklearn.cluster import DBSCAN

# UMAP
try:
    import umap
    print("✅ UMAP disponible")
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "umap-learn", "--break-system-packages", "-q"
    ])
    import umap
    print("✅ UMAP instalado")

print("\n" + "="*90)
print("🧠 EXPLICABILIDAD | PASO 3 - CLUSTERING UMAP + HDBSCAN")
print("="*90)

# CONFIGURACIÓN
MIL_OUTDIR = Path(
    "/home/mponcal/TFM/TFM_project/models/mil_retccl_cv_diagnosis_17classes_GUI"
)
PARQUET_PATH = MIL_OUTDIR / "clinical_explainability/tile_table_GBM_with_embeddings.parquet"
OUTPUT_DIR = MIL_OUTDIR / "clinical_explainability/clustering_results_hdbscan"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42

# FUNCIONES
def load_embeddings(parquet_path: Path):
    print("📂 Cargando embeddings...")
    df = pd.read_parquet(parquet_path)
    X = np.array([np.array(emb) for emb in df['embedding'].values])
    print(f"   ✅ {len(df)} tiles, shape: {X.shape}")
    return df, X

def perform_umap_reduction(X, n_components=10):
    print(f"\n🗺️  UMAP a {n_components} componentes...")
    reducer = umap.UMAP(n_neighbors=15, n_components=n_components, 
                       min_dist=0.0, random_state=RANDOM_STATE, verbose=False)
    X_umap = reducer.fit_transform(X)
    print(f"   ✅ {X.shape} → {X_umap.shape}")
    return X_umap, reducer

def perform_clustering(X, min_cluster_size=20):
    print(f"\n🔬 Clustering...")
    
    if HDBSCAN_AVAILABLE:
        print("   Usando HDBSCAN")
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=5,
            metric='euclidean'
        )
        labels = clusterer.fit_predict(X)
    else:
        print("   Usando DBSCAN (alternativa)")
        clusterer = DBSCAN(eps=0.5, min_samples=20, metric='euclidean')
        labels = clusterer.fit_predict(X)
    
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = sum(labels == -1)
    
    print(f"\n   ✅ Clusters: {n_clusters}, Ruido: {n_noise} ({n_noise/len(labels)*100:.1f}%)")
    
    unique, counts = np.unique(labels, return_counts=True)
    for cluster_id, count in zip(unique, counts):
        label = "Ruido" if cluster_id == -1 else f"Cluster {cluster_id}"
        print(f"      {label:12s}: {count:3d} tiles")
    
    # Métricas
    mask = labels != -1
    if sum(mask) > 0:
        sil = silhouette_score(X[mask], labels[mask])
        db = davies_bouldin_score(X[mask], labels[mask])
        print(f"\n   📉 Silhouette: {sil:.3f}, Davies-Bouldin: {db:.3f}")
    
    return labels, clusterer

def plot_umap_clusters(X_umap, labels, output_path):
    print("\n📊 Visualización UMAP...")
    fig, ax = plt.subplots(figsize=(14, 9))
    
    unique_labels = sorted(set(labels))
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    colors = sns.color_palette("husl", n_colors=max(n_clusters, 1))
    
    if -1 in labels:
        mask = labels == -1
        ax.scatter(X_umap[mask, 0], X_umap[mask, 1], c='lightgray',
                  label=f'Ruido ({mask.sum()})', alpha=0.3, s=30)
    
    color_idx = 0
    for cluster_id in unique_labels:
        if cluster_id == -1:
            continue
        mask = labels == cluster_id
        ax.scatter(X_umap[mask, 0], X_umap[mask, 1], c=[colors[color_idx]],
                  label=f'Cluster {cluster_id} ({mask.sum()})', alpha=0.7, s=50)
        color_idx += 1
    
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.set_title('Clustering HDBSCAN en Espacio UMAP (GBM)', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ {output_path.name}")
    plt.close()

def plot_cluster_statistics(df, output_path):
    print("\n📊 Estadísticas...")
    df_no_noise = df[df['cluster'] != -1].copy()
    
    if len(df_no_noise) == 0:
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    sns.boxplot(data=df_no_noise.sort_values('cluster'), x='cluster', y='attention',
                hue='cluster', ax=axes[0], palette='husl', legend=False)
    axes[0].set_title('Atención por Cluster')
    
    cluster_counts = df_no_noise.groupby('cluster')['slide'].nunique()
    axes[1].bar(cluster_counts.index, cluster_counts.values,
                color=sns.color_palette("husl", len(cluster_counts)))
    axes[1].set_title('Slides por Cluster')
    
    cluster_sizes = df['cluster'].value_counts().sort_index()
    axes[2].bar(range(len(cluster_sizes)), cluster_sizes.values)
    axes[2].set_xticks(range(len(cluster_sizes)))
    axes[2].set_xticklabels(['Ruido' if x == -1 else str(x) for x in cluster_sizes.index])
    axes[2].set_title('Tamaño Clusters')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"   ✅ {output_path.name}")
    plt.close()

def extract_representatives(df, X, n=5):
    print(f"\n🎯 Extrayendo {n} tiles/cluster...")
    reps = []
    for cluster_id in sorted([c for c in df['cluster'].unique() if c != -1]):
        mask = df['cluster'] == cluster_id
        indices = np.where(mask)[0]
        
        embeddings = X[indices]
        centroid = embeddings.mean(axis=0)
        distances = np.linalg.norm(embeddings - centroid, axis=1)
        
        closest = np.argsort(distances)[:min(n, len(distances))]
        
        for rank, idx in enumerate(closest, 1):
            row = df.iloc[indices[idx]].copy()
            row['cluster_rank'] = rank
            reps.append(row)
        
        print(f"   ✅ Cluster {cluster_id}: {len(closest)} tiles")
    
    return pd.DataFrame(reps)

def create_montage(df_reps, base_dir, output_path, per_cluster=5):
    print("\n🖼️  Montaje...")
    valid = sorted([c for c in df_reps['cluster'].unique() if c != -1])
    
    if len(valid) == 0:
        return
    
    fig, axes = plt.subplots(len(valid), per_cluster,
                            figsize=(per_cluster*2, len(valid)*2))
    if len(valid) == 1:
        axes = axes.reshape(1, -1)
    
    tiles_dir = base_dir / "clinical_explainability/tiles_GBM"
    
    for row_idx, cluster_id in enumerate(valid):
        data = df_reps[df_reps['cluster'] == cluster_id].sort_values('cluster_rank').head(per_cluster)
        
        for col_idx in range(per_cluster):
            if col_idx < len(data):
                row = data.iloc[col_idx]
                img_path = tiles_dir / row['slide'] / Path(row['png']).name
                
                if img_path.exists():
                    axes[row_idx, col_idx].imshow(Image.open(img_path))
                    axes[row_idx, col_idx].set_title(
                        f"R{int(row['cluster_rank'])} A:{row['attention']:.5f}", fontsize=8)
            axes[row_idx, col_idx].axis('off')
    
    plt.suptitle(f'HDBSCAN - {len(valid)} Clusters', fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"   ✅ {output_path.name}")
    plt.close()

# MAIN
def main():
    df, X = load_embeddings(PARQUET_PATH)
    
    X_umap_cluster, _ = perform_umap_reduction(X, 10)
    labels, clusterer = perform_clustering(X_umap_cluster, 20)
    
    df['cluster'] = labels
    
    X_umap_2d = perform_umap_reduction(X, 2)[0]
    df['umap_1'] = X_umap_2d[:, 0]
    df['umap_2'] = X_umap_2d[:, 1]
    
    plot_umap_clusters(X_umap_2d, labels, OUTPUT_DIR / "umap_clusters_hdbscan.png")
    plot_cluster_statistics(df, OUTPUT_DIR / "cluster_statistics_hdbscan.png")
    
    df_reps = extract_representatives(df, X_umap_cluster, 5)
    
    if not df_reps.empty:
        create_montage(df_reps, MIL_OUTDIR, OUTPUT_DIR / "cluster_montage_hdbscan.png", 5)
    
    df.to_parquet(OUTPUT_DIR / "tile_table_GBM_with_clusters_hdbscan.parquet", index=False)
    df.drop(columns=['embedding']).to_csv(OUTPUT_DIR / "tile_table_GBM_with_clusters_hdbscan.csv", index=False)
    
    if not df_reps.empty:
        df_reps.drop(columns=['embedding']).to_csv(OUTPUT_DIR / "representative_tiles_hdbscan.csv", index=False)
    
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = sum(labels == -1)
    
    print("\n" + "="*90)
    print(f"✅ COMPLETADO: {n_clusters} clusters, {n_noise} ruido")
    print(f"📁 {OUTPUT_DIR}")
    print("="*90)

if __name__ == "__main__":
    main()