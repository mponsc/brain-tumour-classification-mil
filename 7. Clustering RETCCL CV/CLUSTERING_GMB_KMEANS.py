#!/usr/bin/env python3
"""
[EXPLICABILIDAD - PASO 3 | VERSIÓN CORREGIDA]
Clustering de tiles GBM por similitud morfológica usando embeddings RetCCL
"""

# =============================================================================
# IMPORTS
# =============================================================================
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import umap

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
MIL_OUTDIR = Path(
    "/home/mponcal/TFM/TFM_project/models/mil_retccl_cv_diagnosis_17classes_GUI"
)

PARQUET_PATH = MIL_OUTDIR / "clinical_explainability/tile_table_GBM_with_embeddings.parquet"

OUTPUT_DIR = MIL_OUTDIR / "clinical_explainability/clustering_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Parámetros de clustering
N_CLUSTERS = 6  # Número de patrones morfológicos a identificar
RANDOM_STATE = 42

# =============================================================================
# FUNCIONES
# =============================================================================

def load_embeddings(parquet_path: Path) -> tuple:
    """
    Carga embeddings desde el parquet.
    
    Returns:
        df: DataFrame completo
        X: numpy array (n_tiles, 2048) con embeddings
    """
    print("📂 Cargando embeddings...")
    df = pd.read_parquet(parquet_path)
    
    print(f"   ✅ {len(df)} tiles cargados")
    print(f"   📊 Columnas: {list(df.columns)}")
    
    # Convertir embeddings de lista a numpy array
    X = np.array([np.array(emb) for emb in df['embedding'].values])
    
    print(f"   🧬 Shape embeddings: {X.shape}")
    print(f"   📈 Dimensionalidad: {X.shape[1]}")
    
    return df, X


def perform_clustering(X: np.ndarray, n_clusters: int = 6) -> tuple:
    """
    Realiza clustering K-Means sobre los embeddings.
    
    Returns:
        labels: array de labels (n_tiles,)
        kmeans: modelo KMeans ajustado
        scaler: StandardScaler usado
    """
    print(f"\n🔬 Realizando clustering con K={n_clusters}...")
    
    # Normalizar embeddings (importante para K-Means)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("   ⚙️  Normalizando embeddings...")
    print(f"      Mean: {X_scaled.mean():.6f}")
    print(f"      Std:  {X_scaled.std():.6f}")
    
    # K-Means clustering
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        n_init=20,
        max_iter=500,
        verbose=0
    )
    
    print("   🎯 Ejecutando K-Means...")
    labels = kmeans.fit_predict(X_scaled)
    
    # Estadísticas de clustering
    unique, counts = np.unique(labels, return_counts=True)
    
    print("\n   ✅ Clustering completado")
    print("\n   📊 Distribución de clusters:")
    for cluster_id, count in zip(unique, counts):
        pct = (count / len(labels)) * 100
        print(f"      Cluster {cluster_id}: {count:3d} tiles ({pct:5.1f}%)")
    
    # Calcular métricas de calidad
    inertia = kmeans.inertia_
    print(f"\n   📉 Inertia (suma de distancias cuadradas): {inertia:.2f}")
    
    return labels, kmeans, scaler


def reduce_dimensions_pca(X: np.ndarray, n_components: int = 50) -> tuple:
    """
    Reduce dimensionalidad con PCA para acelerar UMAP.
    
    Returns:
        X_pca: embeddings reducidos (n_tiles, n_components)
        pca: modelo PCA ajustado
    """
    print(f"\n📉 Reduciendo dimensionalidad con PCA a {n_components} componentes...")
    
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    
    variance_explained = pca.explained_variance_ratio_.sum()
    print(f"   ✅ Varianza explicada: {variance_explained:.2%}")
    
    return X_pca, pca


def reduce_dimensions_umap(X: np.ndarray, n_components: int = 2) -> np.ndarray:
    """
    Reduce dimensionalidad con UMAP para visualización.
    
    Returns:
        X_umap: embeddings 2D (n_tiles, 2)
    """
    print(f"\n🗺️  Reduciendo a 2D con UMAP...")
    
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=15,
        min_dist=0.1,
        metric='euclidean',
        random_state=RANDOM_STATE,
        verbose=False
    )
    
    X_umap = reducer.fit_transform(X)
    
    print("   ✅ UMAP completado")
    
    return X_umap


def plot_umap_clusters(X_umap: np.ndarray, labels: np.ndarray, output_path: Path):
    """
    Visualiza clusters en espacio UMAP 2D.
    """
    print("\n📊 Generando visualización UMAP...")
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Colores para cada cluster
    colors = sns.color_palette("husl", n_colors=len(np.unique(labels)))
    
    for cluster_id in np.unique(labels):
        mask = labels == cluster_id
        ax.scatter(
            X_umap[mask, 0],
            X_umap[mask, 1],
            c=[colors[cluster_id]],
            label=f'Cluster {cluster_id} (n={mask.sum()})',
            alpha=0.6,
            s=50
        )
    
    ax.set_xlabel('UMAP 1', fontsize=12)
    ax.set_ylabel('UMAP 2', fontsize=12)
    ax.set_title('Clustering de Tiles GBM en Espacio UMAP', fontsize=14, fontweight='bold')
    ax.legend(loc='best', frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Gráfico guardado: {output_path}")
    
    plt.close()


def plot_cluster_statistics(df: pd.DataFrame, output_path: Path):
    """
    Visualiza estadísticas de attention por cluster.
    """
    print("\n📊 Generando estadísticas por cluster...")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Boxplot de attention por cluster
    df_plot = df.sort_values('cluster')
    sns.boxplot(data=df_plot, x='cluster', y='attention', hue='cluster', ax=axes[0], palette='husl', legend=False)
    axes[0].set_xlabel('Cluster', fontsize=11)
    axes[0].set_ylabel('Attention Score', fontsize=11)
    axes[0].set_title('Distribución de Atención por Cluster', fontsize=12, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # 2. Distribución de slides por cluster
    cluster_slide_counts = df.groupby(['cluster', 'slide']).size().reset_index(name='count')
    cluster_counts = cluster_slide_counts.groupby('cluster')['slide'].nunique()
    
    axes[1].bar(cluster_counts.index, cluster_counts.values, color=sns.color_palette("husl", len(cluster_counts)))
    axes[1].set_xlabel('Cluster', fontsize=11)
    axes[1].set_ylabel('Número de Slides Únicas', fontsize=11)
    axes[1].set_title('Diversidad de Slides por Cluster', fontsize=12, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Gráfico guardado: {output_path}")
    
    plt.close()


def extract_representative_tiles(
    df: pd.DataFrame,
    X_scaled: np.ndarray,
    kmeans,
    n_representatives: int = 5
) -> pd.DataFrame:
    """
    Extrae tiles más representativos de cada cluster (cercanos al centroide).
    
    Returns:
        df_representatives: DataFrame con tiles representativos
    """
    print(f"\n🎯 Extrayendo {n_representatives} tiles representativos por cluster...")
    
    representatives = []
    
    for cluster_id in range(kmeans.n_clusters):
        # Tiles de este cluster
        mask = df['cluster'] == cluster_id
        cluster_indices = np.where(mask)[0]
        
        if len(cluster_indices) == 0:
            continue
        
        # Embeddings de este cluster
        cluster_embeddings = X_scaled[cluster_indices]
        
        # Centroide del cluster
        centroid = kmeans.cluster_centers_[cluster_id]
        
        # Calcular distancias al centroide
        distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
        
        # Top-N más cercanos
        n_to_extract = min(n_representatives, len(distances))
        closest_idx = np.argsort(distances)[:n_to_extract]
        
        # Índices originales en el DataFrame
        original_indices = cluster_indices[closest_idx]
        
        for rank, orig_idx in enumerate(original_indices, start=1):
            row = df.iloc[orig_idx].copy()
            row['cluster_rank'] = rank
            row['distance_to_centroid'] = distances[closest_idx[rank - 1]]
            representatives.append(row)
        
        print(f"   ✅ Cluster {cluster_id}: {n_to_extract} tiles representativos")
    
    df_repr = pd.DataFrame(representatives)
    
    return df_repr


def create_cluster_montage(
    df_representatives: pd.DataFrame,
    base_dir: Path,
    output_path: Path,
    tiles_per_cluster: int = 5
):
    """
    Crea un montaje visual con tiles representativos de cada cluster.
    """
    print("\n🖼️  Creando montaje de tiles representativos...")
    
    n_clusters = df_representatives['cluster'].nunique()
    
    fig, axes = plt.subplots(
        n_clusters,
        tiles_per_cluster,
        figsize=(tiles_per_cluster * 2, n_clusters * 2)
    )
    
    if n_clusters == 1:
        axes = axes.reshape(1, -1)
    
    for cluster_id in range(n_clusters):
        cluster_data = df_representatives[df_representatives['cluster'] == cluster_id].head(tiles_per_cluster)
        
        for col_idx, (_, row) in enumerate(cluster_data.iterrows()):
            if col_idx >= tiles_per_cluster:
                break
            
            # ⭐ CORRECCIÓN: Construir ruta absoluta correctamente
            img_rel_path = row['png']
            
            # Si la ruta ya es relativa a clinical_explainability, construir desde ahí
            if 'clinical_explainability' in img_rel_path:
                img_path = base_dir.parent / img_rel_path
            else:
                img_path = base_dir / img_rel_path
            
            print(f"   🔍 Buscando: {img_path}")
            
            if img_path.exists():
                img = Image.open(img_path)
                axes[cluster_id, col_idx].imshow(img)
                axes[cluster_id, col_idx].set_title(
                    f"Rank {int(row['cluster_rank'])}\nAtt: {row['attention']:.5f}",
                    fontsize=8
                )
            else:
                axes[cluster_id, col_idx].text(
                    0.5, 0.5, f'No encontrada\n{img_path.name}',
                    ha='center', va='center', fontsize=6
                )
            
            axes[cluster_id, col_idx].axis('off')
        
        # Ocultar columnas vacías
        for col_idx in range(len(cluster_data), tiles_per_cluster):
            axes[cluster_id, col_idx].axis('off')
    
    plt.suptitle(
        'Tiles Representativos por Cluster (GBM)',
        fontsize=14,
        fontweight='bold',
        y=0.995
    )
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Montaje guardado: {output_path}")
    
    plt.close()


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 90)
    print("🧠 EXPLICABILIDAD | PASO 3 - CLUSTERING DE TILES POR PATRONES MORFOLÓGICOS")
    print("=" * 90)
    
    # 1. Cargar embeddings
    df, X = load_embeddings(PARQUET_PATH)
    
    # 2. Reducir dimensionalidad con PCA (para acelerar clustering)
    X_pca, pca = reduce_dimensions_pca(X, n_components=50)
    
    # 3. Realizar clustering
    labels, kmeans, scaler = perform_clustering(X_pca, n_clusters=N_CLUSTERS)
    
    # 4. Añadir labels al DataFrame
    df['cluster'] = labels
    
    # 5. Reducir a 2D con UMAP para visualización
    X_umap = reduce_dimensions_umap(X_pca)
    df['umap_1'] = X_umap[:, 0]
    df['umap_2'] = X_umap[:, 1]
    
    # 6. Visualizaciones
    plot_umap_clusters(
        X_umap,
        labels,
        OUTPUT_DIR / "umap_clusters.png"
    )
    
    plot_cluster_statistics(
        df,
        OUTPUT_DIR / "cluster_statistics.png"
    )
    
    # 7. Extraer tiles representativos
    X_scaled = scaler.transform(X_pca)
    df_representatives = extract_representative_tiles(
        df,
        X_scaled,
        kmeans,
        n_representatives=5
    )
    
    # 8. Crear montaje visual
    create_cluster_montage(
        df_representatives,
        MIL_OUTDIR,
        OUTPUT_DIR / "cluster_montage.png",
        tiles_per_cluster=5
    )
    
    # 9. Guardar resultados
    output_parquet = OUTPUT_DIR / "tile_table_GBM_with_clusters.parquet"
    df.to_parquet(output_parquet, index=False)
    
    output_csv = OUTPUT_DIR / "tile_table_GBM_with_clusters.csv"
    df.drop(columns=['embedding']).to_csv(output_csv, index=False)
    
    representatives_csv = OUTPUT_DIR / "representative_tiles.csv"
    df_representatives.drop(columns=['embedding']).to_csv(representatives_csv, index=False)
    
    print("\n" + "=" * 90)
    print("✅ PASO 3 COMPLETADO")
    print("=" * 90)
    print(f"📊 Total tiles clusterizados: {len(df)}")
    print(f"🎯 Número de clusters: {N_CLUSTERS}")
    print(f"📁 Directorio de resultados: {OUTPUT_DIR}")
    print(f"\n📄 Archivos generados:")
    print(f"   • {output_parquet}")
    print(f"   • {output_csv}")
    print(f"   • {representatives_csv}")
    print(f"\n🖼️  Visualizaciones generadas:")
    print(f"   • umap_clusters.png")
    print(f"   • cluster_statistics.png")
    print(f"   • cluster_montage.png")
    
    print("\n📊 Resumen de clusters:")
    cluster_summary = df.groupby('cluster').agg({
        'slide': 'nunique',
        'attention': ['mean', 'std', 'min', 'max']
    }).round(6)
    print(cluster_summary)
    
    print("\n" + "=" * 90)
    print("🎯 SIGUIENTE PASO:")
    print("   Revisar cluster_montage.png y seleccionar ~30 tiles finales")
    print("   para presentación a neuróloga (Paso 4)")
    print("=" * 90)


if __name__ == "__main__":
    main()