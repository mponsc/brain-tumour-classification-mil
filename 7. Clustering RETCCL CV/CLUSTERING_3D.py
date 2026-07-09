#!/usr/bin/env python3
"""
[EXPLICABILIDAD MULTI-DIAGNÓSTICO - PASO 3]
Clustering HDBSCAN sobre 3 diagnósticos con análisis de separabilidad.
"""

import sys
import subprocess
from pathlib import Path

# Instalar HDBSCAN
print("🔧 Instalando HDBSCAN...")
try:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "hdbscan==0.8.33", "--no-deps", "--break-system-packages", "-q"
    ])
    print("✅ HDBSCAN instalado")
except:
    print("⚠️  Continuando...")

# Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    homogeneity_score,
    completeness_score,
    adjusted_rand_score,
    confusion_matrix
)
from sklearn.preprocessing import LabelEncoder
from collections import Counter

# HDBSCAN
try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
    print("✅ HDBSCAN disponible")
except ImportError:
    from sklearn.cluster import DBSCAN
    HDBSCAN_AVAILABLE = False
    print("⚠️  Usando DBSCAN como alternativa")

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

# =====================================================
# CONFIGURACIÓN
# =====================================================
MIL_OUTDIR = Path(
    "/home/mponcal/TFM/TFM_project/models/mil_retccl_cv_diagnosis_17classes_GUI"
)

INPUT_FILE = MIL_OUTDIR / "clinical_explainability_3_diagnosis/tile_table_3dx_with_embeddings.parquet"
OUTPUT_DIR = MIL_OUTDIR / "clinical_explainability_3_diagnosis/clustering_results2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Parámetros
MIN_CLUSTER_SIZE = 10   # ← Era 20 (demasiado grande)
MIN_SAMPLES = 3         # ← Era 5 (demasiado estricto)
RANDOM_STATE = 42

# =====================================================
# FUNCIONES
# =====================================================

def load_embeddings(parquet_path: Path):
    """Carga datos con embeddings"""
    print("📂 Cargando embeddings...")
    df = pd.read_parquet(parquet_path)
    X = np.array([np.array(emb) for emb in df['embedding'].values])
    print(f"   ✅ {len(df)} tiles, shape: {X.shape}")
    print(f"   📊 Diagnósticos: {df['diagnosis'].unique()}")
    return df, X


def perform_umap(X, n_components=10, random_state=42):
    """UMAP para reducción dimensional"""
    print(f"\n🗺️  UMAP a {n_components} componentes...")
    reducer = umap.UMAP(
        n_neighbors=15,
        n_components=n_components,
        metric='euclidean',
        random_state=random_state,
        verbose=False
    )
    X_umap = reducer.fit_transform(X)
    print(f"   ✅ {X.shape} → {X_umap.shape}")
    return X_umap


def perform_clustering(X, min_cluster_size=20):
    """Clustering con HDBSCAN o DBSCAN"""
    print(f"\n🔬 Clustering...")
    
    if HDBSCAN_AVAILABLE:
        print("   Usando HDBSCAN")
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=MIN_SAMPLES,
            metric='euclidean',
            cluster_selection_method='eom'
        )
        labels = clusterer.fit_predict(X)
    else:
        print("   Usando DBSCAN")
        from sklearn.cluster import DBSCAN
        clusterer = DBSCAN(eps=0.5, min_samples=20)
        labels = clusterer.fit_predict(X)
    
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = sum(labels == -1)
    
    print(f"   ✅ Clusters: {n_clusters}, Ruido: {n_noise} ({n_noise/len(labels)*100:.1f}%)")
    
    # Distribución
    unique, counts = np.unique(labels, return_counts=True)
    for cluster_id, count in zip(unique, counts):
        label = "Ruido" if cluster_id == -1 else f"Cluster {cluster_id}"
        print(f"      {label:12s}: {count:3d} tiles")
    
    # Métricas de clustering
    mask = labels != -1
    if sum(mask) > 0 and len(set(labels[mask])) > 1:
        sil = silhouette_score(X[mask], labels[mask])
        db = davies_bouldin_score(X[mask], labels[mask])
        print(f"   📉 Silhouette: {sil:.3f}, Davies-Bouldin: {db:.3f}")
    
    return labels, clusterer


def calculate_cluster_purity(diagnosis_labels, cluster_labels):
    """
    Calcula pureza de cada cluster respecto a diagnósticos.
    Pureza = (# tiles del diagnóstico mayoritario) / (# total tiles)
    """
    cluster_stats = []
    
    for cluster_id in np.unique(cluster_labels):
        if cluster_id == -1:  # Skip noise
            continue
        
        mask = cluster_labels == cluster_id
        dx_in_cluster = diagnosis_labels[mask]
        
        # Contar diagnósticos
        dx_counts = Counter(dx_in_cluster)
        total = len(dx_in_cluster)
        
        # Diagnóstico mayoritario
        majority_dx, majority_count = dx_counts.most_common(1)[0]
        purity = majority_count / total
        
        cluster_stats.append({
            'cluster_id': cluster_id,
            'n_tiles': total,
            'majority_diagnosis': majority_dx,
            'majority_count': majority_count,
            'purity': purity,
            'diagnosis_distribution': dict(dx_counts)
        })
    
    return pd.DataFrame(cluster_stats)


def plot_umap_by_diagnosis(X_umap_2d, diagnosis_labels, output_dir):
    """UMAP coloreado por diagnóstico"""
    print("\n📊 Gráfica UMAP por diagnóstico...")
    
    le = LabelEncoder()
    dx_encoded = le.fit_transform(diagnosis_labels)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = sns.color_palette("Set2", n_colors=len(le.classes_))
    
    for i, dx in enumerate(le.classes_):
        mask = diagnosis_labels == dx
        ax.scatter(X_umap_2d[mask, 0], X_umap_2d[mask, 1],
                  c=[colors[i]], label=f'{dx} ({mask.sum()})',
                  alpha=0.6, s=50)
    
    ax.set_xlabel('UMAP 1', fontsize=12)
    ax.set_ylabel('UMAP 2', fontsize=12)
    ax.set_title('UMAP - Coloreado por Diagnóstico', fontsize=14, fontweight='bold')
    ax.legend(loc='best', frameon=True)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'umap_by_diagnosis.png', dpi=300)
    print(f"   ✅ umap_by_diagnosis.png")
    plt.close()


def plot_umap_by_cluster(X_umap_2d, cluster_labels, output_dir):
    """UMAP coloreado por cluster"""
    print("\n📊 Gráfica UMAP por cluster...")
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    unique_labels = sorted(set(cluster_labels))
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    colors = sns.color_palette("husl", n_colors=max(n_clusters, 1))
    
    # Ruido primero
    if -1 in unique_labels:
        mask = cluster_labels == -1
        ax.scatter(X_umap_2d[mask, 0], X_umap_2d[mask, 1],
                  c='lightgray', label=f'Ruido ({mask.sum()})',
                  alpha=0.3, s=30)
    
    # Clusters
    color_idx = 0
    for cluster_id in unique_labels:
        if cluster_id == -1:
            continue
        mask = cluster_labels == cluster_id
        ax.scatter(X_umap_2d[mask, 0], X_umap_2d[mask, 1],
                  c=[colors[color_idx]], label=f'Cluster {cluster_id} ({mask.sum()})',
                  alpha=0.7, s=50)
        color_idx += 1
    
    ax.set_xlabel('UMAP 1', fontsize=12)
    ax.set_ylabel('UMAP 2', fontsize=12)
    ax.set_title(f'UMAP - Coloreado por Cluster ({n_clusters} clusters)',
                fontsize=14, fontweight='bold')
    ax.legend(loc='best', frameon=True)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'umap_by_cluster.png', dpi=300)
    print(f"   ✅ umap_by_cluster.png")
    plt.close()


def plot_confusion_matrix(diagnosis_labels, cluster_labels, output_dir):
    """Matriz confusión: Diagnóstico vs Cluster"""
    print("\n📊 Matriz de confusión...")
    
    # Filtrar ruido
    mask = cluster_labels >= 0
    dx_filtered = diagnosis_labels[mask]
    cluster_filtered = cluster_labels[mask]
    
    # ⭐ CRÍTICO: Codificar diagnósticos a números
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    dx_encoded = le.fit_transform(dx_filtered)
    
    # Crear matriz (ahora ambos son números)
    cm = confusion_matrix(dx_encoded, cluster_filtered)
    
    # Normalizar por fila
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    diagnoses = le.classes_  # Nombres originales
    clusters = sorted(set(cluster_filtered))
    
    # Counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=[f'C{c}' for c in clusters],
                yticklabels=diagnoses,
                ax=axes[0])
    axes[0].set_xlabel('Cluster', fontsize=11)
    axes[0].set_ylabel('Diagnóstico', fontsize=11)
    axes[0].set_title('Diagnóstico vs Cluster (Counts)', fontsize=12, fontweight='bold')
    
    # Normalized
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Greens',
                xticklabels=[f'C{c}' for c in clusters],
                yticklabels=diagnoses,
                ax=axes[1])
    axes[1].set_xlabel('Cluster', fontsize=11)
    axes[1].set_ylabel('Diagnóstico', fontsize=11)
    axes[1].set_title('Diagnóstico vs Cluster (Normalized)', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'diagnosis_vs_cluster_matrix.png', dpi=300)
    print(f"   ✅ diagnosis_vs_cluster_matrix.png")
    plt.close()


def plot_cluster_purity(purity_df, output_dir):
    """Gráfica de pureza por cluster"""
    print("\n📊 Gráfica de pureza...")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Pureza
    colors = ['green' if p >= 0.8 else 'orange' if p >= 0.6 else 'red'
             for p in purity_df['purity']]
    axes[0].bar(purity_df['cluster_id'], purity_df['purity'], color=colors)
    axes[0].axhline(0.8, color='green', linestyle='--', alpha=0.5, label='Alta (≥0.8)')
    axes[0].axhline(0.6, color='orange', linestyle='--', alpha=0.5, label='Media (≥0.6)')
    axes[0].set_xlabel('Cluster ID')
    axes[0].set_ylabel('Pureza')
    axes[0].set_title('Pureza de Diagnóstico por Cluster')
    axes[0].set_ylim([0, 1.05])
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    # Tamaño
    axes[1].bar(purity_df['cluster_id'], purity_df['n_tiles'], color='steelblue', alpha=0.7)
    axes[1].set_xlabel('Cluster ID')
    axes[1].set_ylabel('Número de Tiles')
    axes[1].set_title('Tamaño de Clusters')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'cluster_purity.png', dpi=300)
    print(f"   ✅ cluster_purity.png")
    plt.close()


# =====================================================
# MAIN
# =====================================================
def main():
    print("=" * 90)
    print("🧠 EXPLICABILIDAD MULTI-DIAGNÓSTICO | PASO 3 - CLUSTERING Y ANÁLISIS")
    print("=" * 90)
    
    # Cargar datos
    df, X = load_embeddings(INPUT_FILE)
    diagnosis_labels = df['diagnosis'].values
    
    # UMAP 10D para clustering
    X_umap_10d = perform_umap(X, n_components=10)
    
    # Clustering
    cluster_labels, clusterer = perform_clustering(X_umap_10d, MIN_CLUSTER_SIZE)
    
    # Métricas de separabilidad por diagnóstico
    print("\n📊 Métricas de separabilidad por diagnóstico...")
    mask = cluster_labels >= 0
    
    if sum(mask) > 0:
        le = LabelEncoder()
        dx_encoded = le.fit_transform(diagnosis_labels[mask])
        
        homog = homogeneity_score(dx_encoded, cluster_labels[mask])
        compl = completeness_score(dx_encoded, cluster_labels[mask])
        ari = adjusted_rand_score(dx_encoded, cluster_labels[mask])
        
        print(f"   📊 Homogeneity:  {homog:.3f} (clusters puros)")
        print(f"   📊 Completeness: {compl:.3f} (diagnósticos no dispersos)")
        print(f"   📊 ARI:          {ari:.3f} (similitud ground truth)")
        
        print(f"\n   💡 Interpretación:")
        if homog > 0.7:
            print(f"      ✅ Alta homogeneidad → Clusters muy puros")
        elif homog > 0.4:
            print(f"      ⚠️  Homogeneidad media → Mezcla algunos diagnósticos")
        else:
            print(f"      ❌ Baja homogeneidad → Clusters mezclan diagnósticos")
    
    # Calcular pureza
    print("\n📊 Calculando pureza por cluster...")
    purity_df = calculate_cluster_purity(diagnosis_labels, cluster_labels)
    print(purity_df.to_string(index=False))
    
    purity_df.to_csv(OUTPUT_DIR / 'cluster_purity_stats.csv', index=False)
    
    # Añadir cluster al DataFrame
    df['cluster'] = cluster_labels
    
    # UMAP 2D para visualización
    print("\n🗺️  UMAP a 2 componentes para visualización...")
    X_umap_2d = perform_umap(X, n_components=2)
    df['umap_1'] = X_umap_2d[:, 0]
    df['umap_2'] = X_umap_2d[:, 1]
    
    # Visualizaciones
    plot_umap_by_diagnosis(X_umap_2d, diagnosis_labels, OUTPUT_DIR)
    plot_umap_by_cluster(X_umap_2d, cluster_labels, OUTPUT_DIR)
    plot_confusion_matrix(diagnosis_labels, cluster_labels, OUTPUT_DIR)
    plot_cluster_purity(purity_df, OUTPUT_DIR)
    
    # Guardar resultados
    df.to_parquet(OUTPUT_DIR / 'tile_table_3dx_with_clusters.parquet', index=False)
    df.drop(columns=['embedding']).to_csv(OUTPUT_DIR / 'tile_table_3dx_with_clusters.csv', index=False)
    
    # Resumen final
    print("\n" + "=" * 90)
    print("✅ CLUSTERING COMPLETADO")
    print("=" * 90)
    
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    high_purity = len(purity_df[purity_df['purity'] >= 0.8])
    
    print(f"\n📊 Resumen:")
    print(f"   Total tiles:           {len(df)}")
    print(f"   Clusters encontrados:  {n_clusters}")
    print(f"   Clusters alta pureza:  {high_purity}/{len(purity_df)}")
    
    print(f"\n📁 Resultados en: {OUTPUT_DIR}")
    
    print("\n✅ PASO 3 COMPLETADO")
    print("=" * 90)


if __name__ == "__main__":
    main()