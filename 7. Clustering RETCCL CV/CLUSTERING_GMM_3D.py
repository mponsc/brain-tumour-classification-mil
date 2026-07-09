#!/usr/bin/env python3
"""
[EXPLICABILIDAD MULTI-DIAGNÓSTICO - PASO 3 GMM]
Clustering con Gaussian Mixture Models - Análisis Probabilístico Completo
"""

import sys
import subprocess
from pathlib import Path

# Instalar UMAP si es necesario
try:
    import umap
except:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "umap-learn", "--break-system-packages", "-q"
    ])
    import umap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.mixture import GaussianMixture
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
from matplotlib.patches import Ellipse

# =====================================================
# CONFIGURACIÓN
# =====================================================
MIL_OUTDIR = Path(
    "/home/mponcal/TFM/TFM_project/models/mil_retccl_cv_diagnosis_17classes_GUI"
)

INPUT_FILE = MIL_OUTDIR / "clinical_explainability_3_diagnosis/tile_table_3dx_with_embeddings.parquet"
OUTPUT_DIR = MIL_OUTDIR / "clinical_explainability_3_diagnosis/clustering_gmm"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Parámetros GMM
N_COMPONENTS = 6  # Número de componentes gaussianas
COVARIANCE_TYPE = 'full'  # 'full', 'tied', 'diag', 'spherical'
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


def fit_gmm(X, n_components=6, covariance_type='full', random_state=42):
    """Ajusta Gaussian Mixture Model"""
    print(f"\n🔬 Ajustando GMM...")
    print(f"   Componentes: {n_components}")
    print(f"   Covarianza: {covariance_type}")
    
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=random_state,
        n_init=10,
        max_iter=200,
        tol=1e-3,
        verbose=0
    )
    
    gmm.fit(X)
    labels = gmm.predict(X)
    
    print(f"   ✅ Modelo ajustado")
    print(f"   Log-Likelihood: {gmm.score(X):.2f}")
    print(f"   BIC: {gmm.bic(X):.2f}")
    print(f"   AIC: {gmm.aic(X):.2f}")
    
    # Distribución de componentes
    unique, counts = np.unique(labels, return_counts=True)
    print(f"\n   📊 Distribución de componentes:")
    for comp_id, count in zip(unique, counts):
        pct = (count / len(labels)) * 100
        print(f"      Componente {comp_id}: {count:3d} tiles ({pct:5.1f}%)")
    
    return gmm, labels


def calculate_probabilities(gmm, X):
    """Calcula probabilidades de pertenencia"""
    print("\n🎲 Calculando probabilidades de pertenencia...")
    
    probs = gmm.predict_proba(X)
    
    # Estadísticas de certeza
    max_probs = probs.max(axis=1)
    
    print(f"   Media probabilidad máxima: {max_probs.mean():.3f}")
    print(f"   Mediana: {np.median(max_probs):.3f}")
    
    # Tiles con alta incertidumbre
    uncertain_mask = max_probs < 0.6
    n_uncertain = uncertain_mask.sum()
    print(f"   Tiles inciertas (prob < 0.6): {n_uncertain} ({n_uncertain/len(X)*100:.1f}%)")
    
    return probs, max_probs


def calculate_cluster_purity(diagnosis_labels, cluster_labels):
    """Calcula pureza de cada cluster"""
    cluster_stats = []
    
    for cluster_id in np.unique(cluster_labels):
        mask = cluster_labels == cluster_id
        dx_in_cluster = diagnosis_labels[mask]
        
        dx_counts = Counter(dx_in_cluster)
        total = len(dx_in_cluster)
        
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


def plot_umap_with_ellipses(X_umap_2d, labels, gmm_2d, diagnosis_labels, output_path):
    """UMAP con elipses gaussianas superpuestas"""
    print("\n📊 Visualización UMAP con elipses gaussianas...")
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # 1. Por cluster con elipses
    n_components = len(np.unique(labels))
    colors = sns.color_palette("husl", n_colors=n_components)
    
    for i in range(n_components):
        mask = labels == i
        axes[0].scatter(X_umap_2d[mask, 0], X_umap_2d[mask, 1],
                       c=[colors[i]], label=f'C{i} ({mask.sum()})',
                       alpha=0.6, s=50)
    
    # Dibujar elipses (2σ)
    for i in range(n_components):
        mean = gmm_2d.means_[i]
        covar = gmm_2d.covariances_[i]
        
        # Calcular eigenvectors y eigenvalues
        v, w = np.linalg.eigh(covar)
        v = 2.0 * np.sqrt(2.0) * np.sqrt(v)  # 2σ
        u = w[0] / np.linalg.norm(w[0])
        
        angle = np.arctan(u[1] / u[0])
        angle = 180.0 * angle / np.pi
        
        ell = Ellipse(mean, v[0], v[1], angle=180.0 + angle,
                     edgecolor=colors[i], facecolor='none',
                     linewidth=2, linestyle='--')
        axes[0].add_patch(ell)
    
    axes[0].set_xlabel('UMAP 1', fontsize=12)
    axes[0].set_ylabel('UMAP 2', fontsize=12)
    axes[0].set_title('GMM Clusters con Elipses Gaussianas (2σ)', 
                     fontsize=14, fontweight='bold')
    axes[0].legend(loc='best', frameon=True, fontsize=9)
    axes[0].grid(alpha=0.3)
    
    # 2. Por diagnóstico
    le = LabelEncoder()
    dx_encoded = le.fit_transform(diagnosis_labels)
    colors_dx = sns.color_palette("Set2", n_colors=len(le.classes_))
    
    for i, dx in enumerate(le.classes_):
        mask = diagnosis_labels == dx
        axes[1].scatter(X_umap_2d[mask, 0], X_umap_2d[mask, 1],
                       c=[colors_dx[i]], label=f'{dx} ({mask.sum()})',
                       alpha=0.6, s=50)
    
    axes[1].set_xlabel('UMAP 1', fontsize=12)
    axes[1].set_ylabel('UMAP 2', fontsize=12)
    axes[1].set_title('Ground Truth (Diagnóstico)', fontsize=14, fontweight='bold')
    axes[1].legend(loc='best', frameon=True, fontsize=9)
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ {output_path.name}")
    plt.close()


def plot_probability_heatmap(probs, labels, diagnosis_labels, output_path):
    """Heatmap de probabilidades de pertenencia"""
    print("\n📊 Heatmap de probabilidades...")
    
    # Ordenar por cluster asignado y diagnóstico
    df_temp = pd.DataFrame({
        'cluster': labels,
        'diagnosis': diagnosis_labels
    })
    
    sort_idx = df_temp.sort_values(['cluster', 'diagnosis']).index.values
    probs_sorted = probs[sort_idx]
    
    # Tomar muestra si hay muchas tiles (para visualización)
    if len(probs_sorted) > 500:
        step = len(probs_sorted) // 500
        probs_sorted = probs_sorted[::step]
        print(f"   (Mostrando muestra de {len(probs_sorted)} tiles para visualización)")
    
    fig, ax = plt.subplots(figsize=(10, 12))
    
    sns.heatmap(probs_sorted, cmap='viridis', cbar_kws={'label': 'Probabilidad'},
                xticklabels=[f'C{i}' for i in range(probs.shape[1])],
                yticklabels=False, ax=ax)
    
    ax.set_xlabel('Componente GMM', fontsize=12)
    ax.set_ylabel('Tiles (ordenadas por cluster y diagnóstico)', fontsize=12)
    ax.set_title('Probabilidades de Pertenencia a Cada Componente',
                fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ {output_path.name}")
    plt.close()


def plot_uncertainty_analysis(max_probs, labels, diagnosis_labels, output_path):
    """Análisis de incertidumbre"""
    print("\n📊 Análisis de incertidumbre...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Histograma de probabilidades máximas
    axes[0, 0].hist(max_probs, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    axes[0, 0].axvline(0.6, color='red', linestyle='--', linewidth=2, label='Umbral incertidumbre')
    axes[0, 0].set_xlabel('Probabilidad Máxima', fontsize=11)
    axes[0, 0].set_ylabel('Frecuencia', fontsize=11)
    axes[0, 0].set_title('Distribución de Certeza en Asignaciones', fontsize=12, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # 2. Probabilidad por cluster
    df_plot = pd.DataFrame({
        'cluster': labels,
        'max_prob': max_probs
    })
    
    sns.boxplot(data=df_plot, x='cluster', y='max_prob', palette='Set2', ax=axes[0, 1])
    axes[0, 1].set_xlabel('Cluster', fontsize=11)
    axes[0, 1].set_ylabel('Probabilidad Máxima', fontsize=11)
    axes[0, 1].set_title('Certeza por Cluster', fontsize=12, fontweight='bold')
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    # 3. Probabilidad por diagnóstico
    df_plot2 = pd.DataFrame({
        'diagnosis': diagnosis_labels,
        'max_prob': max_probs
    })
    
    sns.boxplot(data=df_plot2, x='diagnosis', y='max_prob', palette='Set3', ax=axes[1, 0])
    axes[1, 0].set_xlabel('Diagnóstico', fontsize=11)
    axes[1, 0].set_ylabel('Probabilidad Máxima', fontsize=11)
    axes[1, 0].set_title('Certeza por Diagnóstico', fontsize=12, fontweight='bold')
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # 4. Tiles inciertas por diagnóstico
    uncertain_mask = max_probs < 0.6
    uncertain_by_dx = df_plot2[uncertain_mask].groupby('diagnosis').size()
    total_by_dx = df_plot2.groupby('diagnosis').size()
    pct_uncertain = (uncertain_by_dx / total_by_dx * 100).fillna(0)
    
    pct_uncertain.plot(kind='bar', color='coral', ax=axes[1, 1])
    axes[1, 1].set_xlabel('Diagnóstico', fontsize=11)
    axes[1, 1].set_ylabel('% Tiles Inciertas', fontsize=11)
    axes[1, 1].set_title('Proporción de Tiles con Alta Incertidumbre', 
                        fontsize=12, fontweight='bold')
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ {output_path.name}")
    plt.close()


def plot_confusion_matrix(diagnosis_labels, cluster_labels, output_dir):
    """Matriz confusión: Diagnóstico vs Cluster"""
    print("\n📊 Matriz de confusión...")
    
    # Codificar diagnósticos
    le = LabelEncoder()
    dx_encoded = le.fit_transform(diagnosis_labels)
    
    # Crear matriz
    cm = confusion_matrix(dx_encoded, cluster_labels)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    diagnoses = le.classes_
    clusters = sorted(set(cluster_labels))
    
    # Counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=[f'C{c}' for c in clusters],
                yticklabels=diagnoses,
                ax=axes[0])
    axes[0].set_xlabel('Cluster GMM', fontsize=11)
    axes[0].set_ylabel('Diagnóstico', fontsize=11)
    axes[0].set_title('Diagnóstico vs Cluster (Counts)', fontsize=12, fontweight='bold')
    
    # Normalized
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Greens',
                xticklabels=[f'C{c}' for c in clusters],
                yticklabels=diagnoses,
                ax=axes[1])
    axes[1].set_xlabel('Cluster GMM', fontsize=11)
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
    axes[0].bar(purity_df['cluster_id'], purity_df['purity'], color=colors, alpha=0.7)
    axes[0].axhline(0.8, color='green', linestyle='--', alpha=0.5, label='Alta (≥0.8)')
    axes[0].axhline(0.6, color='orange', linestyle='--', alpha=0.5, label='Media (≥0.6)')
    axes[0].set_xlabel('Cluster ID', fontsize=11)
    axes[0].set_ylabel('Pureza', fontsize=11)
    axes[0].set_title('Pureza de Diagnóstico por Cluster', fontsize=12, fontweight='bold')
    axes[0].set_ylim([0, 1.05])
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    # Tamaño
    axes[1].bar(purity_df['cluster_id'], purity_df['n_tiles'], 
               color='steelblue', alpha=0.7)
    axes[1].set_xlabel('Cluster ID', fontsize=11)
    axes[1].set_ylabel('Número de Tiles', fontsize=11)
    axes[1].set_title('Tamaño de Clusters', fontsize=12, fontweight='bold')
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
    print("🧠 EXPLICABILIDAD MULTI-DIAGNÓSTICO | GMM - ANÁLISIS PROBABILÍSTICO")
    print("=" * 90)
    
    # Cargar datos
    df, X = load_embeddings(INPUT_FILE)
    diagnosis_labels = df['diagnosis'].values
    
    # UMAP 10D para clustering
    X_umap_10d = perform_umap(X, n_components=10)
    
    # Ajustar GMM
    gmm, labels = fit_gmm(X_umap_10d, n_components=N_COMPONENTS, 
                         covariance_type=COVARIANCE_TYPE)
    
    # Calcular probabilidades
    probs, max_probs = calculate_probabilities(gmm, X_umap_10d)
    
    # Añadir al DataFrame
    df['cluster'] = labels
    df['max_probability'] = max_probs
    for i in range(N_COMPONENTS):
        df[f'prob_c{i}'] = probs[:, i]
    
    # Métricas de separabilidad
    print("\n📊 Métricas de separabilidad por diagnóstico...")
    
    le = LabelEncoder()
    dx_encoded = le.fit_transform(diagnosis_labels)
    
    homog = homogeneity_score(dx_encoded, labels)
    compl = completeness_score(dx_encoded, labels)
    ari = adjusted_rand_score(dx_encoded, labels)
    sil = silhouette_score(X_umap_10d, labels)
    db = davies_bouldin_score(X_umap_10d, labels)
    
    print(f"   📊 Silhouette:   {sil:.3f}")
    print(f"   📊 Davies-Bouldin: {db:.3f}")
    print(f"   📊 Homogeneity:  {homog:.3f} (clusters puros)")
    print(f"   📊 Completeness: {compl:.3f} (diagnósticos no dispersos)")
    print(f"   📊 ARI:          {ari:.3f} (similitud ground truth)")
    
    if homog > 0.7:
        print(f"      ✅ Alta homogeneidad → Clusters específicos por diagnóstico")
    elif homog > 0.4:
        print(f"      ⚠️  Homogeneidad media → Mezcla parcial")
    else:
        print(f"      ❌ Baja homogeneidad → Clusters transversales")
    
    # Calcular pureza
    print("\n📊 Calculando pureza por cluster...")
    purity_df = calculate_cluster_purity(diagnosis_labels, labels)
    print(purity_df.to_string(index=False))
    
    purity_df.to_csv(OUTPUT_DIR / 'cluster_purity_stats.csv', index=False)
    
    # UMAP 2D para visualización
    X_umap_2d = perform_umap(X, n_components=2)
    df['umap_1'] = X_umap_2d[:, 0]
    df['umap_2'] = X_umap_2d[:, 1]
    
    # Ajustar GMM en 2D para elipses
    gmm_2d, _ = fit_gmm(X_umap_2d, n_components=N_COMPONENTS, 
                       covariance_type=COVARIANCE_TYPE)
    
    # Visualizaciones
    plot_umap_with_ellipses(X_umap_2d, labels, gmm_2d, diagnosis_labels,
                           OUTPUT_DIR / 'umap_gmm_clusters.png')
    
    plot_probability_heatmap(probs, labels, diagnosis_labels,
                            OUTPUT_DIR / 'probability_heatmap.png')
    
    plot_uncertainty_analysis(max_probs, labels, diagnosis_labels,
                             OUTPUT_DIR / 'uncertainty_analysis.png')
    
    plot_confusion_matrix(diagnosis_labels, labels, OUTPUT_DIR)
    
    plot_cluster_purity(purity_df, OUTPUT_DIR)
    
    # Guardar resultados
    df.to_parquet(OUTPUT_DIR / 'tile_table_3dx_gmm_clusters.parquet', index=False)
    df.drop(columns=['embedding']).to_csv(OUTPUT_DIR / 'tile_table_3dx_gmm_clusters.csv', index=False)
    
    # Guardar métricas
    metrics = {
        'n_components': N_COMPONENTS,
        'covariance_type': COVARIANCE_TYPE,
        'silhouette': sil,
        'davies_bouldin': db,
        'homogeneity': homog,
        'completeness': compl,
        'ari': ari,
        'log_likelihood': gmm.score(X_umap_10d),
        'bic': gmm.bic(X_umap_10d),
        'aic': gmm.aic(X_umap_10d),
        'mean_purity': purity_df['purity'].mean(),
        'high_purity_clusters': len(purity_df[purity_df['purity'] >= 0.8])
    }
    
    pd.DataFrame([metrics]).to_csv(OUTPUT_DIR / 'gmm_metrics.csv', index=False)
    
    # Resumen final
    print("\n" + "=" * 90)
    print("✅ GMM CLUSTERING COMPLETADO")
    print("=" * 90)
    
    high_purity = len(purity_df[purity_df['purity'] >= 0.8])
    
    print(f"\n📊 Resumen:")
    print(f"   Total tiles:              {len(df)}")
    print(f"   Componentes GMM:          {N_COMPONENTS}")
    print(f"   Clusters alta pureza:     {high_purity}/{N_COMPONENTS}")
    print(f"   Homogeneity:              {homog:.3f}")
    print(f"   Completeness:             {compl:.3f}")
    print(f"   Tiles inciertas (<0.6):   {(max_probs < 0.6).sum()} ({(max_probs < 0.6).sum()/len(df)*100:.1f}%)")
    
    print(f"\n📁 Resultados en: {OUTPUT_DIR}")
    
    print("\n📄 Archivos generados:")
    print("   • tile_table_3dx_gmm_clusters.parquet (con probabilidades)")
    print("   • cluster_purity_stats.csv")
    print("   • gmm_metrics.csv")
    print("\n🖼️  Visualizaciones:")
    print("   • umap_gmm_clusters.png (con elipses gaussianas)")
    print("   • probability_heatmap.png")
    print("   • uncertainty_analysis.png")
    print("   • diagnosis_vs_cluster_matrix.png")
    print("   • cluster_purity.png")
    
    print("\n✅ PASO 3 GMM COMPLETADO")
    print("=" * 90)


if __name__ == "__main__":
    main()