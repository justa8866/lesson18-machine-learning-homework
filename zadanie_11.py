"""Zadanie 11. Klasteryzacja Iris bez etykiet: k=2,3,4,5 i ewaluacja.

Uruchom: python zadanie_11.py
Wymagane: scikit-learn, pandas, matplotlib
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler


def main():
    iris = load_iris()
    X_scaled = StandardScaler().fit_transform(iris.data)
    # Etykiet y nie przekazujemy do KMeans. Użyjemy ich WYŁĄCZNIE do oceny.
    true_species = iris.target
    rows = []
    predictions = {}

    print('ZADANIE 11 - KMeans bez etykiet na Iris')
    for k in (2, 3, 4, 5):
        model = KMeans(n_clusters=k, n_init=15, random_state=42)
        labels = model.fit_predict(X_scaled)
        predictions[k] = labels
        rows.append({
            'k': k,
            'Silhouette': silhouette_score(X_scaled, labels),
            'ARI vs gatunki': adjusted_rand_score(true_species, labels),
        })

    results = pd.DataFrame(rows)
    print(results.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    best_k = int(results.loc[results['Silhouette'].idxmax(), 'k'])
    print(f'Najwyższy Silhouette Score dla k={best_k}.')

    print('\nPorównanie gatunków i klastrów przy k=3:')
    contingency = pd.crosstab(
        pd.Series(true_species).map(dict(enumerate(iris.target_names))).rename('Gatunek'),
        pd.Series(predictions[3], name='Klaster'),
    )
    print(contingency.to_string())
    print('Uwaga: numery klastrów nie oznaczają numerów gatunków; ARI jest na nie odporny.')

    # PCA jest tu tylko do wizualizacji, klasteryzację wykonano na 4 cechach.
    X_2d = PCA(n_components=2).fit_transform(X_scaled)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, labels, title in (
        (axes[0], true_species, 'Prawdziwe gatunki'),
        (axes[1], predictions[3], 'K-Means (k=3)'),
    ):
        sc = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap='viridis', s=32)
        ax.set(xlabel='PC1', ylabel='PC2', title=title)
        ax.grid(alpha=0.2)
        fig.colorbar(sc, ax=ax)
    fig.suptitle('Zadanie 11 - Gatunki vs znalezione klastry')
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
