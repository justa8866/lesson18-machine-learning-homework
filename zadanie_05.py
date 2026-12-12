"""Zadanie 5. K-Means na make_blobs: metoda łokcia i centroidy.

Uruchom: python zadanie_05.py
Wymagane: scikit-learn, matplotlib, numpy
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def main():
    X, _ = make_blobs(n_samples=300, centers=3, cluster_std=1.0, random_state=42)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    ks = list(range(2, 9))
    inertia = []
    silhouette = []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(X_scaled)
        inertia.append(model.inertia_)
        silhouette.append(silhouette_score(X_scaled, labels))

    # Do wspomagania metody łokcia używamy silhouette; obie krzywe są pokazane.
    best_k = ks[int(np.argmax(silhouette))]
    print('ZADANIE 5 - K-Means / make_blobs')
    print('k  Inertia     Silhouette')
    for k, iner, sil in zip(ks, inertia, silhouette):
        print(f'{k}  {iner:9.2f}  {sil:.4f}')
    print(f'Wybrano k={best_k} (najwyższy Silhouette; sprawdź też łokieć na wykresie).')

    model = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    labels = model.fit_predict(X_scaled)
    centers = scaler.inverse_transform(model.cluster_centers_)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(ks, inertia, 'o-', label='Inertia')
    axes[0].axvline(best_k, linestyle='--', color='gray', label=f'k={best_k}')
    axes[0].set(xlabel='Liczba klastrów k', ylabel='Inertia', title='Metoda łokcia')
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].scatter(X[:, 0], X[:, 1], c=labels, cmap='tab10', s=30, alpha=0.7)
    axes[1].scatter(centers[:, 0], centers[:, 1], marker='X', c='black', s=180,
                    edgecolors='white', linewidths=1.5, label='Centroidy')
    axes[1].set(xlabel='X1', ylabel='X2', title=f'K-Means - {best_k} klastrów')
    axes[1].legend()
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
