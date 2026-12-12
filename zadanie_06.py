"""Zadanie 6. PCA na Digits: redukcja do 2 komponentów i wariancja.

Uruchom: python zadanie_06.py
Wymagane: scikit-learn, matplotlib
"""

import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def main():
    digits = load_digits()
    X_scaled = StandardScaler().fit_transform(digits.data)
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_scaled)

    print('ZADANIE 6 - PCA na Digits')
    for index, ratio in enumerate(pca.explained_variance_ratio_, start=1):
        print(f'PC{index}: {ratio * 100:.2f}% wyjaśnionej wariancji')
    print(f'Razem 2 komponenty: {pca.explained_variance_ratio_.sum() * 100:.2f}%')

    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=digits.target,
                         cmap='tab10', alpha=0.65, s=16)
    ax.set(xlabel='Pierwsza składowa główna (PC1)',
           ylabel='Druga składowa główna (PC2)',
           title='Zadanie 6 - Digits po PCA (2D)')
    fig.colorbar(scatter, ax=ax, ticks=range(10), label='Cyfra')
    ax.grid(alpha=0.2)
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
