"""Zadanie 16. Wrażliwość Random Forest na n_estimators i max_depth (Wine).

4 x 4 kombinacje, 5-fold CV, accuracy, czas treningu i heatmapy.
Uruchom: python zadanie_16.py
Wymagane: scikit-learn, pandas, numpy, matplotlib
"""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


def annotate_heatmap(ax, matrix, col_labels, row_labels, title, fmt):
    image = ax.imshow(matrix, aspect='auto', cmap='YlGnBu')
    ax.set_xticks(range(len(col_labels)), labels=col_labels)
    ax.set_yticks(range(len(row_labels)), labels=row_labels)
    ax.set(xlabel='n_estimators', ylabel='max_depth', title=title)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, format(matrix[i, j], fmt), ha='center', va='center',
                    color='white' if matrix[i, j] > (matrix.min() + matrix.max()) / 2 else 'black',
                    fontsize=9)
    return image


def main():
    wine = load_wine()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    estimators = [10, 50, 100, 200]
    depths = [3, 5, 10, None]
    rows = []

    print('ZADANIE 16 - Hyperparameter sensitivity (Random Forest / Wine)')
    for depth in depths:
        for n in estimators:
            model = RandomForestClassifier(
                n_estimators=n, max_depth=depth, random_state=42, n_jobs=1,
            )
            started = perf_counter()
            scores = cross_val_score(model, wine.data, wine.target,
                                     cv=cv, scoring='accuracy', n_jobs=1)
            elapsed_cv = perf_counter() - started
            # Dodatkowy pomiar rzeczywistego czasu JEDNEGO fit na całych danych.
            started = perf_counter()
            model.fit(wine.data, wine.target)
            elapsed_fit = perf_counter() - started
            rows.append({'n_estimators': n, 'max_depth': str(depth),
                         'Accuracy': scores.mean(), 'Std': scores.std(),
                         'Czas fit [s]': elapsed_fit, 'Czas CV [s]': elapsed_cv})

    result = pd.DataFrame(rows)
    print(result.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    best_accuracy = result['Accuracy'].max()
    # Jeżeli dokładność różni się o nie więcej niż 0.5 p.p., preferuj tańszy model.
    near_best = result[result['Accuracy'] >= best_accuracy - 0.005]
    recommended = near_best.sort_values('Czas fit [s]').iloc[0]
    print('\nREKOMENDACJA (CV + oszczędność czasu):')
    print(f'n_estimators={int(recommended["n_estimators"])}, '
          f'max_depth={recommended["max_depth"]}, '
          f'accuracy={recommended["Accuracy"]:.4f}, '
          f'czas treningu={recommended["Czas fit [s]"]:.3f}s')
    print('Tolerancja accuracy: 0.005; różnice mogą zależeć od losowego podziału.')
    print('Czas fit oznacza jedno trenowanie; czas CV obejmuje pięć fitów.')

    accuracy_map = result.pivot(index='max_depth', columns='n_estimators', values='Accuracy')
    time_map = result.pivot(index='max_depth', columns='n_estimators', values='Czas fit [s]')
    depth_labels = [str(d) for d in depths]
    accuracy_map = accuracy_map.loc[depth_labels, estimators]
    time_map = time_map.loc[depth_labels, estimators]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    image1 = annotate_heatmap(axes[0], accuracy_map.to_numpy(), estimators,
                              depth_labels, 'Accuracy (5-fold CV)', '.3f')
    image2 = annotate_heatmap(axes[1], time_map.to_numpy(), estimators,
                              depth_labels, 'Czas jednego treningu [s]', '.2f')
    fig.colorbar(image1, ax=axes[0], fraction=0.046)
    fig.colorbar(image2, ax=axes[1], fraction=0.046)
    fig.suptitle('Zadanie 16 - Wpływ hiperparametrów')
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
