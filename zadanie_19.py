"""Zadanie 19. AutoML-like: automatyczne porównanie min. 5 modeli.

Dataset Wine, 5-fold cross-validation, ranking accuracy i czas obliczeń.
Uruchom: python zadanie_19.py
Wymagane: scikit-learn, pandas, matplotlib
"""

from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def get_models():
    return {
        'Logistic Regression': make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000)),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
        'Random Forest': RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=1),
        'k-NN': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        'SVM (RBF)': make_pipeline(StandardScaler(), SVC(kernel='rbf')),
        'Gaussian Naive Bayes': GaussianNB(),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=100, random_state=42),
    }


def main():
    wine = load_wine()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    print('ZADANIE 19 - Automatyczny wybór modelu (Wine / 5-fold CV)')

    for name, model in get_models().items():
        t0 = perf_counter()
        scores = cross_val_score(model, wine.data, wine.target,
                                 cv=cv, scoring='accuracy', n_jobs=1)
        seconds = perf_counter() - t0
        rows.append({'Model': name, 'Accuracy mean': scores.mean(),
                     'Accuracy std': scores.std(), 'Czas CV [s]': seconds})

    rank = pd.DataFrame(rows).sort_values(
        ['Accuracy mean', 'Czas CV [s]'], ascending=[False, True]
    ).reset_index(drop=True)
    rank.insert(0, 'Pozycja', range(1, len(rank) + 1))
    print('\nRANKING:')
    print(rank.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    winner = rank.iloc[0]
    near_best = rank[rank['Accuracy mean'] >= winner['Accuracy mean'] - 0.005]
    efficient = near_best.sort_values('Czas CV [s]').iloc[0]
    print('\nREKOMENDACJA:')
    print(f'Najwyższa accuracy CV: {winner["Model"]} '
          f'({winner["Accuracy mean"]:.4f}).')
    print(f'Praktyczny wybór (do 0.5 p.p. od najlepszego, najkrótszy CV): '
          f'{efficient["Model"]}, czas {efficient["Czas CV [s]"]:.2f} s.')
    print('Czas porównuje to samo 5-fold CV na jednym komputerze; '
          'ranking trzeba potwierdzić na niezależnym zbiorze testowym.')

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    plot_data = rank.iloc[::-1]
    axes[0].barh(plot_data['Model'], plot_data['Accuracy mean'])
    axes[0].set(xlabel='Mean accuracy (5-fold CV)', title='Ranking jakości modeli', xlim=(0, 1.05))
    axes[1].barh(plot_data['Model'], plot_data['Czas CV [s]'])
    axes[1].set(xlabel='Czas CV [s]', title='Koszt obliczeniowy')
    for ax in axes:
        ax.grid(axis='x', alpha=0.25)
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
