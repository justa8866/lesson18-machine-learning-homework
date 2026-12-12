"""Zadanie 15. VotingClassifier z 5 różnymi algorytmami na Digits.

Soft voting, porównanie accuracy z pojedynczymi modelami i analiza ablation.
Uruchom: python zadanie_15.py
Wymagane: scikit-learn, pandas, matplotlib
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_estimators():
    return [
        ('logreg', make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
        ('knn', make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))),
        ('svm', make_pipeline(StandardScaler(), SVC(kernel='rbf', probability=True, random_state=42))),
        ('forest', RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=-1)),
        ('naive_bayes', GaussianNB()),
    ]


def main():
    digits = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(
        digits.data, digits.target, test_size=0.25, stratify=digits.target,
        random_state=42,
    )
    print('ZADANIE 15 - Ensemble Voting (soft) na Digits')
    accuracies = []
    for name, estimator in make_estimators():
        estimator.fit(X_train, y_train)
        acc = accuracy_score(y_test, estimator.predict(X_test))
        accuracies.append({'Model': name, 'Accuracy': acc})

    voting = VotingClassifier(estimators=make_estimators(), voting='soft')
    voting.fit(X_train, y_train)
    full_accuracy = accuracy_score(y_test, voting.predict(X_test))
    accuracies.append({'Model': 'VOTING (5 modeli)', 'Accuracy': full_accuracy})
    results = pd.DataFrame(accuracies).sort_values('Accuracy', ascending=False)
    print('\nAccuracy modeli pojedynczych i ensemble:')
    print(results.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    print('\nAnaliza wkładu: spadek accuracy po usunięciu jednego modelu (ablation).')
    ablation_rows = []
    for excluded, _ in make_estimators():
        reduced_estimators = [(name, model) for name, model in make_estimators()
                              if name != excluded]
        reduced = VotingClassifier(estimators=reduced_estimators, voting='soft')
        reduced.fit(X_train, y_train)
        acc_without = accuracy_score(y_test, reduced.predict(X_test))
        contribution = full_accuracy - acc_without
        ablation_rows.append({'Usunięty model': excluded,
                              'Accuracy bez': acc_without,
                              'Wkład do ensemble': contribution})
    ablation = pd.DataFrame(ablation_rows).sort_values('Wkład do ensemble', ascending=False)
    print(ablation.to_string(index=False, float_format=lambda x: f'{x:+.4f}'))
    print('Dodatni wkład oznacza spadek accuracy po usunięciu modelu; '
          'ujemny oznacza wzrost. To analiza dla jednego podziału danych.')
    print(f'Największy dodatni wkład: {ablation.iloc[0]["Usunięty model"]}')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    display_results = results.sort_values('Accuracy')
    axes[0].barh(display_results['Model'], display_results['Accuracy'])
    axes[0].set(xlabel='Accuracy', title='Pojedyncze modele vs soft voting')
    axes[0].set_xlim(0, 1.05)
    axes[1].barh(ablation['Usunięty model'], ablation['Wkład do ensemble'])
    axes[1].axvline(0, color='gray', lw=1)
    axes[1].set(xlabel='Accuracy(full) - accuracy(bez modelu)',
                title='Ablation: wkład modelu do ensemble')
    for ax in axes:
        ax.grid(alpha=0.25, axis='x')
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
