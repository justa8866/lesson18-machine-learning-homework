"""Zadanie 12. Learning curves dla drzewa i Random Forest na Digits.

Uruchom: python zadanie_12.py
Wymagane: scikit-learn, numpy, matplotlib
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.tree import DecisionTreeClassifier


def interpret(train_acc, cv_acc):
    """Uproszczona diagnoza: progi są orientacyjne, nie stanowią testu statystycznego."""
    gap = train_acc - cv_acc
    if gap > 0.08:
        return 'Potencjalny overfitting (duża luka train vs CV)'
    if train_acc < 0.85 and cv_acc < 0.85:
        return 'Możliwy underfitting (obie dokładności niskie)'
    return 'Dobra generalizacja / niewielka luka'


def main():
    digits = load_digits()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = [
        ('Decision Tree (bez limitu)', DecisionTreeClassifier(max_depth=None, random_state=42)),
        ('Random Forest (50, depth=5)', RandomForestClassifier(
            n_estimators=50, max_depth=5, random_state=42, n_jobs=1)),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    print('ZADANIE 12 - Krzywe uczenia (Digits)')
    for ax, (name, model) in zip(axes, models):
        sizes, train_scores, cv_scores = learning_curve(
            model, digits.data, digits.target, cv=cv, scoring='accuracy',
            train_sizes=np.linspace(0.20, 1.0, 5), n_jobs=1,
        )
        train_mean = train_scores.mean(axis=1)
        train_std = train_scores.std(axis=1)
        cv_mean = cv_scores.mean(axis=1)
        cv_std = cv_scores.std(axis=1)

        ax.plot(sizes, train_mean, 'o-', label='Train')
        ax.plot(sizes, cv_mean, 'o-', label='Cross-validation')
        ax.fill_between(sizes, train_mean - train_std, train_mean + train_std, alpha=0.15)
        ax.fill_between(sizes, cv_mean - cv_std, cv_mean + cv_std, alpha=0.15)
        ax.set(xlabel='Liczba próbek treningowych', ylabel='Accuracy', title=name)
        ax.grid(alpha=0.25)
        ax.legend(loc='lower right')
        diagnosis = interpret(float(train_mean[-1]), float(cv_mean[-1]))
        print(f'\n{name}')
        print(f'Accuracy train: {train_mean[-1]:.3f}; CV: {cv_mean[-1]:.3f}')
        print('Interpretacja:', diagnosis)
        ax.text(0.02, 0.03, diagnosis, transform=ax.transAxes, fontsize=8,
                bbox={'facecolor': 'white', 'alpha': 0.8, 'edgecolor': 'lightgray'})

    axes[0].set_ylim(0.50, 1.05)
    fig.suptitle('Zadanie 12 - Learning Curves / Digits')
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
