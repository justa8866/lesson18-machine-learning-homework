"""Zadanie 7. RandomForest na Iris: 5-fold StratifiedKFold i boxplot.

Uruchom: python zadanie_07.py
Wymagane: scikit-learn, matplotlib
"""

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


def main():
    data = load_iris()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    scores = cross_val_score(model, data.data, data.target, cv=cv, scoring='accuracy')

    print('ZADANIE 7 - Random Forest / 5-fold Stratified CV')
    for fold, score in enumerate(scores, start=1):
        print(f'Fold {fold}: {score:.4f}')
    print(f'Mean accuracy: {scores.mean():.4f}')
    print(f'Std accuracy:  {scores.std():.4f}')

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.boxplot(scores, tick_labels=['Random Forest'], showmeans=True)
    ax.scatter([1] * len(scores), scores, color='tab:blue', alpha=0.8, zorder=3)
    ax.set(ylabel='Accuracy', title='Zadanie 7 - Accuracy dla 5 foldów')
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
