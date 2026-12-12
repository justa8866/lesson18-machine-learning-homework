"""Zadanie 9. Pipeline: StandardScaler -> PCA -> LogisticRegression na Digits.

Uruchom: python zadanie_09.py
Wymagane: scikit-learn, pandas
"""

import pandas as pd
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    digits = load_digits()
    X, y = digits.data, digits.target
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        'StandardScaler + PCA + LogisticRegression': Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=0.95, svd_solver='full')),
            ('model', LogisticRegression(max_iter=2000)),
        ]),
        'StandardScaler + LogisticRegression (bez PCA)': Pipeline([
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(max_iter=2000)),
        ]),
    }

    rows = []
    print('ZADANIE 9 - Porównanie całych pipeline w 5-fold CV')
    for name, pipeline in models.items():
        # Cały pipeline jest dopasowywany osobno w każdym foldzie - brak wycieku.
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy')
        rows.append({'Pipeline': name, 'Mean accuracy': scores.mean(), 'Std': scores.std()})
        print(f'\n{name}:')
        print('Accuracy per fold:', ', '.join(f'{s:.4f}' for s in scores))

    table = pd.DataFrame(rows).sort_values('Mean accuracy', ascending=False)
    print('\nPodsumowanie:')
    print(table.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    delta = rows[0]['Mean accuracy'] - rows[1]['Mean accuracy']
    print(f'\nRóżnica accuracy (z PCA minus bez PCA): {delta:+.4f}')

    models['StandardScaler + PCA + LogisticRegression'].fit(X, y)
    pca = models['StandardScaler + PCA + LogisticRegression'].named_steps['pca']
    print(f'Liczba komponentów PCA wyjaśniających >=95% wariancji: {pca.n_components_}')


if __name__ == '__main__':
    main()
