"""Zadanie 18. Klasyfikacja wieloetykietowa (multi-label).

MultiOutputClassifier z LogisticRegression i Random Forest;
metryki: Hamming loss oraz subset accuracy (exact match).
Uruchom: python zadanie_18.py
Wymagane: scikit-learn, pandas, matplotlib
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import make_multilabel_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, hamming_loss
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    X, y = make_multilabel_classification(
        n_samples=1500, n_features=25, n_classes=5, n_labels=2,
        allow_unlabeled=False, random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    models = {
        'MultiOutput + LogisticRegression': make_pipeline(
            StandardScaler(), MultiOutputClassifier(LogisticRegression(max_iter=2000))),
        'MultiOutput + RandomForest': MultiOutputClassifier(
            RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=-1)),
    }

    print('ZADANIE 18 - Multi-label classification')
    print(f'Liczba próbek: {len(y)}, możliwe etykiety: {y.shape[1]}')
    print(f'Średnia liczba etykiet na próbkę: {y.sum(axis=1).mean():.2f}')
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        rows.append({
            'Model': name,
            'Hamming loss (mniej = lepiej)': hamming_loss(y_test, y_pred),
            'Subset accuracy (więcej = lepiej)': accuracy_score(y_test, y_pred),
            'Micro F1': f1_score(y_test, y_pred, average='micro', zero_division=0),
        })
        print(f'\n{name}:')
        for i in range(3):
            print(f'  Próbka {i + 1}: etykiety={y_test[i].tolist()}, '
                  f'predykcja={y_pred[i].tolist()}')

    results = pd.DataFrame(rows)
    print('\nZestawienie metryk:')
    print(results.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print('\nHamming loss ocenia osobne błędne etykiety; '
          'subset accuracy wymaga idealnej zgodności WSZYSTKICH etykiet próbki.')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, title in (
        (axes[0], 'Hamming loss (mniej = lepiej)', 'Hamming loss (mniej = lepiej)'),
        (axes[1], 'Subset accuracy (więcej = lepiej)', 'Subset accuracy (więcej = lepiej)'),
    ):
        ax.bar(['LogReg', 'Random Forest'], results[col])
        ax.set(title=title, ylim=(0, 1))
        ax.grid(axis='y', alpha=0.25)
    fig.suptitle('Zadanie 18 - Porównanie dwóch algorytmów bazowych')
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
