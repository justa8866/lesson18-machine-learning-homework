"""Zadanie 2. Porównanie LogisticRegression, DecisionTree i KNN na Wine.

Uruchom: python zadanie_02.py
Wymagane: scikit-learn, pandas
"""

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def main():
    wine = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        wine.data, wine.target, test_size=0.20, stratify=wine.target, random_state=42
    )
    # Dokładnie ten sam podział danych we wszystkich trzech eksperymentach.
    models = {
        'LogisticRegression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        'DecisionTree': DecisionTreeClassifier(random_state=42),
        'KNN (k=5)': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    }

    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        rows.append({
            'Model': name,
            'Accuracy train': accuracy_score(y_train, model.predict(X_train)),
            'Accuracy test': accuracy_score(y_test, model.predict(X_test)),
        })

    results = pd.DataFrame(rows).sort_values('Accuracy test', ascending=False)
    print('ZADANIE 2 - Porównanie algorytmów na Wine')
    print(results.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print(f'\nNajlepszy na teście: {results.iloc[0]["Model"]}')


if __name__ == '__main__':
    main()
