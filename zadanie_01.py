"""Zadanie 1. Pierwszy model klasyfikacji: LogisticRegression na Iris.

Uruchom: python zadanie_01.py
Wymagane: scikit-learn
"""

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.20, stratify=iris.target, random_state=42
    )

    # Standaryzacja jest uczona tylko na zbiorze treningowym (brak data leakage).
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print('ZADANIE 1 - LogisticRegression / Iris')
    print(f'Train: {len(X_train)} próbek; test: {len(X_test)} próbek')
    print(f'Accuracy na zbiorze testowym: {accuracy_score(y_test, y_pred):.4f}')
    print('\nRaport klasyfikacji:')
    print(classification_report(y_test, y_pred, target_names=iris.target_names))


if __name__ == '__main__':
    main()
