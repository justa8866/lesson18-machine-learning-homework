"""Zadanie 3. Random Forest i macierz pomyłek dla Breast Cancer.

Uruchom: python zadanie_03.py
Wymagane: scikit-learn, matplotlib
"""

import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split


def main():
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.20, random_state=42, stratify=data.target
    )
    model = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # W tym datasecie 0 = malignant (złośliwy); pozytywny przypadek to 0.
    print('ZADANIE 3 - Breast Cancer / Random Forest')
    print('Klasa pozytywna (dla precision / recall / F1): 0 = malignant')
    print(f'Accuracy:  {accuracy_score(y_test, y_pred):.4f}')
    print(f'Precision: {precision_score(y_test, y_pred, pos_label=0):.4f}')
    print(f'Recall:    {recall_score(y_test, y_pred, pos_label=0):.4f}')
    print(f'F1:        {f1_score(y_test, y_pred, pos_label=0):.4f}')

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=['Malignant (0)', 'Benign (1)']).plot(
        ax=ax, cmap='Blues', values_format='d', colorbar=False
    )
    ax.set_title('Zadanie 3 - Confusion Matrix (Random Forest)')
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
