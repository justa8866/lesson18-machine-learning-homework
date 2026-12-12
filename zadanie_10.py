"""Zadanie 10. Krzywe ROC i AUC dla LogisticRegression, RF i SVM.

Uruchom: python zadanie_10.py
Wymagane: scikit-learn, matplotlib
"""

import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def main():
    cancer = load_breast_cancer()
    # 1 = nowotwór złośliwy (klasa 0 w oryginalnym zbiorze).
    y = (cancer.target == 0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        cancer.data, y, test_size=0.20, stratify=y, random_state=42
    )
    models = {
        'Logistic Regression': make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)),
        'Random Forest': RandomForestClassifier(
            n_estimators=150, random_state=42, n_jobs=-1),
        'SVM (RBF)': make_pipeline(
            StandardScaler(), SVC(kernel='rbf', probability=True, random_state=42)),
    }

    print('ZADANIE 10 - Analiza ROC-AUC (klasa pozytywna = malignant)')
    fig, ax = plt.subplots(figsize=(8, 6))
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, probabilities)
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        results[name] = auc
        print(f'{name:21s} AUC: {auc:.4f}')
        ax.plot(fpr, tpr, linewidth=2, label=f'{name} (AUC={auc:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Model losowy')
    ax.set(xlabel='False Positive Rate', ylabel='True Positive Rate',
           title='Zadanie 10 - Krzywe ROC (Breast Cancer)')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.25)
    fig.tight_layout()
    plt.show()
    print(f'Najwyższy AUC: {max(results, key=results.get)}')


if __name__ == '__main__':
    main()
