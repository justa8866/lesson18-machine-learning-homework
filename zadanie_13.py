"""Zadanie 13. Wykrywanie fraudów na niezbalansowanych danych.

Porównanie modeli z class_weight=None i class_weight='balanced', kosztów FP/FN,
metryk oraz krzywych ROC. Koszty są przykładowym założeniem biznesowym.
Uruchom: python zadanie_13.py
Wymagane: scikit-learn, pandas, matplotlib
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Kwoty umowne: pominięty fraud (FN) jest droższy od fałszywego alarmu (FP).
COST_FALSE_NEGATIVE = 1000  # PLN
COST_FALSE_POSITIVE = 50    # PLN


def make_models():
    return {
        'LogReg bez wag': make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1500, random_state=42)),
        'LogReg balanced': make_pipeline(
            StandardScaler(), LogisticRegression(
                max_iter=1500, class_weight='balanced', random_state=42)),
        'RF bez wag': RandomForestClassifier(
            n_estimators=120, random_state=42, n_jobs=-1),
        'RF balanced': RandomForestClassifier(
            n_estimators=120, class_weight='balanced', random_state=42, n_jobs=-1),
    }


def evaluate(model, X, y):
    preds = model.predict(X)
    scores = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    return {
        'Precision': precision_score(y, preds, zero_division=0),
        'Recall': recall_score(y, preds, zero_division=0),
        'F1': f1_score(y, preds, zero_division=0),
        'ROC-AUC': roc_auc_score(y, scores),
        'FP': int(fp), 'FN': int(fn), 'TP': int(tp), 'TN': int(tn),
        'Koszt PLN': int(COST_FALSE_NEGATIVE * fn + COST_FALSE_POSITIVE * fp),
        'scores': scores,
    }


def main():
    X, y = make_classification(
        n_samples=8000, n_features=20, n_informative=10, n_redundant=5,
        weights=[0.98, 0.02], flip_y=0.0, class_sep=1.1, random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.25, stratify=y_train, random_state=42
    )

    print('ZADANIE 13 - Wykrywanie fraudów')
    print(f'Klasa fraud: {(y == 1).mean() * 100:.2f}% całego zbioru')
    print(f'Założenie biznesowe: FN = {COST_FALSE_NEGATIVE} PLN, '
          f'FP = {COST_FALSE_POSITIVE} PLN')

    # Wybieramy podejście według kosztu na zbiorze walidacyjnym (bez patrzenia na test).
    validation_costs = {}
    for name, model in make_models().items():
        model.fit(X_fit, y_fit)
        validation_costs[name] = evaluate(model, X_val, y_val)['Koszt PLN']
    selected_name = min(validation_costs, key=validation_costs.get)
    print('\nKoszt na walidacji (podstawa wyboru modelu):')
    for name, cost in validation_costs.items():
        print(f'{name:17s}: {cost:6d} PLN')
    print(f'Wybrany wariant: {selected_name}')

    # Po wyborze trenujemy ponownie na całym train; test pozostaje niewidziany.
    rows = []
    roc_data = {}
    selected_model = None
    for name, model in make_models().items():
        model.fit(X_train, y_train)
        result = evaluate(model, X_test, y_test)
        rows.append({'Model': name, **{k: v for k, v in result.items() if k != 'scores'}})
        roc_data[name] = roc_curve(y_test, result['scores'])
        if name == selected_name:
            selected_model = model

    table = pd.DataFrame(rows)
    print('\nWyniki na zbiorze testowym (próg decyzji = 0.5):')
    print(table.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    print('\nREKOMENDACJA:')
    print(f'W przykładowym scenariuszu finansowym wybrano: {selected_name}.')
    print('Przy dużym koszcie FN preferuj wysoką czułość (recall), nawet kosztem FP.')
    print('Koszty i próg 0.5 są założeniami: w praktyce kalibruj próg na walidacji.')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, (fpr, tpr, _) in roc_data.items():
        auc = table.loc[table['Model'] == name, 'ROC-AUC'].iloc[0]
        axes[0].plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
    axes[0].plot([0, 1], [0, 1], 'k--', label='Losowo')
    axes[0].set(xlabel='FPR', ylabel='TPR (Recall)', title='ROC - porównanie podejść')
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    cm = confusion_matrix(y_test, selected_model.predict(X_test), labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=['OK', 'Fraud']).plot(
        ax=axes[1], cmap='Oranges', values_format='d', colorbar=False
    )
    axes[1].set_title(f'Macierz pomyłek: {selected_name}\n'
                      'FN = niezauważone fraudy; FP = fałszywe alarmy')
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
