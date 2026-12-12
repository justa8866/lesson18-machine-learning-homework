"""Zadanie 8. Feature importance dla Random Forest na Wine.

Uruchom: python zadanie_08.py
Wymagane: scikit-learn, pandas, matplotlib
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def main():
    wine = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        wine.data, wine.target, test_size=0.20, stratify=wine.target, random_state=42
    )
    model = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    print('ZADANIE 8 - Ważność cech (Wine / Random Forest)')
    print(f'Accuracy na teście: {accuracy_score(y_test, model.predict(X_test)):.4f}')

    importance = pd.Series(model.feature_importances_, index=wine.feature_names)
    importance = importance.sort_values(ascending=False)
    print('\nWażność cech (od najważniejszej):')
    print(importance.to_string(float_format=lambda x: f'{x:.4f}'))

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(importance.index[::-1], importance.values[::-1], color='steelblue')
    for bar in bars:
        val = bar.get_width()
        ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2,
                f'{val:.3f}', va='center', fontsize=9)
    ax.set(xlabel='Feature importance (sum = 1)',
           title='Zadanie 8 - Random Forest / Wine')
    ax.set_xlim(0, importance.max() * 1.17)
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
