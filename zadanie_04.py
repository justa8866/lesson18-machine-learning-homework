"""Zadanie 4. Regresja liniowa dla California Housing.

Uwaga: fetch_california_housing może wymagać internetu przy pierwszym uruchomieniu.
Uruchom: python zadanie_04.py
Wymagane: scikit-learn, numpy, matplotlib
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    try:
        data = fetch_california_housing()
    except Exception as exc:
        raise RuntimeError(
            'Nie udało się pobrać California Housing. Połącz się z internetem '
            'przy pierwszym uruchomieniu (sklearn zapisuje dane w pamięci podręcznej).'
        ) from exc

    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.20, random_state=42
    )
    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print('ZADANIE 4 - Regresja liniowa na California Housing')
    print(f'RMSE: {rmse:.4f} (jednostka celu to 100 tys. USD)')
    print(f'R²:   {r2:.4f}')

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, predictions, alpha=0.25, s=12)
    lo = min(y_test.min(), predictions.min())
    hi = max(y_test.max(), predictions.max())
    ax.plot([lo, hi], [lo, hi], 'r--', label='Predykcja idealna')
    ax.set(xlabel='Rzeczywista wartość (100 tys. USD)',
           ylabel='Przewidziana wartość (100 tys. USD)',
           title=f'Zadanie 4 - Predicted vs actual; R²={r2:.3f}')
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
