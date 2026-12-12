"""Zadanie 20. Kompletny projekt ML: California Housing.

Odpowiednik pełnego notebooka w pojedynczym pliku .py na GitHub:
1. Pobranie danych, EDA i wizualizacje.
2. Feature engineering (3 nowe cechy).
3. Podział train/test i 3-fold CV na zbiorze treningowym.
4. Porównanie Ridge, RandomForest i HistGradientBoosting.
5. Ewaluacja na oddzielnym teście i feature importance.
6. Raport końcowy i Green IT (R² w relacji do czasu obliczeń).

Uwaga: fetch_california_housing może wymagać internetu przy pierwszym uruchomieniu.
Uruchom: python zadanie_20.py
Wymagane: numpy, pandas, matplotlib, scikit-learn
"""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def load_dataset():
    try:
        housing = fetch_california_housing(as_frame=True)
    except Exception as exc:
        raise RuntimeError(
            'Pobranie California Housing nie powiodło się. Pierwsze uruchomienie '
            'sklearn.datasets.fetch_california_housing wymaga dostępu do internetu.'
        ) from exc
    return housing.frame.copy(), housing.target_names[0]


def feature_engineering(df):
    """Nowe cechy wyłącznie z danej obserwacji (bez wycieku z testu)."""
    result = df.copy()
    eps = 1e-6
    result['BedroomShare'] = (
        result['AveBedrms'] / (result['AveRooms'] + eps)
    ).clip(0, 1)
    result['RoomsPerBedroom'] = (
        result['AveRooms'] / (result['AveBedrms'] + eps)
    ).clip(0, 50)
    result['IncomePerOccupant'] = (
        result['MedInc'] / (result['AveOccup'] + eps)
    ).clip(0, 50)
    return result


def eda(df, target):
    print('\n' + '=' * 72)
    print('KROK 1 - EDA (Exploratory Data Analysis)')
    print('=' * 72)
    print(f'Rozmiar danych: {df.shape[0]} obserwacji, '
          f'{df.shape[1] - 1} cech + cel')
    print('\nBraki danych:')
    print(df.isna().sum().to_string())
    print('\nStatystyki podstawowe:')
    print(df.describe().round(2).to_string())
    correlations = df.corr(numeric_only=True)
    print('\nKorelacje z ceną (Pearson):')
    print(correlations[target].sort_values(ascending=False).round(3).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    axes[0].hist(df[target], bins=40, edgecolor='white')
    axes[0].set(xlabel='Wartość domu (100 tys. USD)',
                ylabel='Liczba obserwacji', title='Rozkład cen (cel)')

    im = axes[1].imshow(correlations.to_numpy(), cmap='coolwarm', vmin=-1, vmax=1)
    cols = list(correlations.columns)
    axes[1].set_xticks(range(len(cols)), labels=cols, rotation=90)
    axes[1].set_yticks(range(len(cols)), labels=cols)
    axes[1].set_title('Macierz korelacji')
    fig.colorbar(im, ax=axes[1], fraction=0.046)

    # Sampling wyłącznie do wizualizacji, nie do modelowania.
    plot_frame = df.sample(n=min(2500, len(df)), random_state=RANDOM_STATE)
    sc = axes[2].scatter(plot_frame['Longitude'], plot_frame['Latitude'],
                         c=plot_frame[target], cmap='viridis', s=8, alpha=0.65)
    axes[2].set(xlabel='Longitude', ylabel='Latitude',
                title='Rozmieszczenie cen w Kalifornii')
    fig.colorbar(sc, ax=axes[2], label='Wartość (100 tys. USD)')
    fig.suptitle('Zadanie 20 - EDA / California Housing')
    fig.tight_layout()
    plt.show()


def get_models():
    return {
        'Ridge': make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        'Random Forest': RandomForestRegressor(
            n_estimators=65, max_depth=16, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        'HistGradientBoosting': HistGradientBoostingRegressor(
            max_iter=160, max_leaf_nodes=31, learning_rate=0.10,
            random_state=RANDOM_STATE,
        ),
    }


def benchmark(X_train, X_test, y_train, y_test):
    print('\n' + '=' * 72)
    print('KROK 3-4 - WALIDACJA I PORÓWNANIE REGRESORÓW')
    print('=' * 72)
    cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    rows, trained = [], {}
    for name, model in get_models().items():
        started = perf_counter()
        scores = cross_validate(
            model, X_train, y_train, cv=cv,
            scoring={'r2': 'r2', 'rmse': 'neg_root_mean_squared_error'},
            n_jobs=1,
        )
        cv_time = perf_counter() - started

        started = perf_counter()
        model.fit(X_train, y_train)
        fit_time = perf_counter() - started
        y_pred = model.predict(X_test)

        cv_r2 = float(scores['test_r2'].mean())
        rows.append({
            'Model': name,
            'CV R2': cv_r2,
            'CV RMSE': float(-scores['test_rmse'].mean()),
            'Test R2': r2_score(y_test, y_pred),
            'Test RMSE': float(np.sqrt(mean_squared_error(y_test, y_pred))),
            'Test MAE': mean_absolute_error(y_test, y_pred),
            'CV czas [s]': cv_time,
            'Fit czas [s]': fit_time,
            # Uproszczony wskaźnik jakości na sekundę CV (NIE zużycie energii).
            'R2 / sek. CV': max(cv_r2, 0.0) / cv_time if cv_time > 0 else np.nan,
        })
        trained[name] = model
        print(f'Gotowe: {name:21s} R² CV={cv_r2:.3f}; '
              f'czas CV={cv_time:.2f}s; R² test={rows[-1]["Test R2"]:.3f}')

    results = pd.DataFrame(rows).sort_values('CV R2', ascending=False)
    print('\nTabela porównawcza (jednostka RMSE/MAE: 100 tys. USD):')
    print(results.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    return results, trained


def explain_features(model, X_test, y_test):
    print('\n' + '=' * 72)
    print('KROK 5 - FEATURE IMPORTANCE (permutation importance)')
    print('=' * 72)
    # Podzbiór testowy ogranicza zużycie zasobów obliczeniowych.
    X_small = X_test.sample(n=min(900, len(X_test)), random_state=RANDOM_STATE)
    y_small = y_test.loc[X_small.index]
    permutation = permutation_importance(
        model, X_small, y_small, scoring='r2', n_repeats=3,
        random_state=RANDOM_STATE, n_jobs=1,
    )
    importance = pd.Series(permutation.importances_mean, index=X_test.columns)
    importance = importance.sort_values(ascending=False)
    print('Spadek R² po przetasowaniu cechy (im większy, tym ważniejsza):')
    print(importance.round(4).to_string())
    return importance


def report(results):
    print('\n' + '=' * 72)
    print('KROK 6 - RAPORT KOŃCOWY I GREEN IT')
    print('=' * 72)
    # Wybieramy model według CV na train, a nie według metryk testowych.
    quality_best = results.sort_values('CV R2', ascending=False).iloc[0]
    close = results[results['CV R2'] >= quality_best['CV R2'] - 0.02]
    green_choice = close.sort_values('CV czas [s]').iloc[0]
    print(f'Najwyższa jakość CV: {quality_best["Model"]} '
          f'(R²={quality_best["CV R2"]:.4f}, '
          f'RMSE={quality_best["CV RMSE"]:.4f}).')
    print(f'R² na zbiorze testowym: {quality_best["Test R2"]:.4f}.')
    print(f'Wariant oszczędniejszy obliczeniowo (do 0.02 R² od najlepszego): '
          f'{green_choice["Model"]} (CV czas={green_choice["CV czas [s]"]:.2f}s).')
    print('Green IT: krótszy czas jest tylko wskaźnikiem pośrednim. '
          'Rzeczywiste zużycie energii trzeba zmierzyć osobno.')
    print('Wnioski: modele liniowe są szybkim baseline; '
          'złożone modele mogą poprawiać R² kosztem czasu i zasobów.')
    print('Dane są obserwacyjne; wyniki nie dowodzą związku przyczynowego.')
    return str(quality_best['Model'])


def plots_and_importance(results, trained, selected, X_test, y_test):
    best_model = trained[selected]
    preds = best_model.predict(X_test)
    importance = explain_features(best_model, X_test, y_test)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    axes[0].scatter(y_test, preds, alpha=0.22, s=12)
    lo = min(y_test.min(), preds.min())
    hi = max(y_test.max(), preds.max())
    axes[0].plot([lo, hi], [lo, hi], 'r--', label='Idealnie')
    axes[0].set(xlabel='Rzeczywista cena', ylabel='Przewidziana cena',
                title=f'Predicted vs actual: {selected}')
    axes[0].legend()

    ordered = results.sort_values('CV R2')
    axes[1].barh(ordered['Model'], ordered['CV R2'])
    axes[1].set(xlabel='CV R²', title='Porównanie modeli (CV na train)')

    importance.iloc[::-1].plot.barh(ax=axes[2])
    axes[2].set(xlabel='Spadek R² po przetasowaniu',
                title=f'Feature importance: {selected}')
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle('Zadanie 20 - Wyniki modelowania')
    fig.tight_layout()
    plt.show()


def main():
    print('ZADANIE 20 - California Housing: kompletny projekt ML')
    df, target = load_dataset()
    eda(df, target)

    print('\n' + '=' * 72)
    print('KROK 2 - FEATURE ENGINEERING ORAZ PODZIAŁ DANYCH')
    print('=' * 72)
    X = feature_engineering(df.drop(columns=[target]))
    y = df[target]
    print('Nowe cechy: BedroomShare, RoomsPerBedroom, IncomePerOccupant')
    print(f'Cechy łącznie: {len(X.columns)}')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE,
    )
    print(f'Train: {len(X_train)}; test: {len(X_test)}')

    results, trained = benchmark(X_train, X_test, y_train, y_test)
    selected = report(results)
    plots_and_importance(results, trained, selected, X_test, y_test)


if __name__ == '__main__':
    main()
