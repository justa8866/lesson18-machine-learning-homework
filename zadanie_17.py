"""Zadanie 17. Wykrywanie anomalii w danych czujników IoT.

Dane czasowe z celowo dodanymi skokami temperatury. Porównanie
Isolation Forest i One-Class SVM: precision, recall, F1 + wizualizacja.
Uruchom: python zadanie_17.py
Wymagane: numpy, pandas, scikit-learn, matplotlib
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


def generate_sensor_data(n=1000, n_anomalies=30, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    temperature = (20 + 3.5 * np.sin(2 * np.pi * t / 24) + 0.002 * t +
                   rng.normal(0, 0.5, n))
    humidity = 55 - 4.0 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1.2, n)
    y_true = np.zeros(n, dtype=int)
    anomaly_indices = rng.choice(n, size=n_anomalies, replace=False)
    y_true[anomaly_indices] = 1
    # Nagłe, wyraźne wzrosty lub spadki temperatury.
    temperature[anomaly_indices] += rng.choice([-1, 1], n_anomalies) * rng.uniform(8, 12, n_anomalies)
    return pd.DataFrame({'Hour': t, 'Temperature': temperature, 'Humidity': humidity}), y_true


def main():
    df, y_true = generate_sensor_data()
    # Odchylenie od mediany lokalnej ogranicza wpływ cyklu dobowego.
    temp_median = df['Temperature'].rolling(window=25, center=True, min_periods=1).median()
    humidity_median = df['Humidity'].rolling(window=25, center=True, min_periods=1).median()
    features = pd.DataFrame({
        'Temperature residual': df['Temperature'] - temp_median,
        'Humidity residual': df['Humidity'] - humidity_median,
    })
    X = StandardScaler().fit_transform(features)
    # Algorytmy trenowane bez dostępu do prawdziwych etykiet.
    models = {
        'Isolation Forest': IsolationForest(
            contamination=0.03, n_estimators=150, random_state=42),
        'One-Class SVM': OneClassSVM(nu=0.03, gamma='scale', kernel='rbf'),
    }

    records = []
    predictions = {}
    for name, model in models.items():
        raw_preds = model.fit_predict(X)  # -1 = anomalia, +1 = obserwacja normalna
        y_pred = (raw_preds == -1).astype(int)
        predictions[name] = y_pred
        records.append({
            'Model': name,
            'Precision': precision_score(y_true, y_pred, zero_division=0),
            'Recall': recall_score(y_true, y_pred, zero_division=0),
            'F1': f1_score(y_true, y_pred, zero_division=0),
            'Wykryte anomalie': int(y_pred.sum()),
        })

    print('ZADANIE 17 - IoT: Isolation Forest vs One-Class SVM')
    print(f'Liczba pomiarów: {len(df)}, prawdziwe anomalie: {y_true.sum()}')
    print(pd.DataFrame(records).to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    winner = max(records, key=lambda row: row['F1'])
    print(f'Lepszy F1 na syntetycznych etykietach: {winner["Model"]}')
    print('W praktyce bez etykiet nie można obliczyć precision/recall wprost.')

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    panels = [('Prawdziwe anomalie', y_true)] + list(predictions.items())
    for ax, (title, labels) in zip(axes, panels):
        ax.plot(df['Hour'], df['Temperature'], color='steelblue', lw=1, label='Temperatura')
        selected = labels == 1
        ax.scatter(df.loc[selected, 'Hour'], df.loc[selected, 'Temperature'],
                   c='red', s=32, marker='x', label='Anomalie')
        ax.set(ylabel='Temperatura [°C]', title=title)
        ax.legend(loc='upper right')
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel('Godzina (kolejny pomiar)')
    fig.suptitle('Zadanie 17 - Wykrywanie skoków temperatury w IoT')
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
