"""Zadanie 14. Segmentacja 1000 klientów metodą RFM i K-Means.

RFM: Recency (mniej = lepiej), Frequency i Monetary (więcej = lepiej).
Dane syntetyczne. Nazwy segmentów wynikają z ich średnich RFM.
Uruchom: python zadanie_14.py
Wymagane: numpy, pandas, scikit-learn, matplotlib
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def generate_rfm(n_customers=1000, seed=42):
    rng = np.random.default_rng(seed)
    # Cztery profile do wygenerowania REALISTYCZNYCH danych (bez etykiet w KMeans).
    counts = rng.multinomial(n_customers, [0.20, 0.30, 0.25, 0.25])
    prototypes = [
        (20, 18, 3200),   # ostatnio aktywni, częste i duże zakupy
        (55, 11, 1300),   # lojalni klienci
        (240, 8, 2000),   # nieaktywni z historią zakupów
        (300, 2, 200),    # długo nieaktywni, mało zakupów
    ]
    blocks = []
    for n, (r, f, m) in zip(counts, prototypes):
        blocks.append(pd.DataFrame({
            'Recency': np.clip(rng.normal(r, 18 if r < 100 else 30, n), 1, 365).round(),
            'Frequency': np.clip(rng.normal(f, 2.0, n), 1, 50).round(),
            'Monetary': np.clip(rng.normal(m, max(m * 0.18, 40), n), 20, None).round(2),
        }))
    df = pd.concat(blocks, ignore_index=True)
    return df.iloc[rng.permutation(len(df))].reset_index(drop=True)


def assign_names(profiles):
    """Nadaj znaczące nazwy na podstawie średnich RFM, niezależnie od nr klastra."""
    recency_mid = profiles['Recency'].median()
    frequency_mid = profiles['Frequency'].median()
    monetary_mid = profiles['Monetary'].median()
    labels = {}
    used = {}

    for cluster, row in profiles.iterrows():
        recent = row['Recency'] <= recency_mid
        frequent = row['Frequency'] >= frequency_mid
        valuable = row['Monetary'] >= monetary_mid

        if recent and frequent and valuable:
            name = 'Champions'
        elif not recent and valuable:
            name = 'At Risk'
        elif not recent and not valuable:
            name = 'Hibernating'
        elif recent and frequent:
            name = 'Loyal Customers'
        elif recent and valuable:
            name = 'Potential Loyalists'
        else:
            name = 'Needs Attention'

        # Gdy optymalne k jest inne niż 4, nazwy nadal pozostają unikalne.
        used[name] = used.get(name, 0) + 1
        labels[cluster] = name if used[name] == 1 else f'{name} {used[name]}'
    return labels


def main():
    df = generate_rfm()
    features = ['Recency', 'Frequency', 'Monetary']
    scaler = StandardScaler()
    X = scaler.fit_transform(df[features])

    ks = list(range(2, 9))
    inertias, silhouettes = [], []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(X)
        inertias.append(model.inertia_)
        silhouettes.append(silhouette_score(X, labels, sample_size=800, random_state=42))

    best_k = ks[int(np.argmax(silhouettes))]
    print('ZADANIE 14 - Segmentacja RFM / K-Means')
    print(f'Liczba klientów: {len(df)}')
    print('k  Inertia     Silhouette')
    for k, inertia, sil in zip(ks, inertias, silhouettes):
        print(f'{k}  {inertia:9.1f}  {sil:.4f}')
    print(f'Wybrano k={best_k} na podstawie Silhouette; sprawdź łokieć na wykresie.')

    kmeans = KMeans(n_clusters=best_k, n_init=20, random_state=42)
    df['Cluster'] = kmeans.fit_predict(X)
    profile = df.groupby('Cluster')[features].mean().round(2)
    profile['Liczba klientów'] = df.groupby('Cluster').size()
    names = assign_names(profile)
    profile['Nazwa segmentu'] = pd.Series(names)
    df['Segment'] = df['Cluster'].map(names)
    print('\nProfile segmentów (średnie RFM):')
    print(profile.to_string())
    print('\nNazwy są porównawczymi etykietami opisowymi, nie prawdziwymi klasami.')

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    axes[0].plot(ks, inertias, 'o-')
    axes[0].axvline(best_k, color='gray', ls='--')
    axes[0].set(xlabel='k', ylabel='Inertia', title='Metoda łokcia')
    axes[1].plot(ks, silhouettes, 'o-', color='tab:green')
    axes[1].axvline(best_k, color='gray', ls='--')
    axes[1].set(xlabel='k', ylabel='Silhouette', title='Wybór k przez Silhouette')

    scatter = axes[2].scatter(df['Recency'], df['Monetary'], c=df['Cluster'],
                              cmap='tab10', s=12, alpha=0.65)
    centers = scaler.inverse_transform(kmeans.cluster_centers_)
    axes[2].scatter(centers[:, 0], centers[:, 2], c='black', s=140,
                    marker='X', label='Centroidy')
    axes[2].set(xlabel='Recency (dni)', ylabel='Monetary (PLN)',
                title='Segmenty RFM (rzut 2D)')
    axes[2].legend()
    fig.colorbar(scatter, ax=axes[2], label='Numer klastra')
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle('Zadanie 14 - Pełna segmentacja 1000 klientów')
    fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
