# Lekcja 18 — uczenie maszynowe

Praca domowa z Data Science: 20 zadań w Pythonie obejmujących klasyfikację,
regresję, klasteryzację, redukcję wymiarowości i ocenę modeli.
Każde zadanie znajduje się w osobnym pliku i można je uruchomić niezależnie.

## Uruchomienie

Wymagany jest Python oraz biblioteki wymienione w `requirements.txt`.
W terminalu, w katalogu repozytorium:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe zadanie_01.py
```

Aby uruchomić inne zadanie, zmień nazwę pliku w ostatnim poleceniu.
Skrypty wypisują wyniki w terminalu, a część z nich otwiera okna z wykresami.
Zadania 4 i 20 korzystają ze zbioru California Housing, który przy pierwszym
uruchomieniu wymaga pobrania z internetu.

## Lista zadań

| Nr | Plik | Temat |
| --- | --- | --- |
| 1 | [zadanie_01.py](zadanie_01.py) | Regresja logistyczna na zbiorze Iris |
| 2 | [zadanie_02.py](zadanie_02.py) | Porównanie trzech klasyfikatorów na Wine |
| 3 | [zadanie_03.py](zadanie_03.py) | Random Forest i macierz pomyłek dla Breast Cancer |
| 4 | [zadanie_04.py](zadanie_04.py) | Regresja liniowa dla California Housing |
| 5 | [zadanie_05.py](zadanie_05.py) | K-Means, metoda łokcia i centroidy |
| 6 | [zadanie_06.py](zadanie_06.py) | PCA i wizualizacja zbioru Digits |
| 7 | [zadanie_07.py](zadanie_07.py) | Walidacja krzyżowa Random Forest na Iris |
| 8 | [zadanie_08.py](zadanie_08.py) | Ważność cech w Random Forest na Wine |
| 9 | [zadanie_09.py](zadanie_09.py) | Pipeline ze standaryzacją, PCA i klasyfikatorem |
| 10 | [zadanie_10.py](zadanie_10.py) | Porównanie krzywych ROC i AUC |
| 11 | [zadanie_11.py](zadanie_11.py) | Klasteryzacja Iris i ocena liczby klastrów |
| 12 | [zadanie_12.py](zadanie_12.py) | Krzywe uczenia drzewa i Random Forest |
| 13 | [zadanie_13.py](zadanie_13.py) | Wykrywanie oszustw na niezbalansowanych danych |
| 14 | [zadanie_14.py](zadanie_14.py) | Segmentacja klientów metodą RFM i K-Means |
| 15 | [zadanie_15.py](zadanie_15.py) | VotingClassifier z pięcioma algorytmami |
| 16 | [zadanie_16.py](zadanie_16.py) | Wpływ hiperparametrów Random Forest |
| 17 | [zadanie_17.py](zadanie_17.py) | Wykrywanie anomalii w danych czujników IoT |
| 18 | [zadanie_18.py](zadanie_18.py) | Klasyfikacja wieloetykietowa |
| 19 | [zadanie_19.py](zadanie_19.py) | Automatyczne porównanie i ranking modeli |
| 20 | [zadanie_20.py](zadanie_20.py) | Kompletny projekt ML dla California Housing |
