# Analiza zbioru irysów: statystyki, k-średnich i k-NN

Analiza klasycznego zbioru irysów: statystyki opisowe, korelacja i regresja liniowa, grupowanie
metodą k-średnich oraz klasyfikacja metodą k najbliższych sąsiadów. Wszystkie wzory i oba algorytmy
są zaimplementowane od podstaw w czystym Pythonie, bez NumPy i scikit-learn. Biblioteka pandas
służy tylko do wczytania plików CSV, a matplotlib do rysowania wykresów.

Projekt powstał w ramach przedmiotu „Komputerowa Analiza Danych” na Politechnice Łódzkiej
w roku akademickim 2025/2026.

## Zadania

Każdy irys jest opisany czterema cechami (w centymetrach): długością i szerokością działki kielicha
oraz długością i szerokością płatka. Zbiór zawiera trzy gatunki: setosa, versicolor i virginica.

1. **Statystyki i współzależności.** Program liczy, ile jest okazów każdego gatunku, oraz dla każdej
   cechy minimum, średnią z odchyleniem standardowym, medianę z pierwszym i trzecim kwartylem
   i maksimum. Rysuje histogram każdej cechy, wykresy pudełkowe cech w podziale na gatunki
   i wykresy rozrzutu dla wszystkich sześciu par cech z prostą regresji i współczynnikiem
   korelacji Pearsona w tytule.
2. **Grupowanie metodą k-średnich.** Dane bez etykiet gatunków są normalizowane do przedziału
   [0, 1] i grupowane. Dla k = 3 program rysuje sześć wykresów par cech z punktami pokolorowanymi
   według klastra i centroidami (w oryginalnych jednostkach). Następnie grupuje dane dla
   k = 2..10 i pokazuje liczbę iteracji oraz WCSS w zależności od k.
3. **Klasyfikacja metodą k-NN.** Klasyfikator uczy się na zbiorze treningowym i jest oceniany
   na testowym dla k = 1..15. Eksperyment powtarza się dla wszystkich czterech cech i dla każdej
   z sześciu par cech. Dla każdego zestawu program podaje najlepsze k, jego dokładność i macierz
   pomyłek oraz rysuje wykres słupkowy dokładności w zależności od k.

## Co zaimplementowano od podstaw

Wzory są w klasie `Stats` w pliku `src/stats.py`, algorytmy k-średnich i k-NN w `src/main.py`.
W obliczeniach kod korzysta tylko z prostych elementów języka i biblioteki standardowej, takich
jak `sorted`, `list.sort`, `math.sqrt`, `math.inf` i generator `random.Random`. Wyjątkiem są
rysunki: `plt.hist` i `plt.boxplot` z matplotlib same zliczają słupki histogramu i wyznaczają
kwartyle pudełek. Liczby w tabelach programu pochodzą z własnych funkcji.

Oznaczenia: $x_1, \dots, x_n$ to próba, $x_{(1)} \le \dots \le x_{(n)}$ to próba posortowana,
$\bar{x}$ to średnia.

- `average`: średnia arytmetyczna, $\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i$.
- `median`: środkowy element posortowanej próby, a dla parzystego $n$ średnia dwóch środkowych.
- `quantile(array, p)`: kwantyl rzędu $p$ z interpolacją liniową między sąsiednimi elementami
  posortowanej próby. Dla $h = p(n-1)$ i $j = \lfloor h \rfloor$ (indeksy od zera):

  ```math
  Q(p) = x_{(j)} + (h - j)\,\bigl(x_{(j+1)} - x_{(j)}\bigr)
  ```

  Odpowiada to `statistics.quantiles(..., method='inclusive')`.
- `standard_deviation`: odchylenie standardowe z próby (z $n-1$ w mianowniku),
  $s = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})^2}$.
- `min`, `max`: wartość najmniejsza i największa, wyznaczane jednym przejściem po danych.
- `dominant`: wszystkie wartości o największej liczbie wystąpień (przy remisie lista ma więcej
  niż jeden element).
- `linear_correlation_coefficient`: współczynnik korelacji Pearsona:

  ```math
  r = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_i (x_i - \bar{x})^2 \sum_i (y_i - \bar{y})^2}}
  ```

  Gdy jedna ze zmiennych jest stała, funkcja zwraca `nan`.
- `linear_regression`: prosta regresji $y = ax + b$ metodą najmniejszych kwadratów, z
  $a = r \frac{s_y}{s_x}$ oraz $b = \bar{y} - a\bar{x}$.
- `euclidean_distance` i `squared_euclidean_distance`: odległość euklidesowa
  $d(\mathbf{u}, \mathbf{v}) = \sqrt{\sum_j (u_j - v_j)^2}$ i jej kwadrat.
- `min_max_scale_column`, `min_max_scale_dataset`: normalizacja min-max każdej kolumny,
  $x' = \frac{x - \min}{\max - \min}$; stała kolumna przechodzi na same zera.
- `normalize_train_and_test` i `scale_rows`: ta sama normalizacja w k-NN, ale $\min$ i $\max$
  każdej cechy są liczone tylko ze zbioru treningowego i stosowane do obu zbiorów. Wartości
  testowe mogą więc wyjść poza [0, 1].
- `mean_vector`: średnia wektorów, czyli nowy centroid klastra.
- `calculate_wcss`: suma kwadratów odległości punktów od centroidów ich klastrów:

  ```math
  \mathrm{WCSS} = \sum_{c=1}^{k}\ \sum_{\mathbf{x} \in C_c} \| \mathbf{x} - \mathbf{\mu}_c \|^2
  ```

- `floor`, `ceiling`, `arange`: zaokrąglenia i ciąg liczb używane do ustawiania przedziałów
  histogramów i podziałek na osiach.

Algorytmy w `src/main.py`:

- `run_kmeans`: k-średnich. Początkowe centroidy to $k$ różnych punktów wylosowanych ze zbioru.
  W każdej iteracji punkt trafia do najbliższego centroidu (odległość euklidesowa), a centroid
  jest zastępowany średnią swoich punktów; pusty klaster zachowuje poprzedni centroid.
  **Warunek stopu:** żaden punkt nie zmienił klastra albo osiągnięto 100 iteracji. Podawana
  liczba iteracji obejmuje ostatnią iterację, w której nic się nie zmieniło.
- `knn_predict`: k-NN. Odległości do wszystkich punktów treningowych są sortowane, a $k$
  najbliższych sąsiadów głosuje. **Remis** (kilka klas z tą samą największą liczbą głosów) jest
  rozstrzygany przez zmniejszenie $k$ o 1 i ponowne głosowanie, aż do skutku; przy $k = 1$ decyduje
  najbliższy sąsiad.
- `run_experiment_for_subset`: przy równej dokładności za najlepsze uznawane jest najmniejsze k.

## Wyniki

Liczby poniżej pochodzą z uruchomienia `python src/main.py --task N` (Python 3.12.16).

### Zadanie 1: statystyki opisowe

| Gatunek | Liczebność | Udział |
|---|---:|---:|
| setosa | 50 | 33.3% |
| versicolor | 50 | 33.3% |
| virginica | 50 | 33.3% |
| razem | 150 | 100.0% |

| Cecha [cm] | Minimum | Średnia (± odch. std.) | Mediana (Q1–Q3) | Maksimum |
|---|---:|---:|---:|---:|
| długość działki kielicha | 4.30 | 5.84 (± 0.83) | 5.80 (5.10–6.40) | 7.90 |
| szerokość działki kielicha | 2.00 | 3.06 (± 0.44) | 3.00 (2.80–3.30) | 4.40 |
| długość płatka | 1.00 | 3.76 (± 1.77) | 4.35 (1.60–5.10) | 6.90 |
| szerokość płatka | 0.10 | 1.20 (± 0.76) | 1.30 (0.30–1.80) | 2.50 |

| Histogram | Wykres pudełkowy |
|---|---|
| ![Histogram długości płatka](docs/img/task1_hist_petal_length.png) | ![Wykres pudełkowy długości płatka](docs/img/task1_box_petal_length.png) |
| ![Histogram szerokości działki kielicha](docs/img/task1_hist_sepal_width.png) | ![Wykres pudełkowy szerokości działki kielicha](docs/img/task1_box_sepal_width.png) |

Wykresy rozrzutu z prostą regresji (w tytule $r$ i równanie prostej):

| Długość i szerokość płatka | Długość i szerokość działki kielicha |
|---|---|
| ![Regresja: długość i szerokość płatka](docs/img/task1_regression_petal_length_petal_width.png) | ![Regresja: długość i szerokość działki kielicha](docs/img/task1_regression_sepal_length_sepal_width.png) |

### Zadanie 2: k-średnich (ziarno 42)

Wszystkie uruchomienia korzystają z jednego generatora `random.Random(42)`. Wykres dla k = 3
pochodzi z pierwszego uruchomienia, a każdy wiersz tabeli to kolejne, osobne uruchomienie.

| k | Iteracje | WCSS |
|---:|---:|---:|
| 2 | 6 | 12.1278 |
| 3 | 8 | 10.8923 |
| 4 | 13 | 6.2244 |
| 5 | 10 | 4.6009 |
| 6 | 8 | 4.4258 |
| 7 | 7 | 3.9112 |
| 8 | 9 | 3.4140 |
| 9 | 6 | 3.0830 |
| 10 | 11 | 3.3230 |

![Klastry dla k = 3 na wykresach par cech](docs/img/task2_clusters_k3.png)

![WCSS w zależności od k](docs/img/task2_wcss.png)

**Uwaga o losowej inicjalizacji.** Algorytm startuje raz, z losowo wybranych punktów, i zbiega do
minimum lokalnego, które nie musi być najlepsze. Przy ziarnie 42 widać to w dwóch miejscach:

- Na wykresie dla k = 3 setosa jest podzielona na dwa klastry (czerwony i zielony), a versicolor
  i virginica tworzą jeden klaster (niebieski).
- W tabeli WCSS dla k = 3 jest niewiele mniejsze niż dla k = 2 i wyraźnie większe niż dla k = 4,
  co sugeruje podobnie słaby podział. WCSS dla k = 10 jest też większe niż dla k = 9.

Ponieważ k-średnich z losową inicjalizacją może utknąć w minimum lokalnym, WCSS nie musi maleć
monotonicznie wraz z k; w praktyce uruchamia się algorytm wielokrotnie i wybiera podział
o najmniejszym WCSS albo stosuje inicjalizację k-means++. Ten projekt robi jedno uruchomienie
dla każdego k, a inne ziarno (`--seed`) daje inne wyniki.

### Zadanie 3: k-NN (k = 1..15)

Zbiór treningowy ma 105 próbek (po 35 z każdego gatunku), testowy 45 (po 15).

| Zestaw cech | Najlepsze k | Dokładność |
|---|---:|---:|
| wszystkie 4 cechy | 7 | 100.00% |
| długość i szerokość działki kielicha | 4 | 84.44% |
| długość działki kielicha i długość płatka | 11 | 100.00% |
| długość działki kielicha i szerokość płatka | 5 | 97.78% |
| szerokość działki kielicha i długość płatka | 5 | 100.00% |
| szerokość działki kielicha i szerokość płatka | 3 | 97.78% |
| długość i szerokość płatka | 1 | 100.00% |

Macierz pomyłek dla wszystkich 4 cech i k = 7 (wiersze: gatunek rzeczywisty, kolumny: przewidywany):

| | setosa | versicolor | virginica |
|---|---:|---:|---:|
| **setosa** | 15 | 0 | 0 |
| **versicolor** | 0 | 15 | 0 |
| **virginica** | 0 | 0 | 15 |

![Dokładność k-NN dla wszystkich 4 cech](docs/img/task3_accuracy_all_features.png)

## Uruchomienie

Wymagania: Python 3 (projekt sprawdzono na Pythonie 3.12.16), pandas 3.1.2 i matplotlib 3.11.2.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Przykłady:

```bash
python src/main.py                                    # menu z wyborem zadania
python src/main.py --task 1                           # zadanie 1 bez menu
python src/main.py --task 2 --seed 7                  # k-średnich z innym ziarnem (domyślnie 42)
python src/main.py --task 3 --save-figures docs/img   # zapis wykresów do PNG zamiast okien
python src/main.py --help
```

Program można uruchomić z dowolnego katalogu: ścieżki do danych są liczone względem pliku
`src/main.py`. Jeśli pliku z danymi nie ma, program pyta o ścieżkę do niego.

Testy porównują własne funkcje z modułem `statistics` z biblioteki standardowej (używanym tylko
w testach) i sprawdzają rozstrzyganie remisów w k-NN:

```bash
pip install -r requirements-dev.txt
pytest
```

## Struktura katalogów

```
.
├── data/
│   ├── data1/data1.csv            # zadanie 1: 4 cechy i gatunek
│   ├── data2/data2.csv            # zadanie 2: 4 cechy, bez gatunku
│   └── data3/
│       ├── data3_train.csv        # zadanie 3: zbiór treningowy
│       └── data3_test.csv         # zadanie 3: zbiór testowy
├── docs/img/                      # wykresy użyte w README
├── src/
│   ├── main.py                    # zadania 1–3, k-średnich, k-NN, wykresy, menu i argumenty
│   └── stats.py                   # klasa Stats: wzory statystyczne od podstaw
├── tests/test_stats.py
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
└── LICENSE
```

## Dane

Zbiór irysów (R. A. Fisher, 1936) pochodzi z UCI Machine Learning Repository, strona zbioru:
<https://archive.ics.uci.edu/dataset/53/iris>, licencja CC BY 4.0. Cytowanie:

> Fisher, R. (1936). Iris [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C56C76

Gatunki są zakodowane liczbami: 0 – setosa, 1 – versicolor, 2 – virginica.

Pliki `data2` i `data3` to wersje zmodyfikowane na potrzeby zajęć: `data2.csv` zawiera te same
150 pomiarów bez kolumny gatunku, a `data3` to podział tych pomiarów na zbiór treningowy
(105 próbek) i testowy (45 próbek).

## Autor

[Jakub Muszyński](https://github.com/j-muszynski)

## Licencja

MIT, zob. plik [LICENSE](LICENSE).
