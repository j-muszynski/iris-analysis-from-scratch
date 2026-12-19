from stats import Stats
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import random
import math
from pathlib import Path

# katalog projektu = rodzic katalogu src/
DATA_DIR = Path(__file__).resolve().parent.parent / 'data'

stats = Stats()


def finish_figure(figures_dir, name):
    # bez katalogu: okno z wykresem; z katalogiem: zapis do PNG
    if figures_dir is None:
        plt.show()
    else:
        plt.savefig(Path(figures_dir) / f'{name}.png', bbox_inches='tight')
        plt.close()


column_names = [
    'sepal_length',
    'sepal_width',
    'petal_length',
    'petal_width',
    'species',
]


def plot_linear_regression(
        x_data, y_data, x_label, y_label,
        point_color="blue", line_color="red", show_legend=True,
        figures_dir=None, name='task1_regression',
):
    if len(x_data) != len(y_data):
        raise ValueError("x_data and y_data must have the same length.")

    correlation_coefficient = stats.linear_correlation_coefficient(x_data, y_data)
    slope, intercept = stats.linear_regression(x_data, y_data)

    # tytuł z równaniem regresji liniowej
    sign = '+' if intercept >= 0 else '-'
    title_str = (
        f'r = {correlation_coefficient:.2f}; '
        f'y = {slope:.1f}x {sign} {abs(intercept):.1f}'
    )

    # wyznaczenie punktów skrajnych dla prostej regresji
    min_x = stats.min(x_data)
    max_x = stats.max(x_data)
    x_line = [min_x, max_x]
    y_line = [slope * x + intercept for x in x_line]

    # rysowanie wykresu punktowego oraz prostej regresji
    plt.figure(figsize=(4.5, 4.5))

    # punkty pomiarowe
    plt.scatter(x_data, y_data, color=point_color, s=90)

    # linia regresji
    plt.plot(x_line, y_line, color=line_color, linewidth=2)

    plt.title(title_str)
    plt.xlabel(x_label)
    plt.ylabel(y_label)

    # plt.tight_layout()
    finish_figure(figures_dir, name)


def draw_linear_regression_plots(data, figures_dir=None):
    plot_linear_regression(data['sepal_length'], data['sepal_width'], 'Długość Działki Kielicha (cm)',
                           'Szerokość Działki Kielicha (cm)',
                           figures_dir=figures_dir, name='task1_regression_sepal_length_sepal_width')
    plot_linear_regression(data['sepal_length'], data['petal_length'], 'Długość Działki Kielicha (cm)',
                           'Długość Płatka (cm)',
                           figures_dir=figures_dir, name='task1_regression_sepal_length_petal_length')
    plot_linear_regression(data['sepal_length'], data['petal_width'], 'Długość Działki Kielicha (cm)',
                           'Szerokość Płatka (cm)',
                           figures_dir=figures_dir, name='task1_regression_sepal_length_petal_width')
    plot_linear_regression(data['sepal_width'], data['petal_length'], 'Szerokość Działki Kielicha (cm)',
                           'Długość Płatka (cm)',
                           figures_dir=figures_dir, name='task1_regression_sepal_width_petal_length')
    plot_linear_regression(data['sepal_width'], data['petal_width'], 'Szerokość Działki Kielicha (cm)',
                           'Szerokość Płatka (cm)',
                           figures_dir=figures_dir, name='task1_regression_sepal_width_petal_width')
    plot_linear_regression(data['petal_length'], data['petal_width'], 'Długość Płatka (cm)', 'Szerokość Płatka (cm)',
                           figures_dir=figures_dir, name='task1_regression_petal_length_petal_width')


def histogram_plot(plot_data, title, x_desc, y_desc='Liczebność', step=0.5, custom_bins=None, y_step=10,
                   figures_dir=None, name='task1_hist'):
    # dopasowanie granic histogramu (początek na osi OX) do wielokrotności kroku
    if custom_bins is not None:
        bins = custom_bins
    else:
        min_val = stats.min(plot_data)
        max_val = stats.max(plot_data)
        start = stats.floor(min_val / step) * step
        stop = stats.ceiling(max_val / step) * step
        bins = stats.arange(start, stop + step, step)

    # narysowanie wykresu
    plt.figure(figsize=(7, 5))

    # counts to tablica z wysokościami słupków
    counts, _, _ = plt.hist(plot_data, bins=bins, edgecolor="black", color="blue")

    # znalezienie najwyższego słupka i zaokrąglenie w górę do wielokrotności y_step
    max_count = stats.max(counts)
    y_top = int(stats.ceiling(max_count / y_step) * y_step)

    # limit osi Y od 0 do wyznaczonej liczby
    plt.ylim(0, y_top)

    # ustawienie podziałki tak, żeby pokrywała się ze słupkami
    plt.xticks(bins)
    plt.title(title)
    plt.xlabel(x_desc)
    plt.ylabel(y_desc)

    finish_figure(figures_dir, name)


def draw_histograms(data, figures_dir=None):
    histogram_plot(data['sepal_length'].to_list(), 'Histogram długości Działki Kielicha', 'Długość (cm)',
                   figures_dir=figures_dir, name='task1_hist_sepal_length')
    histogram_plot(data['sepal_width'].to_list(), 'Histogram szerokości Działki Kielicha', 'Szerokość (cm)',
                   figures_dir=figures_dir, name='task1_hist_sepal_width')
    histogram_plot(data['petal_length'].to_list(), 'Histogram długości Płatka', 'Długość (cm)', 'Liczebność', 0.5,
                   custom_bins=stats.arange(1.0, 7.0 + 0.5, .5),
                   figures_dir=figures_dir, name='task1_hist_petal_length')
    histogram_plot(data['petal_width'].to_list(), 'Histogram szerokości Płatka', 'Szerokość (cm)',
                   figures_dir=figures_dir, name='task1_hist_petal_width')


def box_plot(setosa_plot, versicolor_plot, virginica_plot, width, height, step, title, y_desc,
             figures_dir=None, name='task1_box'):
    plt.figure(figsize=(width, height))

    plt.boxplot([setosa_plot, versicolor_plot, virginica_plot], tick_labels=['setosa', 'versicolor', 'virginica'])

    plt.title(title)
    plt.ylabel(y_desc)
    plt.xlabel('Gatunek')

    # dopasowanie granic wykresu do wartości pudełek (równe granice na osi OY)
    total = list(setosa_plot) + list(versicolor_plot) + list(virginica_plot)
    min_val = stats.min(total)
    max_val = stats.max(total)

    bottom = stats.floor(min_val / step - 1) * step
    top = stats.ceiling(max_val / step + 1) * step

    # położenie znaczników i etykiet na osi OY
    points = stats.arange(bottom, top + step, step)

    plt.yticks(points)
    plt.ylim(bottom, top)

    finish_figure(figures_dir, name)


def draw_box_plots(setosa, versicolor, virginica, figures_dir=None):
    box_plot(setosa["sepal_length"].to_list(), versicolor["sepal_length"].to_list(), virginica["sepal_length"].to_list(),
            8, 5, 1, 'Wykres pudełkowy długości Działki Kielicha ', 'Długość (cm)',
             figures_dir=figures_dir, name='task1_box_sepal_length')
    box_plot(setosa["sepal_width"].to_list(), versicolor["sepal_width"].to_list(), virginica["sepal_width"].to_list(), 5,
            5, 0.5, 'Wykres pudełkowy szerokości Działki Kielicha', 'Szerokość (cm)',
             figures_dir=figures_dir, name='task1_box_sepal_width')
    box_plot(setosa["petal_length"].to_list(), versicolor["petal_length"].to_list(), virginica["petal_length"].to_list(),
            5, 5, 1, 'Wykres pudełkowy długości Płatka', 'Długość (cm)',
             figures_dir=figures_dir, name='task1_box_petal_length')
    box_plot(setosa["petal_width"].to_list(), versicolor["petal_width"].to_list(), virginica["petal_width"].to_list(), 5,
            5, 0.5, 'Wykres pudełkowy szerokości Płatka', 'Szerokość (cm)',
             figures_dir=figures_dir, name='task1_box_petal_width')


def size_table(setosa, versicolor, virginica):
    setosa_size = len(setosa)
    versicolor_size = len(versicolor)
    virginica_size = len(virginica)
    total_size = setosa_size + versicolor_size + virginica_size
    print(f"Setosa: {setosa_size} ({round(100 * setosa_size / total_size, 1)}%)")
    print(f"Versicolor: {versicolor_size} ({round(100 * versicolor_size / total_size, 1)}%)")
    print(f"Virginica: {virginica_size} ({round(100 * virginica_size / total_size, 1)}%)")
    print(f"Razem: {total_size} ({round(100 * total_size / total_size, 1)}%)")


def characteristics_table(data):
    sepal_length = data["sepal_length"].to_list()
    sepal_width = data["sepal_width"].to_list()
    petal_length = data["petal_length"].to_list()
    petal_width = data["petal_width"].to_list()

    # ----- MINIMUM VALUES ----
    print('----- MINIMUM VALUES -----')
    print(f"{stats.min(sepal_length):.2f}")
    print(f"{stats.min(sepal_width):.2f}")
    print(f"{stats.min(petal_length):.2f}")
    print(f"{stats.min(petal_width):.2f}")
    print()

    # ----- AVERAGE VALUES ----
    print('----- AVERAGE VALUES -----')
    print(f"{stats.average(sepal_length):.2f} +/- ({stats.standard_deviation(sepal_length):.2f})")
    print(f"{stats.average(sepal_width):.2f} +/- ({stats.standard_deviation(sepal_width):.2f})")
    print(f"{stats.average(petal_length):.2f} +/- ({stats.standard_deviation(petal_length):.2f})")
    print(f"{stats.average(petal_width):.2f} +/- ({stats.standard_deviation(petal_width):.2f})")
    print()

    # ----- MEDIAN ----
    print('----- MEDIAN (Q1 - Q3) -----')
    print(
        f"{stats.median(sepal_length):.2f} ({stats.quantile(sepal_length, 0.25):.2f} - {stats.quantile(sepal_length, 0.75):.2f})")
    print(f"{stats.median(sepal_width):.2f} ({stats.quantile(sepal_width, 0.25):.2f} - {stats.quantile(sepal_width, 0.75):.2f})")
    print(
        f"{stats.median(petal_length):.2f} ({stats.quantile(petal_length, 0.25):.2f} - {stats.quantile(petal_length, 0.75):.2f})")
    print(f"{stats.median(petal_width):.2f} ({stats.quantile(petal_width, 0.25):.2f} - {stats.quantile(petal_width, 0.75):.2f})")
    print()

    # ----- MAXIMUM VALUES ----
    print('----- MAXIMUM VALUES -----')
    print(f"{stats.max(sepal_length):.2f}")
    print(f"{stats.max(sepal_width):.2f}")
    print(f"{stats.max(petal_length):.2f}")
    print(f"{stats.max(petal_width):.2f}")
    print()


def task1(figures_dir=None):
    file_path = DATA_DIR / 'data1' / 'data1.csv'
    while True:
        try:
            data = pd.read_csv(file_path, header=None, names=column_names)
            break
        except FileNotFoundError:
            print(f'Nie znaleziono pliku pod ścieżką: {file_path}')
            file_path = input('Podaj poprawną ścieżkę do pliku CSV: ').strip()

    setosa = data[data["species"] == 0]
    versicolor = data[data["species"] == 1]
    virginica = data[data["species"] == 2]

    size_table(setosa, versicolor, virginica)
    characteristics_table(data)
    draw_box_plots(setosa, versicolor, virginica, figures_dir)
    draw_histograms(data, figures_dir)
    draw_linear_regression_plots(data, figures_dir)


def run_kmeans(k, data_normalized, rng, max_iters=100):
    # liczba wektorów
    num_points = len(data_normalized)

    # losowe położenie początkowe centroidów
    initial_indices = rng.sample(range(num_points), k)
    centroids = [data_normalized[i][:] for i in initial_indices]

    # tablica: do którego klastra należy punkt (na start wszystkie -1)
    assignments = [-1] * num_points

    for iteration in range(max_iters):
        changed = False

        # przejście przez punkty i przypisanie do najbliższego centroidu
        for i in range(num_points):
            min_dist = math.inf
            closest_centroid = -1

            # odległość między punktem a centroidem
            for c_idx in range(k):
                dist = stats.euclidean_distance(data_normalized[i], centroids[c_idx])
                # który najbliżej
                if dist < min_dist:
                    min_dist = dist
                    closest_centroid = c_idx

            if assignments[i] != closest_centroid:
                changed = True
                assignments[i] = closest_centroid

        # żaden punkt nie zmienił klastra: stop
        if not changed:
            break

        # obliczanie nowych centroidów klastrów
        for c_idx in range(k):
            cluster_points = [data_normalized[i] for i in range(num_points) if assignments[i] == c_idx]
            if cluster_points:
                centroids[c_idx] = stats.mean_vector(cluster_points)

    # obliczenie WCSS
    wcss = stats.calculate_wcss(data_normalized, centroids, assignments)
    return centroids, assignments, iteration + 1, wcss


def task2(seed=42, figures_dir=None):
    # jeden generator na całe zadanie: kolejne wywołania run_kmeans dostają różne punkty startowe
    rng = random.Random(seed)

    # wczytywanie pliku
    column_names_task2 = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
    file_path_task2 = DATA_DIR / 'data2' / 'data2.csv'

    while True:
        try:
            df = pd.read_csv(file_path_task2, header=None, names=column_names_task2)
            break
        except FileNotFoundError:
            print(f'Nie znaleziono pliku pod ścieżką: {file_path_task2}')
            file_path_task2 = input('Podaj poprawną ścieżkę do pliku CSV (Zadanie 2): ').strip()

    # wczytanie cech bez gatunku irysa
    features_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    original_data = df[features_cols].values.tolist()

    # skalowanie wartości do zakresu 0–1
    normalized_data = stats.min_max_scale_dataset(original_data)

    print("\n--- WYKRESY - k=3 ---")
    k_target = 3

    # wywołanie algorytmu
    centroids_k3, assignments_k3, iters_k3, wcss_k3 = run_kmeans(k_target, normalized_data, rng)

    colors = ['red', 'green', 'blue']
    point_colors = [colors[assignment] for assignment in assignments_k3]

    original_mins = [stats.min([row[i] for row in original_data]) for i in range(4)]
    original_maxs = [stats.max([row[i] for row in original_data]) for i in range(4)]

    denormalized_centroids = []
    for centroid in centroids_k3:
        denorm_c = []
        for i in range(4):
            val = centroid[i] * (original_maxs[i] - original_mins[i]) + original_mins[i]
            denorm_c.append(val)
        denormalized_centroids.append(denorm_c)

    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

    pl_labels = [
        'Długość działki kielicha [cm]',
        'Szerokość działki kielicha [cm]',
        'Długość płatka [cm]',
        'Szerokość płatka [cm]'
    ]

    # jedna figura z 6 wykresami
    plt.figure(figsize=(15, 10))
    for i, (f1, f2) in enumerate(pairs):
        plt.subplot(2, 3, i + 1)

        # oryginalne (nieznormalizowane) dane do wyświetlenia na osiach
        x_vals = [pt[f1] for pt in original_data]
        y_vals = [pt[f2] for pt in original_data]

        plt.scatter(x_vals, y_vals, c=point_colors, edgecolor='k', s=50)

        # naniesienie centroidów na wykresy
        c_x = [c[f1] for c in denormalized_centroids]
        c_y = [c[f2] for c in denormalized_centroids]
        plt.scatter(c_x, c_y, c=colors[:len(denormalized_centroids)], marker='D', s=130, edgecolor='black',
                    linewidth=1.5, zorder=3)

        plt.xlabel(pl_labels[f1])
        plt.ylabel(pl_labels[f2])

    plt.tight_layout()
    finish_figure(figures_dir, 'task2_clusters_k3')

    print("\n--- ZESTAWIENIE KLASTRÓW (k od 2 do 10) ---")

    # historia wyników
    k_values = list(range(2, 11))
    wcss_values = []
    iters_values = []

    # wielokrotne grupowanie
    for k in k_values:
        _, _, iterations, wcss = run_kmeans(k, normalized_data, rng)
        wcss_values.append(wcss)
        iters_values.append(iterations)
        print(f"k = {k:2} | Iteracje: {iterations:3} | WCSS: {wcss:.4f}")

    # wykres liczby iteracji w zależności od k
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, iters_values, marker='o', linestyle='-', color='orange')
    plt.title('Zależność liczby iteracji algorytmu od liczby klastrów')
    plt.xlabel('Liczba klastrów')
    plt.ylabel('Liczba iteracji')
    plt.grid(True, linestyle='--', alpha=0.7)
    finish_figure(figures_dir, 'task2_iterations')

    # wykres WCSS w zależności od liczby klastrów
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, wcss_values, marker='o', linestyle='-', color='b')
    plt.title('Zależność wartości WCSS od liczby klastrów')
    plt.xlabel('Liczba klastrów')
    plt.ylabel('WCSS')
    plt.grid(True, linestyle='--', alpha=0.7)
    finish_figure(figures_dir, 'task2_wcss')


species_names = {
    0: 'setosa',
    1: 'versicolor',
    2: 'virginica',
}


def draw_bar_plot(k_values, accuracies, title, figures_dir=None, name='task3_accuracy'):
    plt.figure(figsize=(8, 5))

    plt.bar(k_values, accuracies, color='blue', edgecolor='black')

    min_val = stats.min(accuracies)
    max_val = stats.max(accuracies)

    bottom = round(min_val - 3)
    top = round(max_val + 1)

    plt.ylim(bottom, top)
    plt.yticks(stats.arange(bottom, top, 1))

    plt.xticks(k_values)
    plt.title(title)
    plt.xlabel('Wartość k')
    plt.ylabel('Dokładność [%]')

    finish_figure(figures_dir, name)


def knn_predict(train_x, train_y, test_point, k):
    # krok 1: obliczenie odległości
    distances = []
    for i in range(len(train_x)):
        dist = stats.euclidean_distance(test_point, train_x[i])
        distances.append((dist, train_y[i]))

    # krok 2: wybór sąsiadów
    distances.sort(key=lambda x: x[0])

    # krok 3: głosowanie (przy remisie k zmniejszane o 1)
    current_k = k
    while current_k > 0:
        top_k_labels = []
        for i in range(current_k):
            top_k_labels.append(distances[i][1])

        dom = stats.dominant(top_k_labels)

        if len(dom) == 1:
            return dom[0]
        else:
            # remis
            current_k -= 1

    return distances[0][1]


def evaluate_model(train_x, train_y, test_x, test_y, k):
    correct_predictions = 0
    predictions = []

    for i in range(len(test_x)):
        pred_label = knn_predict(train_x, train_y, test_x[i], k)
        predictions.append(pred_label)
        if pred_label == test_y[i]:
            correct_predictions += 1

    accuracy = (correct_predictions / len(test_x)) * 100
    return accuracy, predictions


def print_confusion_matrix(actual, predicted):
    classes = []
    for label in actual:
        if label not in classes:
            classes.append(label)
    for label in predicted:
        if label not in classes:
            classes.append(label)
    classes.sort()

    # pusta macierz pomyłek
    matrix = []
    for _ in range(len(classes)):
        row = []
        for _ in range(len(classes)):
            row.append(0)
        matrix.append(row)

    # zliczanie pomyłek
    for a, p in zip(actual, predicted):
        row_idx = classes.index(a)
        col_idx = classes.index(p)
        matrix[row_idx][col_idx] += 1

    header = "Rzeczywista \\ Przewidywana"
    print(f"{header:>28}", end=" | ")
    for c in classes:
        label_name = species_names.get(c, str(c))
        print(f"{label_name:>12}", end=" | ")
    print("\n" + "-" * 75)

    for i in range(len(classes)):
        label_name = species_names.get(classes[i], str(classes[i]))
        print(f"{label_name:>28}", end=" | ")
        for j in range(len(classes)):
            print(f"{matrix[i][j]:>12}", end=" | ")
        print()
    print()

def run_experiment_for_subset(train_x_full, train_y, test_x_full, test_y, feature_indices, subset_name,
                              figures_dir=None, file_suffix='subset'):
    # wybór interesujących nas cech (np. 0 i 1)
    train_x = stats.extract_features(train_x_full, feature_indices)
    test_x = stats.extract_features(test_x_full, feature_indices)

    scaled_train_x, scaled_test_x = stats.normalize_train_and_test(train_x, test_x)

    accuracies = []
    k_values = []
    best_k = 1
    best_acc = -1
    best_predictions = []

    # testujemy k od 1 do 15 i zapisujemy najlepszy wariant
    for k in range(1, 16):
        acc, preds = evaluate_model(scaled_train_x, train_y, scaled_test_x, test_y, k)
        accuracies.append(acc)
        k_values.append(k)

        if acc > best_acc:
            best_acc = acc
            best_k = k
            best_predictions = preds

    print(f"\n--- Eksperyment dla: {subset_name} ---")
    print(f"Najlepsze k = {best_k} ze skutecznością {best_acc:.2f}%")
    print("Macierz pomyłek dla najlepszego k:")
    print_confusion_matrix(test_y, best_predictions)

    draw_bar_plot(k_values, accuracies, f"Dokładność klasyfikacji k-NN – {subset_name}",
                  figures_dir, f'task3_accuracy_{file_suffix}')


def task3(figures_dir=None):
    column_names_task3 = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
    train_path = DATA_DIR / 'data3' / 'data3_train.csv'
    while True:
        try:
            df_train = pd.read_csv(train_path, header=None, names=column_names_task3)
            break
        except FileNotFoundError:
            print(f'Nie znaleziono pliku pod ścieżką: {train_path}')
            train_path = input('Podaj poprawną ścieżkę do pliku CSV treningowego (Zadanie 3): ').strip()

    test_path = DATA_DIR / 'data3' / 'data3_test.csv'
    while True:
        try:
            df_test = pd.read_csv(test_path, header=None, names=column_names_task3)
            break
        except FileNotFoundError:
            print(f'Nie znaleziono pliku pod ścieżką: {test_path}')
            test_path = input('Podaj poprawną ścieżkę do pliku CSV testowego (Zadanie 3): ').strip()

    features_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    train_x_full = df_train[features_cols].values.tolist()
    train_y = df_train['species'].tolist()
    test_x_full = df_test[features_cols].values.tolist()
    test_y = df_test['species'].tolist()

    # wszystkie zestawy cech wymagane w zadaniu
    feature_subsets = [
        ([0, 1, 2, 3], "Wszystkie 4 cechy", 'all_features'),
        ([0, 1], "Długość i szerokość działki kielicha", 'sepal_length_sepal_width'),
        ([0, 2], "Długość działki kielicha i długość płatka", 'sepal_length_petal_length'),
        ([0, 3], "Długość działki kielicha i szerokość płatka", 'sepal_length_petal_width'),
        ([1, 2], "Szerokość działki kielicha i długość płatka", 'sepal_width_petal_length'),
        ([1, 3], "Szerokość działki kielicha i szerokość płatka", 'sepal_width_petal_width'),
        ([2, 3], "Długość i szerokość płatka", 'petal_length_petal_width')
    ]

    for indices, name, file_suffix in feature_subsets:
        run_experiment_for_subset(train_x_full, train_y, test_x_full, test_y, indices, name,
                                  figures_dir, file_suffix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Analiza zbioru irysów: statystyki, k-średnich, k-NN.')
    parser.add_argument('--task', choices=['1', '2', '3'],
                        help='numer zadania; bez tej opcji program wyświetla menu')
    parser.add_argument('--seed', type=int, default=42, help='ziarno generatora dla k-średnich (domyślnie 42)')
    parser.add_argument('--save-figures', metavar='KATALOG',
                        help='zapisz wykresy jako PNG w podanym katalogu zamiast je wyświetlać')
    args = parser.parse_args()

    figures_dir = args.save_figures
    if figures_dir is not None:
        Path(figures_dir).mkdir(parents=True, exist_ok=True)

    if args.task is not None:
        choice = args.task
    else:
        print("Wybierz zadanie do uruchomienia:")
        print("1. Zadanie 1 (Analiza struktury i współzależności)")
        print("2. Zadanie 2 (Klasteryzacja - metoda k-średnich)")
        print("3. Zadanie 3 (Klasyfikacja - metoda k-NN)")

        choice = input("Twój wybór (1, 2 lub 3): ").strip()

    if choice == '1':
        task1(figures_dir)
    elif choice == '2':
        task2(args.seed, figures_dir)
    elif choice == '3':
        task3(figures_dir)
    else:
        print("Nieprawidłowy wybór.")