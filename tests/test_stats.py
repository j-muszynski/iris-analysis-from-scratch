# Biblioteka statistics służy tu wyłącznie jako referencja do sprawdzenia własnych implementacji.
import csv
import math
import statistics
from pathlib import Path

import pytest

from main import knn_predict
from stats import Stats

stats = Stats()

DATA1 = Path(__file__).resolve().parent.parent / 'data' / 'data1' / 'data1.csv'
with open(DATA1, newline='') as f:
    IRIS_COLUMNS = [list(col) for col in zip(*[[float(v) for v in row[:4]] for row in csv.reader(f)])]

SAMPLES = [
    [1.0, 2.0, 3.0, 4.0],
    [5.0, 1.0, 4.0, 2.0, 3.0],
    [2.5, -1.0, 7.25, 0.0, 3.5, 3.5, 10.0],
] + IRIS_COLUMNS


@pytest.mark.parametrize('data', SAMPLES)
def test_average_matches_mean(data):
    assert stats.average(data) == pytest.approx(statistics.mean(data))


@pytest.mark.parametrize('data', SAMPLES)
def test_median(data):
    assert stats.median(data) == pytest.approx(statistics.median(data))


@pytest.mark.parametrize('data', SAMPLES)
def test_standard_deviation_is_sample_stdev(data):
    assert stats.standard_deviation(data) == pytest.approx(statistics.stdev(data))


@pytest.mark.parametrize('data', SAMPLES)
def test_quartiles_match_inclusive_method(data):
    q1, q2, q3 = statistics.quantiles(data, n=4, method='inclusive')
    assert stats.quantile(data, 0.25) == pytest.approx(q1)
    assert stats.quantile(data, 0.5) == pytest.approx(q2)
    assert stats.quantile(data, 0.75) == pytest.approx(q3)


def test_quantile_bounds():
    data = [3.0, 1.0, 2.0]
    assert stats.quantile(data, 0) == 1.0
    assert stats.quantile(data, 1) == 3.0
    with pytest.raises(ValueError):
        stats.quantile(data, 1.5)


@pytest.mark.parametrize('i, j', [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
def test_correlation_and_regression(i, j):
    x, y = IRIS_COLUMNS[i], IRIS_COLUMNS[j]
    assert stats.linear_correlation_coefficient(x, y) == pytest.approx(statistics.correlation(x, y))
    slope, intercept = stats.linear_regression(x, y)
    expected = statistics.linear_regression(x, y)
    assert slope == pytest.approx(expected.slope)
    assert intercept == pytest.approx(expected.intercept)


def test_zero_standard_deviation():
    assert stats.standard_deviation([5.0, 5.0, 5.0]) == 0.0
    assert math.isnan(stats.linear_correlation_coefficient([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))
    with pytest.raises(ZeroDivisionError):
        stats.linear_regression([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])
    assert stats.min_max_scale_column([4.0, 4.0]) == [0.0, 0.0]


def test_single_value_has_no_sample_stdev():
    with pytest.raises(ZeroDivisionError):
        stats.standard_deviation([1.0])


def test_empty_input():
    assert stats.dominant([]) == []
    assert stats.mean_vector([]) == []
    assert stats.min_max_scale_dataset([]) == []
    with pytest.raises(ZeroDivisionError):
        stats.average([])


def test_dominant_with_tie_returns_all_modes():
    assert stats.dominant([1, 2, 2, 3, 3]) == [2, 3]
    assert stats.dominant([7, 7, 1]) == [7]


def test_distances():
    assert stats.euclidean_distance([0, 0], [3, 4]) == 5.0
    assert stats.squared_euclidean_distance([0, 0], [3, 4]) == 25.0


def test_normalize_uses_train_min_max_only():
    train, test = stats.normalize_train_and_test([[0.0], [10.0]], [[5.0], [20.0]])
    assert train == [[0.0], [1.0]]
    assert test == [[0.5], [2.0]]


def test_knn_tie_reduces_k():
    train_x = [[1.0], [2.0], [10.0]]
    train_y = [0, 1, 1]
    # k=2: remis 0 i 1, więc k=1 i wygrywa najbliższy sąsiad (klasa 0)
    assert knn_predict(train_x, train_y, [0.0], 2) == 0
    # k=3: klasa 1 ma przewagę 2:1
    assert knn_predict(train_x, train_y, [0.0], 3) == 1


def test_knn_tie_reduces_k_more_than_once():
    train_x = [[1.0], [2.0], [3.0], [4.0]]
    train_y = [0, 1, 2, 2]
    # k=4: klasa 2 ma 2 głosy, wynik bez remisu
    assert knn_predict(train_x, train_y, [0.0], 4) == 2
    # k=3: remis 1:1:1, k=2: remis 1:1, k=1: klasa 0
    assert knn_predict(train_x, train_y, [0.0], 3) == 0
