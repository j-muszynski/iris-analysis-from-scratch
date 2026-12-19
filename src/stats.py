import math

class Stats:

    def linear_regression(self, x_data, y_data):
        if len(x_data) != len(y_data):
            raise ValueError("x_data and y_data must have the same length.")

        mean_x = self.average(x_data)
        mean_y = self.average(y_data)

        std_x = self.standard_deviation(x_data)
        std_y = self.standard_deviation(y_data)

        if std_x == 0:
            raise ZeroDivisionError(
                "Cannot compute regression line: standard deviation of X is zero."
            )

        # współczynnik korelacji (r)
        r = self.linear_correlation_coefficient(x_data, y_data)

        # współczynnik kierunkowy: a = r * (std_y / std_x)
        slope = r * (std_y / std_x)

        # wyraz wolny: b = mean_y - a * mean_x
        intercept = mean_y - slope * mean_x

        return slope, intercept

    def arange(self, start, stop=None, step=1.0):
        if stop is None:
            stop = start
            start = 0.0

        if step == 0:
            raise ValueError("Step cannot be zero.")

        result = []
        current = start

        if step > 0:
            while current < stop - 1e-9:
                result.append(round(current, 6))
                current += step
        else:
            while current > stop + 1e-9:
                result.append(round(current, 6))
                current += step

        return result

    def floor(self, x):
        i = int(x)
        if x < 0 and x != i:
            return i - 1
        return i

    def ceiling(self, x):
        i = int(x)
        if x > 0 and x != i:
            return i + 1
        return i

    def quantile(self, array, p):
        if not (0 <= p <= 1): raise ValueError("p has to belong to [0, 1]!")

        sorted_array = sorted(array)
        n = len(sorted_array)

        pos = p * (n - 1)
        bottom_idx = int(pos)
        top_idx = bottom_idx + 1
        fraction = pos - bottom_idx

        if top_idx >= n:
            return sorted_array[bottom_idx]

        bottom_value = sorted_array[bottom_idx]
        top_value = sorted_array[top_idx]

        return bottom_value + fraction * (top_value - bottom_value)

    def min(self, array):
        minimum = math.inf
        for val in array:
            if val < minimum: minimum = val
        return minimum

    def max(self, array):
        maximum = -math.inf
        for val in array:
            if val > maximum: maximum = val
        return maximum

    def median(self, array):
        sorted_array = sorted(array)
        n = len(sorted_array)
        mid = n // 2

        if n % 2 == 0:
            return (sorted_array[mid - 1] + sorted_array[mid]) / 2
        return sorted_array[mid]

    def dominant(self, array):
        d = {}
        for val in array:
            if val in d:
                d[val] += 1
            else:
                d[val] = 1
        final_values = []
        final_count = 0
        for val, amount in d.items():
            if amount > final_count:
                final_values.clear()
                final_values.append(val)
                final_count = amount
            elif amount == final_count:
                final_values.append(val)
        return final_values

    def average(self, array):
        res = 0
        for val in array:
            res += val
        n = len(array)
        return res/n

    def standard_deviation(self, array):
        avg = self.average(array)

        top = 0
        bottom = len(array) - 1
        for val in array:
            top += (val - avg)*(val - avg)

        return math.sqrt(top/bottom)

    def linear_correlation_coefficient(self, array_x, array_y):
        if len(array_x) != len(array_y):
            raise ValueError("Arrays must have the same size!")

        avg_x = self.average(array_x)
        avg_y = self.average(array_y)

        numerator = 0
        sum_sq_x = 0
        sum_sq_y = 0

        for i in range(len(array_x)):
            diff_x = array_x[i] - avg_x
            diff_y = array_y[i] - avg_y

            numerator += diff_x * diff_y
            sum_sq_x += diff_x * diff_x
            sum_sq_y += diff_y * diff_y

        if sum_sq_x == 0 or sum_sq_y == 0:
            return float('nan')  # korelacja nieokreślona

        denominator = math.sqrt(sum_sq_x * sum_sq_y)

        return numerator / denominator

    # ZAD 2

    def euclidean_distance(self, vec1, vec2):
        dist_sq = 0
        for i in range(len(vec1)):
            diff = vec1[i] - vec2[i]
            dist_sq += diff * diff
        return math.sqrt(dist_sq)

    def squared_euclidean_distance(self, vec1, vec2):
        dist_sq = 0
        for i in range(len(vec1)):
            diff = vec1[i] - vec2[i]
            dist_sq += diff * diff
        return dist_sq

    # wyznaczanie nowego centroidu (średnia z wektorów w klastrze)
    def mean_vector(self, vectors):
        if not vectors:
            return []

        dimensions = len(vectors[0])
        sums = [0.0] * dimensions

        for vec in vectors:
            for i in range(dimensions):
                sums[i] += vec[i]

        n = len(vectors)
        res = []
        for s in sums:
            res.append(s / n)
        return res

    # normalizacja min-max jednej kolumny
    def min_max_scale_column(self, column):
        col_min = self.min(column)
        col_max = self.max(column)

        res = []
        for val in column:
            if col_max == col_min:
                res.append(0.0)
            else:
                res.append((val - col_min) / (col_max - col_min))
        return res

    # normalizacja min-max całego zbioru (kolumnami)
    def min_max_scale_dataset(self, data):
        if not data:
            return []

        num_rows = len(data)
        num_cols = len(data[0])

        normalized_data = []
        for _ in range(num_rows):
            normalized_data.append([0.0] * num_cols)

        for col_idx in range(num_cols):

            column = []
            for row_idx in range(num_rows):
                column.append(data[row_idx][col_idx])

            scaled_column = self.min_max_scale_column(column)

            for row_idx in range(num_rows):
                normalized_data[row_idx][col_idx] = scaled_column[row_idx]

        return normalized_data

    # suma kwadratów odległości wewnątrz klastrów (WCSS)
    def calculate_wcss(self, points, centroids, assignments):
        wcss = 0.0
        for i in range(len(points)):
            cluster_idx = assignments[i]
            wcss += self.squared_euclidean_distance(points[i], centroids[cluster_idx])
        return wcss

    # ZAD 3

    def extract_features(self, data, indices):
        new_data = []
        for row in data:
            new_row = []
            for idx in indices:
                new_row.append(row[idx])
            new_data.append(new_row)
        return new_data

    def normalize_train_and_test(self, train_x, test_x):
        # min i max liczone tylko na zbiorze treningowym
        num_cols = len(train_x[0])
        train_mins = []
        train_maxs = []

        for c in range(num_cols):
            col_data = []
            for row in train_x:
                col_data.append(row[c])
            train_mins.append(self.min(col_data))
            train_maxs.append(self.max(col_data))

        return (self.scale_rows(train_x, train_mins, train_maxs),
                self.scale_rows(test_x, train_mins, train_maxs))

    # normalizacja min-max wierszy przy zadanych min i max każdej kolumny
    def scale_rows(self, rows, mins, maxs):
        scaled = []
        for row in rows:
            new_row = []
            for c in range(len(mins)):
                if maxs[c] == mins[c]:
                    new_row.append(0.0)
                else:
                    new_row.append((row[c] - mins[c]) / (maxs[c] - mins[c]))
            scaled.append(new_row)
        return scaled