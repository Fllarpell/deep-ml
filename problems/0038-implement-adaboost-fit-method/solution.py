import numpy as np
import math

def adaboost_fit(X, y, n_clf):
    X = np.asarray(X)
    y = np.asarray(y)
    n_samples, n_features = np.shape(X)
    w = np.full(n_samples, (1 / n_samples))
    clfs = []

    for _ in range(n_clf):
        best_error = float('inf')
        best_polarity = 1
        best_threshold = None
        best_feature_idx = None
        best_preds = None

        # Перебираем признаки по порядку индексов (0, 1, ...)
        for j in range(n_features):
            # Уникальные значения в порядке возрастания (np.unique сортирует автоматически)
            thresholds = np.unique(X[:, j])
            for t in thresholds:
                p = 1
                # h(x) = +1 если x_j >= t иначе -1
                preds = np.where(X[:, j] >= t, 1, -1)
                error = np.sum(w[preds != y])

                # Если ошибка > 0.5, переворачиваем полярность
                if error > 0.5:
                    p = -1
                    error = 1.0 - error
                    preds = -preds

                # Строгое '<' гарантирует выбор первого пня при равенстве ошибок
                if error < best_error:
                    best_error = error
                    best_polarity = p
                    best_threshold = t.item() if hasattr(t, 'item') else t
                    best_feature_idx = j
                    best_preds = preds

        # Вычисляем вес классификатора alpha
        alpha = 0.5 * math.log((1.0 - best_error) / (best_error + 1e-10))

        # Обновляем веса объектов и нормализуем их
        w = w * np.exp(-alpha * y * best_preds)
        w = w / np.sum(w)

        # Сохраняем словарь с точным порядком ключей
        clfs.append({
            'polarity': best_polarity,
            'threshold': best_threshold,
            'feature_index': best_feature_idx,
            'alpha': float(alpha)
        })

    return clfs
