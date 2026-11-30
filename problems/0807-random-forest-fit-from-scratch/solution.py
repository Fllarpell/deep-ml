import numpy as np

def random_forest_fit_predict(X_train, y_train, X_test, n_trees: int = 5, max_depth: int = 3, max_features: int = 2, seed: int = 0):
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=int)
    X_test = np.asarray(X_test, dtype=float)
    
    N, D = X_train.shape
    rng = np.random.RandomState(seed)

    def majority_class(y):
        vals, counts = np.unique(y, return_counts=True)
        # vals уже отсортированы по возрастанию, argmax вернёт первый (наименьший) при равенстве
        return int(vals[np.argmax(counts)])

    def gini_impurity(y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return float(1.0 - np.sum(probs ** 2))

    def build_tree(X, y, depth):
        # Условия остановки (лист): чистый узел, < 2 объектов или достигнута max_depth
        if len(np.unique(y)) == 1 or len(y) < 2 or depth >= max_depth:
            return majority_class(y)

        # Выбираем случайное подмножество признаков в строгом порядке pre-order
        n_feats = min(max_features, D)
        feat_indices = rng.choice(D, size=n_feats, replace=False)

        best_gini = float('inf')
        best_feat = None
        best_thresh = None
        n_samples = len(y)

        for feat in feat_indices:
            unique_vals = np.unique(X[:, feat])
            if len(unique_vals) < 2:
                continue
            # Кандидаты порогов — середины между соседними уникальными значениями
            thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0

            for t in thresholds:
                left_mask = X[:, feat] <= t
                right_mask = ~left_mask
                n_left = np.sum(left_mask)
                n_right = n_samples - n_left

                if n_left == 0 or n_right == 0:
                    continue

                weighted_gini = (n_left / n_samples) * gini_impurity(y[left_mask]) + \
                                (n_right / n_samples) * gini_impurity(y[right_mask])

                # Строгое '<' гарантирует, что при равенстве побеждает первый найденный сплит
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feat = feat
                    best_thresh = t

        # Если ни одного валидного разбиения не нашлось
        if best_feat is None:
            return majority_class(y)

        left_mask = X[:, best_feat] <= best_thresh
        # Строгий pre-order: сначала строим всё левое поддерево, затем правое
        left_subtree = build_tree(X[left_mask], y[left_mask], depth + 1)
        right_subtree = build_tree(X[~left_mask], y[~left_mask], depth + 1)

        return (best_feat, best_thresh, left_subtree, right_subtree)

    def predict_one(x, node):
        while isinstance(node, tuple):
            feat, thresh, left, right = node
            if x[feat] <= thresh:
                node = left
            else:
                node = right
        return node

    # Обучаем лес из n_trees деревьев
    trees = []
    for _ in range(n_trees):
        boot_idx = rng.choice(N, size=N, replace=True)
        tree = build_tree(X_train[boot_idx], y_train[boot_idx], depth=0)
        trees.append(tree)

    # Голосование большинства по всем деревьям для каждого объекта X_test
    predictions = []
    for x in X_test:
        tree_preds = [predict_one(x, tree) for tree in trees]
        predictions.append(majority_class(np.array(tree_preds)))

    return predictions
