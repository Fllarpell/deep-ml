def random_forest_feature_importance(trees: list, n_features: int) -> list:
    """
    Calculate feature importance from a random forest using Mean Decrease in Impurity.
    
    Args:
        trees: List of trees, where each tree is a list of node splits.
               Each split is a dict with:
               - 'feature_index': int, the feature used for splitting
               - 'impurity_decrease': float, the weighted impurity decrease
        n_features: Total number of features in the dataset
    
    Returns:
        List of feature importances normalized to sum to 1.0
    """
    if n_features <= 0:
        return []
        
    importances = [0.0] * n_features
    
    # Суммируем снижение неопределённости (impurity_decrease) по всем деревьям и узлам
    for tree in trees:
        for split in tree:
            idx = split['feature_index']
            if 0 <= idx < n_features:
                importances[idx] += split['impurity_decrease']
                
    total_importance = sum(importances)
    
    # Если сплитов не было или суммарная важность равна 0, возвращаем список нулей
    if total_importance == 0:
        return [0.0] * n_features
        
    # Нормализуем значения так, чтобы их сумма равнялась 1.0
    return [imp / total_importance for imp in importances]
