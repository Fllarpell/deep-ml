import numpy as np

def descriptive_statistics(data: list | np.ndarray) -> dict:
    """
    Calculate various descriptive statistics metrics for a given dataset.
    
    Args:
        data: List or numpy array of numerical values
    
    Returns:
        Dictionary containing mean, median, mode, variance, standard deviation,
        percentiles (25th, 50th, 75th), and interquartile range (IQR)
    """
    arr = np.asarray(data, dtype=float)
    
    mean = float(np.mean(arr))
    median = float(np.median(arr))
    
    # np.unique возвращает отсортированные уникальные значения,
    # поэтому argmax при равенстве частот автоматически выберет наименьшее
    vals, counts = np.unique(arr, return_counts=True)
    mode = int(vals[np.argmax(counts)])
    
    # ddof=0 (по умолчанию) вычисляет генеральную дисперсию (деление на N)
    variance = float(np.var(arr, ddof=0))
    std_dev = float(np.sqrt(variance))
    
    p25, p50, p75 = [float(p) for p in np.percentile(arr, [25, 50, 75])]
    iqr = float(p75 - p25)
    
    return {
        'mean': mean,
        'median': median,
        'mode': mode,
        'variance': variance,
        'standard_deviation': std_dev,
        '25th_percentile': p25,
        '50th_percentile': p50,
        '75th_percentile': p75,
        'interquartile_range': iqr
    }