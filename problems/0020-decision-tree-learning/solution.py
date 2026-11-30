import math
from collections import Counter

def calculate_entropy(labels: list) -> float:
    """Calculate the entropy of a list of labels."""
    if not labels:
        return 0.0
    total = len(labels)
    counts = Counter(labels)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy

def calculate_information_gain(examples: list[dict], attr: str, target_attr: str) -> float:
    """Calculate the information gain of splitting on attr."""
    if not examples:
        return 0.0
    
    total_entropy = calculate_entropy([ex[target_attr] for ex in examples])
    total = len(examples)
    
    # Группируем примеры по значениям признака attr
    subsets = {}
    for ex in examples:
        val = ex[attr]
        subsets.setdefault(val, []).append(ex)
        
    weighted_entropy = 0.0
    for subset in subsets.values():
        weight = len(subset) / total
        subset_labels = [ex[target_attr] for ex in subset]
        weighted_entropy += weight * calculate_entropy(subset_labels)
        
    return total_entropy - weighted_entropy

def majority_class(examples: list[dict], target_attr: str) -> str:
    """Return the majority class. Break ties alphabetically."""
    counts = Counter(ex[target_attr] for ex in examples)
    # Сортируем: сначала по убыванию частоты (-count), затем по алфавиту (label)
    return min(counts.items(), key=lambda item: (-item[1], item[0]))[0]

def learn_decision_tree(examples: list[dict], attributes: list[str], target_attr: str):
    """Build a decision tree using the ID3 algorithm."""
    labels = [ex[target_attr] for ex in examples]
    
    # Базовый случай 1: все примеры относятся к одному классу
    if len(set(labels)) == 1:
        return labels[0]
        
    # Базовый случай 2: не осталось признаков для разбиения
    if not attributes:
        return majority_class(examples, target_attr)
        
    # Выбираем признак с максимальным Information Gain
    # Строгое '>' гарантирует выбор первого признака ('A') при равном gain == 0
    best_attr = None
    best_gain = -1.0
    for attr in attributes:
        gain = calculate_information_gain(examples, attr, target_attr)
        if gain > best_gain:
            best_gain = gain
            best_attr = attr
            
    tree = {best_attr: {}}
    remaining_attrs = [a for a in attributes if a != best_attr]
    
    unique_values = sorted(set(ex[best_attr] for ex in examples))
    for val in unique_values:
        subset = [ex for ex in examples if ex[best_attr] == val]
        if not subset:
            tree[best_attr][val] = majority_class(examples, target_attr)
        else:
            tree[best_attr][val] = learn_decision_tree(subset, remaining_attrs, target_attr)
            
    return tree
