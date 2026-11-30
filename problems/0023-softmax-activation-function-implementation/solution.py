import math

def softmax(scores: list[float]) -> list[float]:
    max_z = max(scores)
    exps = [math.exp(x - max_z) for x in scores]
    sum_exps = sum(exps)

    return [e / sum_exps for e in exps]