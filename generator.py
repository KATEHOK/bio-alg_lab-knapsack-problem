import random


def generate_vector(n, amax) -> list[int]:
    """
    Генерирует рюкзачный вектор длины n
    со значениями от 1 до amax (равномерно)
    """
    return [random.randint(1, amax) for _ in range(n)]


def generate_task(vector: list[int]) -> dict:
    """
    Генерирует одну задачу:
    - выбирает случайную долю предметов (0.1–0.5)
    - считает целевой вес
    """
    n = len(vector)
    ratio = random.uniform(a=0.1, b=0.5)        # доля предметов
    k = max(1, int(ratio * n))                  # сколько элементов выбрать
    indices = random.sample(range(n), k)        # случайные индексы
    target = sum(vector[i] for i in indices)    # целевой вес
    return {
        "target": target,
        "subset_ratio": k / n,
        "k": k,
        "solution_indices": indices             # для проверки
    }
