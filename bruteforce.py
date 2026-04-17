import time


def solve_bruteforce(vector: list[int], target: int) -> dict:
    """
    Полный перебор всех решений задачи о рюкзаке

    Возвращает:
    - время первого решения
    - время всех решений
    - количество решений
    """
    n = len(vector)
    total_masks = 1 << n        # 2^n
    start_time = time.time()
    first_solution_time = None
    solutions_count = 0
    for mask in range(total_masks):
        current_sum = 0
        # считаем сумму по битам
        for i in range(n):
            if mask & (1 << i):
                current_sum += vector[i]
        if current_sum == target:
            solutions_count += 1
            if first_solution_time is None:
                first_solution_time = time.time() - start_time
    total_time = time.time() - start_time
    return {
        "first_solution_time": float("inf") if first_solution_time is None else first_solution_time,
        "all_solutions_time": total_time,
        "solutions_count": solutions_count
    }


def solve_bruteforce_fast(vector, target):
    n = len(vector)
    total_masks = 1 << n
    sums = [0] * total_masks  # сумма для каждой маски
    first_time = None
    solutions_count = 0
    start_time = time.time()

    for mask in range(1, total_masks):
        lsb = mask & -mask  # выделяем младший единичный бит
        bit_index = (lsb.bit_length() - 1)  # индекс этого бита
        sums[mask] = sums[mask ^ lsb] + vector[bit_index]
        if sums[mask] == target:
            if first_time is None:
                first_time = time.time() - start_time
            solutions_count += 1

    # пустое множество
    if target == 0:
        if first_time is None:
            first_time = time.time() - start_time
        solutions_count += 1

    total_time = time.time() - start_time
    return {
        "first_solution_time": float("inf") if first_time is None else first_time,
        "all_solutions_time": total_time,
        "solutions_count": solutions_count
    }
