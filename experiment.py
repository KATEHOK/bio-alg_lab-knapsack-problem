import json
import random
from pathlib import Path
from generator import generate_vector, generate_task
from bruteforce import solve_bruteforce, solve_bruteforce_fast
from genetic import solve_genetic


def task2_gen_vectors(n=24, amax=int(2**24/0.8), num_vectors=50, seed=2026):
    """
    Реализовать генератор рюкзачных векторов.
      - Веса выбираются случайно (равномерное распределение)
      - Диапазон: от 1 до `amax`
      - Длина вектора `n` и `amax` задаются вариантом (см. таблицу 6)
    Сформировать не менее 50 различных векторов и заполнить таблицу 1.
    """
    random.seed(seed)
    data = {
        "seed": seed,
        "n": n,
        "amax": amax,
        "num_vectors": num_vectors,
        "vectors": [generate_vector(n, amax) for _ in range(num_vectors)]
    }
    Path("data").mkdir(exist_ok=True)
    with open("data/vectors.json", "w") as f:
        json.dump(data, f, indent=2)
    print(f"Сгенерировано {num_vectors} векторов, сохранено в data/vectors.json")


def task3_gen_tasks(
        vectors_path="data/vectors.json",
        output_path="data/tasks.json",
        seed=2026
):
    """
    Генератор задач о рюкзаке.
    Для каждого вектора из п.2 создаёт 10–20 экземпляров задачи.
    Для каждой задачи:
      - выбирается доля предметов от 0.1 до 0.5
      - целевой вес = сумма выбранных предметов (гарантировано решение)
    Сохраняет задачи в JSON.
    """
    random.seed(seed)
    with open(vectors_path, "r") as f:
        vectors_data = json.load(f)
    vectors = vectors_data["vectors"]
    n = vectors_data["n"]
    amax = vectors_data["amax"]
    tasks = []
    for vector_id, vector in enumerate(vectors):
        for _ in range(random.randint(10, 20)):
            tasks.append({
                "vector_id": vector_id,
                **generate_task(vector)
            })
    # Сохраняем задачи
    Path("data").mkdir(exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({
            "seed": seed,
            "n": n,
            "amax": amax,
            "num_vectors": len(vectors),
            "tasks": tasks
        }, f, indent=2)

    print(f"Сгенерировано {len(tasks)} задач (по 10-20 на вектор), сохранено в {output_path}")


def task4_bruteforce(
        vectors_path="data/vectors.json",
        tasks_path="data/tasks.json",
        output_path="data/bruteforce.json",
        fast_mode=True,
        max_tasks=None
):
    """
    Полный перебор для каждой задачи.
      - Загружает векторы и задачи.
      - Для каждой задачи вызывает solve_bruteforce().
      - Сохраняет метрики: время первого решения, время всех решений, число решений.
    max_tasks: ограничение числа задач (для отладки), None - все задачи.
    """
    with open(vectors_path, 'r') as f:
        vectors_data = json.load(f)
    vectors = vectors_data['vectors']
    with open(tasks_path, 'r') as f:
        tasks_data = json.load(f)
    tasks = tasks_data['tasks']

    print("\nЗапуск брутфорса...")
    results = []
    if max_tasks is not None:
        tasks = tasks[:max_tasks]
    for idx, task in enumerate(tasks, start=1):
        vector_id = task['vector_id']
        vector = vectors[vector_id]
        target = task['target']

        if fast_mode:
            res = solve_bruteforce_fast(vector, target)
        else:
            res = solve_bruteforce(vector, target)
        first_time = res['first_solution_time']
        all_time = res['all_solutions_time']
        count = res['solutions_count']

        results.append({
            'task_index': idx,
            'vector_id': vector_id,
            'target': target,
            'first_solution_time': first_time,
            'all_solutions_time': all_time,
            'solutions_count': count
        })

        if idx % 50 == 0:
            print(f"  Обработано {idx} задач...")

    Path("data").mkdir(exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump({
            'description': 'Результаты полного перебора для каждой задачи',
            'n': vectors_data['n'],
            'amax': vectors_data['amax'],
            'results': results
        }, f, indent=2)

    print(f"\nСохранено {len(results)} записей в {output_path}")
    return results


def task5_genetic(
        vectors_path="data/vectors.json",
        tasks_path="data/tasks.json",
        bruteforce_path="data/bruteforce.json",
        output_path="data/genetic.json",
        population_size=300,
        generations=10000,
        mutation_rate=0.05,
        max_no_improve_counter=2,
        max_tasks=None,
        seed=2026,
        use_uniform_crossover=False,
):
    """
    Решение задач генетическим алгоритмом.
    Для каждой задачи время ограничено = 2 * время полного перебора.
    Сохраняет: время работы ГА, лучший фитнесс, причину остановки, номер поколения.
    """
    with open(vectors_path) as f:
        vectors_data = json.load(f)
    vectors = vectors_data['vectors']
    with open(tasks_path) as f:
        tasks_data = json.load(f)
    tasks = tasks_data['tasks']
    with open(bruteforce_path) as f:
        bruteforce_data = json.load(f)
    bruteforce_results = bruteforce_data['results']

    if len(tasks) != len(bruteforce_results):
        print(
            f"Предупреждение: "
            f"количество задач ({len(tasks)}) "
            f"не совпадает с количеством результатов брутфорса ({len(bruteforce_results)})"
        )
        min_len = min(len(tasks), len(bruteforce_results))
        tasks = tasks[:min_len]
        bruteforce_results = bruteforce_results[:min_len]

    if max_tasks is not None:
        tasks = tasks[:max_tasks]
        bruteforce_results = bruteforce_results[:max_tasks]

    print("\nЗапуск генетического алгоритма...")
    results = []
    if seed is not None:
        random.seed(seed)
    for idx, (task, bf_res) in enumerate(zip(tasks, bruteforce_results), start=1):
        vector_id = task['vector_id']
        vector = vectors[vector_id]
        target = task['target']
        bruteforce_time = bf_res['all_solutions_time']
        time_limit = 2 * bruteforce_time

        ga_result = solve_genetic(
            vector=vector,
            target=target,
            population_size=population_size,
            generations=generations,
            mutation_rate=mutation_rate,
            time_limit=time_limit,
            no_improve_limit=max_no_improve_counter,
            use_uniform_crossover=use_uniform_crossover,
        )

        results.append({
            'task_index': idx,
            'vector_id': vector_id,
            'target': target,
            'bruteforce_time': bruteforce_time,
            'time_limit': time_limit,
            'ga_time': ga_result['time'],
            'best_fitness': ga_result['best_fitness'],
            'stop_reason': ga_result['reason'],
            'last_generation': ga_result['generation']
        })

        # Прогресс
        if idx % 50 == 0:
            print(f"  Обработано {idx} задач...")

    # Сохранение
    Path("data").mkdir(exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump({
            'description': 'Результаты генетического алгоритма',
            'n': vectors_data['n'],
            'amax': vectors_data['amax'],
            'population_size': population_size,
            'generations': generations,
            'mutation_rate': mutation_rate,
            'max_no_improve_counter': max_no_improve_counter,
            'results': results
        }, f, indent=2)

    print(f"\nСохранено {len(results)} записей в {output_path}")
    return results


def run_all():
    task2_gen_vectors(seed=2026)
    task3_gen_tasks(seed=2026)
    task4_bruteforce()
    task5_genetic(seed=2026)


if __name__ == "__main__":
    # run_all()
    task5_genetic(
        seed=2026,
        use_uniform_crossover=True,
        output_path="data/genetic_uniform_crossover.json"
    )
