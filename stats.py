import json
import numpy as np
from pathlib import Path
from collections import defaultdict


def task6_statistics(
        bruteforce_path="data/bruteforce.json",
        genetic_path="data/genetic.json",
        output_path="data/table5.txt"
):
    """
    Пункт 6: статистическая обработка результатов.
    Вычисляет:
      - среднее, дисперсию, СКО для времени первого решения (полный перебор)
      - среднее, дисперсию, СКО для времени всех решений (полный перебор)
      - среднее, дисперсию, СКО для времени нахождения точного решения ГА
      - долю задач, точно решённых ГА
      - количество хромосом в поколении (population_size)
    Результат сохраняет в data/table5.txt с табуляцией для вставки в Word.
    """
    with open(bruteforce_path, 'r') as f:
        bf_data = json.load(f)
    with open(genetic_path, 'r') as f:
        ga_data = json.load(f)

    amax = bf_data['amax']
    n = bf_data['n']
    population_size = ga_data.get('population_size', '?')

    bf_results = bf_data['results']
    ga_results = ga_data['results']

    first_times = [r['first_solution_time'] for r in bf_results]
    all_times = [r['all_solutions_time'] for r in bf_results]

    ga_exact_times = [r['ga_time'] for r in ga_results if r['best_fitness'] == 0]
    exact_count = len(ga_exact_times)
    total_count = len(ga_results)
    exact_ratio = exact_count / total_count if total_count > 0 else 0

    if first_times:
        mean_first = np.mean(first_times)
        var_first = np.var(first_times, ddof=1)
        std_first = np.std(first_times, ddof=1)
    else:
        mean_first = var_first = std_first = float('nan')

    if all_times:
        mean_all = np.mean(all_times)
        var_all = np.var(all_times, ddof=1)
        std_all = np.std(all_times, ddof=1)
    else:
        mean_all = var_all = std_all = float('nan')

    if ga_exact_times:
        mean_ga = np.mean(ga_exact_times)
        var_ga = np.var(ga_exact_times, ddof=1)
        std_ga = np.std(ga_exact_times, ddof=1)
    else:
        mean_ga = var_ga = std_ga = float('nan')

    headers = ["Параметр", "Среднее значение", "Дисперсия", "СКО"]
    rows = [
        [
            "Время нахождения одного решения полным перебором",
             f"{mean_first:.6f}" if not np.isnan(mean_first) else "—",
             f"{var_first:.6f}" if not np.isnan(var_first) else "—",
             f"{std_first:.6f}" if not np.isnan(std_first) else "—"
        ],
        [
            "Время нахождения всех решений полным перебором",
             f"{mean_all:.6f}" if not np.isnan(mean_all) else "—",
             f"{var_all:.6f}" if not np.isnan(var_all) else "—",
             f"{std_all:.6f}" if not np.isnan(std_all) else "—"
        ],
        [
            "Время нахождения точного решения генетическим алгоритмом",
             f"{mean_ga:.6f}" if not np.isnan(mean_ga) else "—",
             f"{var_ga:.6f}" if not np.isnan(var_ga) else "—",
             f"{std_ga:.6f}" if not np.isnan(std_ga) else "—"
        ],
        [
            "Доля задач, точно решённых генетическим алгоритмом",
            f"{exact_ratio:.4f}", "", ""
        ],
        [
            "Количество хромосом в поколении",
            str(population_size), "", ""
        ]
    ]

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("\t".join(headers) + "\n")
        for row in rows:
            f.write("\t".join(row) + "\n")

    print(f"Таблица сохранена в {output_path}")
    print("\nСодержимое таблицы:")
    print("\t".join(headers))
    for row in rows:
        print("\t".join(row))


if __name__ == "__main__":
    task6_statistics(
        genetic_path="data/genetic_uniform_crossover.json",
        output_path="data/table5_uniform_crossover.txt"
    )
