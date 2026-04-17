import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def load_data():
    """Загружает данные из JSON-файлов."""
    with open("data/tasks.json", "r", encoding="utf-8") as f:
        tasks_data = json.load(f)
    with open("data/bruteforce.json", "r", encoding="utf-8") as f:
        bf_data = json.load(f)
    with open("data/genetic.json", "r", encoding="utf-8") as f:
        ga_data = json.load(f)

    tasks = tasks_data["tasks"]
    bf_results = bf_data["results"]
    ga_results = ga_data["results"]

    assert len(tasks) == len(bf_results) == len(ga_results), "Несоответствие количества записей в файлах"
    return tasks, bf_results, ga_results


def assign_ratio_bins(ratios, num_bins=8, low=0.1, high=0.5):
    """Разбивает диапазон [low, high] на num_bins равных интервалов."""
    bins = np.linspace(low, high, num_bins + 1)  # например, от 0.1 до 0.5, 9 границ
    indices = np.digitize(ratios, bins, right=False)
    # Корректируем, чтобы значения, равные high (0.5), попали в последний бин
    indices = np.clip(indices, 1, num_bins)
    return indices, bins


def compute_stats_by_bin(tasks, bf_results, ga_results, num_bins=8):
    ratios = [task["subset_ratio"] for task in tasks]
    indices, bins = assign_ratio_bins(ratios, num_bins)

    bin_stats = {}
    for i in range(1, len(bins)):
        label = f"{bins[i - 1]:.2f}-{bins[i]:.2f}"  # единый формат
        bin_stats[label] = {
            "first_times": [], "all_times": [], "ga_exact_times": [],
            "exact_count": 0, "total_count": 0
        }

    for idx, (task, bf_res, ga_res) in enumerate(zip(tasks, bf_results, ga_results)):
        bin_idx = indices[idx]
        label = f"{bins[bin_idx - 1]:.2f}-{bins[bin_idx]:.2f}"  # тот же формат
        stats = bin_stats[label]

        stats["first_times"].append(bf_res["first_solution_time"])
        stats["all_times"].append(bf_res["all_solutions_time"])
        stats["total_count"] += 1
        if ga_res["best_fitness"] == 0:
            stats["ga_exact_times"].append(ga_res["ga_time"])
            stats["exact_count"] += 1

    result = {}
    for label, stats in bin_stats.items():
        first = stats["first_times"]
        all_t = stats["all_times"]
        ga_exact = stats["ga_exact_times"]
        exact_ratio = stats["exact_count"] / stats["total_count"] if stats["total_count"] > 0 else 0

        result[label] = {
            "first_mean": np.mean(first) if first else np.nan,
            "first_var": np.var(first, ddof=1) if len(first) > 1 else 0,
            "first_std": np.std(first, ddof=1) if len(first) > 1 else 0,
            "all_mean": np.mean(all_t) if all_t else np.nan,
            "all_var": np.var(all_t, ddof=1) if len(all_t) > 1 else 0,
            "all_std": np.std(all_t, ddof=1) if len(all_t) > 1 else 0,
            "ga_mean": np.mean(ga_exact) if ga_exact else np.nan,
            "ga_var": np.var(ga_exact, ddof=1) if len(ga_exact) > 1 else 0,
            "ga_std": np.std(ga_exact, ddof=1) if len(ga_exact) > 1 else 0,
            "exact_ratio": exact_ratio,
            "total_count": stats["total_count"]
        }
    return result


def plot_results(bin_stats):
    """Строит четыре графика и сохраняет их в папку plots/."""
    output_dir = Path("plots")
    output_dir.mkdir(exist_ok=True)

    # Сортировка бинов по возрастанию доли
    sorted_labels = sorted(bin_stats.keys(), key=lambda x: float(x.split('-')[0]))

    x = np.arange(len(sorted_labels))
    x_labels = sorted_labels

    first_means = [bin_stats[label]["first_mean"] for label in sorted_labels]
    all_means = [bin_stats[label]["all_mean"] for label in sorted_labels]
    ga_means = [bin_stats[label]["ga_mean"] for label in sorted_labels]
    exact_ratios = [bin_stats[label]["exact_ratio"] for label in sorted_labels]

    # Параметры графиков
    dpi = 100
    figsize = (16, 9)

    # 1. Время одного решения (полный перебор)
    plt.figure(figsize=figsize, dpi=dpi)
    plt.plot(x, first_means, 'o-', color='blue', linewidth=2, markersize=8)
    plt.xticks(x, x_labels, rotation=45)
    plt.xlabel("Доля предметов в решении (subset_ratio)", fontsize=14)
    plt.ylabel("Среднее время (с)", fontsize=14)
    plt.title("Зависимость среднего времени нахождения одного решения\n(полный перебор) от доли предметов", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(output_dir / "bruteforce_one_solution_vs_ratio.png", dpi=dpi)
    plt.close()

    # 2. Время всех решений (полный перебор)
    plt.figure(figsize=figsize, dpi=dpi)
    plt.plot(x, all_means, 's-', color='green', linewidth=2, markersize=8)
    plt.xticks(x, x_labels, rotation=45)
    plt.xlabel("Доля предметов в решении (subset_ratio)", fontsize=14)
    plt.ylabel("Среднее время (с)", fontsize=14)
    plt.title("Зависимость среднего времени нахождения всех решений\n(полный перебор) от доли предметов", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(output_dir / "bruteforce_all_solutions_vs_ratio.png", dpi=dpi)
    plt.close()

    # 3. Время точного решения ГА (только для решённых точно)
    # Убираем бины, где нет точных решений (ga_mean = nan)
    valid_x = [i for i, m in enumerate(ga_means) if not np.isnan(m)]
    valid_means = [m for m in ga_means if not np.isnan(m)]
    if valid_x:
        plt.figure(figsize=figsize, dpi=dpi)
        plt.plot(valid_x, valid_means, 'D-', color='red', linewidth=2, markersize=8)
        plt.xticks(x, x_labels, rotation=45)
        plt.xlabel("Доля предметов в решении (subset_ratio)", fontsize=14)
        plt.ylabel("Среднее время (с)", fontsize=14)
        plt.title("Зависимость среднего времени нахождения точного решения\n(генетический алгоритм) от доли предметов",
                  fontsize=16)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(output_dir / "genetic_exact_time_vs_ratio.png", dpi=dpi)
        plt.close()
    else:
        print("Нет точных решений ГА ни в одном бине, график не построен.")

    # 4. Доля точно решённых задач ГА
    plt.figure(figsize=figsize, dpi=dpi)
    plt.plot(x, exact_ratios, '^-', color='purple', linewidth=2, markersize=8)
    plt.xticks(x, x_labels, rotation=45)
    plt.xlabel("Доля предметов в решении (subset_ratio)", fontsize=14)
    plt.ylabel("Доля точных решений", fontsize=14)
    plt.title("Зависимость доли задач, точно решённых\nгенетическим алгоритмом, от доли предметов", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(output_dir / "genetic_success_rate_vs_ratio.png", dpi=dpi)
    plt.close()

    print(f"Графики сохранены в папку '{output_dir}' (разрешение {figsize[0] * dpi}x{figsize[1] * dpi})")


def main():
    tasks, bf_results, ga_results = load_data()
    bin_stats = compute_stats_by_bin(tasks, bf_results, ga_results)
    # Вывод статистики в консоль (для проверки)
    for label, stats in bin_stats.items():
        print(f"Доля предметов {label}:")
        print(f"  Среднее время одного решения: {stats['first_mean']:.6f} с")
        print(f"  Среднее время всех решений:   {stats['all_mean']:.6f} с")
        print(f"  Среднее время точного ГА:     {stats['ga_mean']:.6f} с" if not np.isnan(
            stats['ga_mean']) else "  Среднее время точного ГА: нет точных решений")
        print(f"  Доля точных решений ГА:       {stats['exact_ratio']:.4f}")
        print(f"  Количество задач в бине:      {stats['total_count']}")
        print()
    plot_results(bin_stats)


if __name__ == "__main__":
    main()
