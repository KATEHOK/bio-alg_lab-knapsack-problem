import random
import time


def compute_sum(vector, chromosome):
    return sum(v for v, g in zip(vector, chromosome) if g)


def fitness(vector, chromosome, target):
    return abs(target - compute_sum(vector, chromosome))


def create_individual(n):
    return [random.randint(0, 1) for _ in range(n)]


def tournament_selection(population, scores, k=3):
    selected = random.sample(list(zip(population, scores)), k)
    selected.sort(key=lambda x: x[1])
    return selected[0][0]


def crossover(parent1, parent2):
    n = len(parent1)
    point = random.randint(1, n - 1)
    return parent1[:point] + parent2[point:], parent2[:point] + parent1[point:]


def uniform_crossover(parent1, parent2, prob=0.5):
    child1 = []
    child2 = []
    for p1, p2 in zip(parent1, parent2):
        if random.random() < prob:
            child1.append(p1)
            child2.append(p2)
        else:
            child1.append(p2)
            child2.append(p1)
    return child1, child2


def mutate(individual, mutation_rate=0.02):
    for i in range(len(individual)):
        if random.random() < mutation_rate:
            individual[i] = 1 - individual[i]
    return individual


def solve_genetic(
    vector,
    target,
    population_size=200,
    generations=2000,
    mutation_rate=0.05,
    time_limit=10,
    no_improve_limit=2,
    use_uniform_crossover=False,
):
    n = len(vector)
    start_time = time.time()
    population = [create_individual(n) for _ in range(population_size)]
    best_fitness = float("inf")
    best_individual = None
    no_improve_counter = 0

    for gen in range(generations):
        # превышено время
        if time.time() - start_time > time_limit:
            return {
                "best_fitness": best_fitness,
                "generation": gen,
                "time": time.time() - start_time,
                "reason": "time_limit"
            }
        scores = [fitness(vector, ind, target) for ind in population]

        # лучший
        min_idx = scores.index(min(scores))
        current_best = scores[min_idx]

        if current_best < best_fitness:
            best_fitness = current_best
            best_individual = population[min_idx]
            no_improve_counter = 0
        else:
            no_improve_counter += 1

        # точное решение
        if best_fitness == 0:
            return {
                "best_fitness": 0,
                "generation": gen,
                "time": time.time() - start_time,
                "reason": "exact_solution"
            }

        # стагнация
        if no_improve_counter >= no_improve_limit:
            return {
                "best_fitness": best_fitness,
                "generation": gen,
                "time": time.time() - start_time,
                "reason": "no_improvement"
            }

        # новая популяция
        new_population = [best_individual]
        while len(new_population) < population_size:
            p1 = tournament_selection(population, scores)
            p2 = tournament_selection(population, scores)
            if use_uniform_crossover:
                child1, child2 = uniform_crossover(p1, p2)
            else:
                child1, child2 = crossover(p1, p2)
            child1 = mutate(child1, mutation_rate)
            new_population.append(child1)
            if len(new_population) < population_size:
                child2 = mutate(child2, mutation_rate)
                new_population.append(child2)
        population = new_population

    return {
        "best_fitness": best_fitness,
        "generation": generations,
        "time": time.time() - start_time,
        "reason": "generation_limit"
    }
