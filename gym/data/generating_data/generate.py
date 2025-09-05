import re

import ioh
import nevergrad as ng
import numpy as np
import time
import os
import csv
import optuna
import zipfile
from tqdm import tqdm

from Problems import MassSpringPIDProblem

# Directory setup for saving logs
# LOG_DIR = "logs/bbob_experiments/2"
# os.makedirs(LOG_DIR, exist_ok=True)

# Configuration for optimization runs
NUM_RUNS = 0
DIMENSION = 10
BUDGET = 0
POP_SIZE = 0
NUM_WORKERS = 0
ALPHA = 1e-4

# Define the parameterization for Nevergrad
parametrization = ng.p.Array(shape=(DIMENSION,)).set_bounds(0.0, 100.0)


def objective(trial, problem_id, instance):
    # Suggest values for the PSO parameters using CMA-ES sampler
    omega = trial.suggest_float("omega", 0.1, 2.0)  # Inertia weight
    phip = trial.suggest_float("phip", 0.1, 4.0)  # Personal best weight
    phig = trial.suggest_float("phig", 0.1, 4.0)  # Global best weight

    # Setup problem
    problem = ioh.get_problem(problem_id, instance=instance, dimension=DIMENSION, problem_class=ioh.ProblemClass.BBOB)

    # Setup optimizer with suggested parameters
    optimizer = ng.optimizers.ConfiguredPSO(
        popsize=POP_SIZE,
        omega=omega,
        phip=phip,
        phig=phig,
    )(parametrization, budget=BUDGET, num_workers=NUM_WORKERS)

    # Run optimization
    recommendation = optimizer.minimize(problem)
    return problem(recommendation.value)  # Returns fitness for Optuna to minimize


class ConvergenceCallback:
    def __init__(self, alpha=ALPHA, patience=80):
        self.alpha = alpha
        self.problem_optimum = None
        self.best_value = None
        self.patience = patience
        self.no_improvement_count = 0

    def __call__(self, study, trial):
        if self.problem_optimum is None:
            # Assuming all trials use the same problem instance, set the optimum once
            problem = ioh.get_problem(int(study.study_name.split('_')[0]), instance=int(study.study_name.split('_')[1]),
                                      dimension=DIMENSION, problem_class=ioh.ProblemClass.BBOB)
            self.problem_optimum = problem.optimum.y

        if abs(trial.value - self.problem_optimum) < self.alpha:
            study.stop()

        if self.best_value is None or trial.value < self.best_value:
            self.best_value = trial.value
            self.no_improvement_count = 0
        else:
            self.no_improvement_count += 1

        if self.no_improvement_count >= self.patience:
            study.stop()


def find_best_parameters_for_group(problem_id, instance):
    # Check if best parameters already exist in the file
    best_params_file = "all_best_parameters.txt"
    found_params = False
    existing_params = {}

    if os.path.exists(best_params_file):
        with open(best_params_file, "r") as file:
            content = file.readlines()
            current_problem_instance = f"Problem {problem_id}, Instance {instance}:"
            for i, line in enumerate(content):
                if current_problem_instance in line:
                    found_params = True
                    # Parse parameters from the next lines
                    for param_line in content[i + 1:]:
                        if param_line.strip() == "":
                            break  # Stop at the next empty line
                        key, value = param_line.split(":")
                        existing_params[key.strip()] = float(value.strip())
                    break

    # If found, return the existing parameters
    if found_params:
        return existing_params

    # If not found, run the Optuna optimization
    print(f"Finding best parameters for problem {problem_id}, instance {instance}...")
    sampler = optuna.samplers.CmaEsSampler()
    study = optuna.create_study(direction="minimize", sampler=sampler, study_name=f"{problem_id}_{instance}_study")
    study.optimize(lambda trial: objective(trial, problem_id, instance=instance), n_trials=200,
                   callbacks=[ConvergenceCallback()])

    # Retrieve best parameters
    best_params = study.best_params
    print(f"Best parameters for problem {problem_id} and instance {instance}: {best_params}")

    # Save the best parameters to the file
    with open(best_params_file, "a") as file:
        file.write(f"Problem {problem_id}, Instance {instance}:\n")
        for param, value in best_params.items():
            file.write(f"{param}: {value}\n")
        file.write("\n")

    # Access problem and print optimum
    problem = ioh.get_problem(problem_id, instance=instance, dimension=DIMENSION, problem_class=ioh.ProblemClass.BBOB)
    print(f"Optimum: {problem.optimum.y}")

    return best_params


def log_global_optimum(csv_writer, problem):
    csv_writer.writerow(['Optimum'] + list(problem.optimum.x) + [problem.optimum.y])


def run_optimization(problem_id, instance, run_number, best_params, log_dir, parametrization, algorithm):
    # Create a CSV file for each run
    run_csv_file_path = os.path.join(log_dir, f'problem_{problem_id}_instance_{instance}_run_{run_number}.csv')
    run_csv_file_path2 = os.path.join(f"{log_dir}_2",
                                      f'problem_{problem_id}_instance_{instance}_run_{run_number}.csv')
    # with open(run_csv_file_path, 'w', newline='') as csv_file, open(run_csv_file_path2, 'w', newline='') as csv_file2:
    with open(run_csv_file_path2, 'w', newline='') as csv_file2:
        # csv_writer = csv.writer(csv_file)
        csv_writer2 = csv.writer(csv_file2)
        # Write the header row of the log file
        header = ['NFE'] + [f'Variable_{i + 1}' for i in range(DIMENSION)] + ['Fitness']
        # csv_writer.writerow(header)
        csv_writer2.writerow(header)
        # Define the BBOB problem using IOHexperimenter
        problem = MassSpringPIDProblem()
        optimizer = None
        # Log the global optimum
        # log_global_optimum(csv_writer, problem)
        # log_global_optimum(csv_writer2, problem)

        # Define the PSO optimizer using Nevergrad's ConfiguredPSO with the best parameters
        if algorithm == 'DE':
            optimizer = ng.optimizers.DifferentialEvolution(
                # crossover=crossover,
                # F1=F1,
                # F2=F2,
                popsize=POP_SIZE
            )(parametrization, budget=BUDGET, num_workers=NUM_WORKERS)
        elif algorithm == 'PSO':
            optimizer = ng.optimizers.ConfPSO(
                popsize=POP_SIZE,  # 50 particles
                # omega=0.7,  # Standard inertia weight
                # phip=1.5,  # Cognitive coefficient
                # phig=1.5,  # Social coefficient
            )(parametrization, budget=BUDGET, num_workers=NUM_WORKERS)
        elif algorithm == 'ES':
            # Setup optimizer with suggested parameters
            optimizer = ng.families.EvolutionStrategy(
                # recombination_ratio=recombination_ratio,
                # popsize=popsize,
                # offsprings=offsprings,
                # only_offsprings=only_offsprings
            )(parametrization, budget=BUDGET, num_workers=NUM_WORKERS)
        elif algorithm == 'CMAES':
            optimizer = ng.families.ParametrizedCMA(
                popsize=POP_SIZE
            )(parametrization, budget=BUDGET, num_workers=NUM_WORKERS)

        # optimizer.parametrization.random_state.seed(42)  # Set random seed for different runs

        # Optimization loop
        nfe = 0  # Number of function evaluations
        while nfe < BUDGET:
            # Ask for new candidate solutions (population)
            recommendations = [optimizer.ask() for _ in range(POP_SIZE)]
            nfe += len(recommendations)

            # Initialize a variable to track the recommendation with the minimum fitness
            min_fitness = float('inf')
            best_recommendation = None

            # Loop to find the recommendation with the minimum fitness
            for recommendation in recommendations:
                solution = np.array(recommendation.value)
                fitness = problem(solution)

                # csv_writer.writerow([nfe] + list(solution) + [fitness])
                # Update if this recommendation has the lowest fitness
                if fitness < min_fitness:
                    min_fitness = fitness
                    best_recommendation = (solution, fitness)

                # Inform the optimizer of the fitness value
                optimizer.tell(recommendation, fitness)

            # Write only the best recommendation to the CSV
            if best_recommendation:
                solution, fitness = best_recommendation
                csv_writer2.writerow([nfe] + list(solution) + [fitness])


def create_combined_zip_file(log_dir):
    # Combine all individual logs into a single zip file
    combined_zip_path = os.path.join(log_dir, 'all_results.zip')
    with zipfile.ZipFile(combined_zip_path, 'w') as combined_zip:
        for root, _, files in os.walk(log_dir):
            for file in files:
                if file.endswith('.csv'):
                    file_path = os.path.join(root, file)
                    combined_zip.write(file_path, arcname=os.path.relpath(file_path, log_dir))
    print(f"All results have been combined into: {combined_zip_path}")


def generate_data(pop_size, iteration_algo, problem, proj_dir, num_runs, algorithm, num_instance):
    global NUM_RUNS
    NUM_RUNS = num_runs
    global BUDGET
    BUDGET = iteration_algo * pop_size  # Total number of function evaluations
    global POP_SIZE
    POP_SIZE = pop_size  # Population size for PSO
    global NUM_WORKERS
    NUM_WORKERS = POP_SIZE
    # Record start time for the experiment
    start_time = time.time()
    # Dictionary to store the best parameters for all problems
    best_params_per_problem = {}

    # # Find the best parameters for each problem
    # for problem_id in range(1, 25):
    #     for instance in range(1, 11):
    #         best_params_per_problem[problem_id, instance] = find_best_parameters_for_group(1, 1)

    # lower_bound = np.linspace(-5, 0, NUM_RUNS)
    # upper_bound = np.linspace(0, 5, NUM_RUNS)
    # Run optimization for each problem using its best parameters
    total_iterations = 1 * 10 * num_runs
    with tqdm(total=total_iterations, desc="Optimization Progress", unit="run") as pbar:
        best_params = 0
        # for (problem_id, instance), best_params in best_params_per_problem.items():
        log_dir = f"{proj_dir}/data/{algorithm}_{problem}"
        if os.path.exists(f"{log_dir}_2"):
            return
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(f"{log_dir}_2", exist_ok=True)
        for instance in range(1, num_instance+1):
            for i in range(num_runs):
                # print(f"Run {i + 1}: Lower Bound = {lower}, Upper Bound = {upper}")
                # parametrization = ng.p.Array(shape=(DIMENSION,)).set_bounds(lower_bound, upper_bound)
                run_optimization(problem_id=problem, instance=instance, run_number=i + 1, best_params=best_params, log_dir=log_dir, parametrization=parametrization, algorithm=algorithm)
                # Update progress bar
                pbar.update(1)

        # Create a single zip file after completing all runs
        create_combined_zip_file(log_dir)
        create_combined_zip_file(f"{log_dir}_2")

    # Record end time for the experiment
    end_time = time.time()
    time_elapsed = end_time - start_time
    print(f"Time elapsed: {time_elapsed:.2f} seconds")
