from itertools import product
from typing import List

import numpy as np

from quantum.qubo_generator_dwave import qubo_generator_dwave
from quantum.simulated_annealing_solver import simulated_annealing_solver
from quantum.simulated_exact_solver import simulated_exact_solver


def test_dwave(similarity_matrix, expected_solution, lam, offset):
    linear, qudratic = qubo_generator_dwave(similarity_matrix, lam)

    solution, energy = simulated_annealing_solver(linear, qudratic, offset)
    print(solution)
    print(energy)
    x_np = np.array([solution[i] for i in range(len(solution))])
    assert np.array_equal(x_np, expected_solution), "Mismatch: Solution is not optimal"

    solution, energy = simulated_exact_solver(linear, qudratic, offset)
    print(solution)
    print(energy)
    x_np = np.array([solution[i] for i in range(len(solution))])
    assert np.array_equal(x_np, expected_solution), "Mismatch: Solution is not optimal"


def brute_force(similarity_matrix, lam, variable_assignment: dict):
    n = len(variable_assignment)

    sum = 0
    for i in range(n):
        for j in range(n):
            if i < j:
                sum += similarity_matrix[i][j] * (variable_assignment[i] + variable_assignment[j] - (2 * variable_assignment[i] * variable_assignment[j]))
        sum += lam * variable_assignment[i]
    return sum

def get_all_assignments(n) -> List[dict]:
    assignments = []
    for values in product([0, 1], repeat=n):
        assignment = {i: value for i, value in enumerate(values)}
        assignments.append(assignment)
    return assignments

def brute_force_solution(similarity_matrix, lam):
    assignments = get_all_assignments(len(similarity_matrix))
    opt_sol = 1000000
    index_opt_assignment = 0
    for index, assignment in enumerate(assignments):
        sum = brute_force(similarity_matrix, lam, assignment)
        if opt_sol > sum:
            opt_sol = sum
            index_opt_assignment = index
    return opt_sol, assignments[index_opt_assignment]