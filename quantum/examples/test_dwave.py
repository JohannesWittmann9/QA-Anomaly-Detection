import numpy as np

from quantum.examples.utils import brute_force_solution
from quantum.qubo_generator_dwave import qubo_generator_dwave
from quantum.simulated_annealing_solver import simulated_annealing_solver
from quantum.simulated_exact_solver import simulated_exact_solver

## Test 1
# matrix = np.array([[0, 2, 1], [2, 0, 3], [1, 3, 0]])
# opt_sol, assignment = brute_force_solution(matrix, 1.5)
# linear, qudratic = qubo_generator_dwave(matrix, 1.5)
# solution, energy = simulated_annealing_solver(linear, qudratic, 0.0)
# print(solution)
# print(assignment)

# Beispiel für Anomlie mit x_2 = 1
matrix = np.array([[1, 1, -3], [1, 1, -5], [-3, -5, 0]])
lam = 0.2
opt_sol, assignment = brute_force_solution(matrix, lam)
linear, qudratic = qubo_generator_dwave(matrix, lam)
solution, energy = simulated_annealing_solver(linear, qudratic, 0.0)
solution_exact, energy_exact = simulated_exact_solver(linear, qudratic, 0)
print("Annealer Sol Assignment: " + str(solution))
print("Exact Sol Assignment: " + str(solution_exact))
print("Brute Force Opt-Sol: " + str(opt_sol))
print("Brute Force Assignment: " + str(assignment))

# Beispiel für Anomlie mit x_3 = 1
matrix = np.array([[0, 10, 8, 0.1], [10, 0, 11, -4], [8, 11, 0, -2], [0.1, -4, -2, 0]])
lam = 0.2
opt_sol, assignment = brute_force_solution(matrix, lam)
linear, qudratic = qubo_generator_dwave(matrix, lam)
solution, energy = simulated_annealing_solver(linear, qudratic, 0.0)
solution_exact, energy_exact = simulated_exact_solver(linear, qudratic, 0)
print("Annealer Sol Assignment: " + str(solution))
print("Exact Sol Assignment: " + str(solution_exact))
print("Brute Force Opt-Sol: " + str(opt_sol))
print("Brute Force Assignment: " + str(assignment))


# ## Test 2
# similarity_matrix = np.array([[0, 4, 2], [4, 0, 5], [2, 5, 0]])
# expected_solution = np.array([0, 0, 0])
# test_dwave(similarity_matrix, expected_solution, 2, 0.0)
#
# ## Test 3
# similarity_matrix = np.array([[0, 3, 1, 4], [3, 0, 2, 1], [1, 2, 0 ,5], [4, 1, 5, 0]])
# expected_solution = np.array([0, 0, 0, 0])
# test_dwave(similarity_matrix, expected_solution, 2, 0.0)
#
# ## Test 4
# similarity_matrix = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]])
# expected_solution = np.array([0, 0, 0])
# test_dwave(similarity_matrix, expected_solution, 0.5, 0.0)
#
# ## Test 5
# similarity_matrix = np.array([[0, 10, 0], [10, 0, 0], [0, 0, 0]])
# expected_solution = np.array([0, 0, 0])
# test_dwave(similarity_matrix, expected_solution, 1, 0.0)


# similarity_matrix = np.array([[0,1,1],[0,1,1],[0,1,1]])
# expected_solution = np.array([0, 0, 0])
# test_dwave(similarity_matrix, expected_solution, 0.2, 0.0)
