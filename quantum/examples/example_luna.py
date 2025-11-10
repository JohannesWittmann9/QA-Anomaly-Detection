import numpy as np

from quantum.examples.utils import brute_force_solution
from quantum.quantum_annealer_luna import quantum_annealer_luna
from quantum.qubo_generator_luna import qubo_generator_luna
from quantum.utils.utils import get_luna_backend

sim_matrix = np.array([[1, 1, -3], [1, 1, -5], [-3, -5, 0]])
lam = 0.2
opt_sol, assignment = brute_force_solution(sim_matrix, lam)

backend = get_luna_backend()
Q = qubo_generator_luna(sim_matrix, lam)

solution = quantum_annealer_luna(Q, backend)

print("Luna Solution:" + str(solution))
print("Brute Force Opt-Sol: " + str(opt_sol))
print("Brute Force Assignment: " + str(assignment))