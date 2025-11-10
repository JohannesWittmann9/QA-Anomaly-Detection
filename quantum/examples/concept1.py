import dimod

'''
Minimize sum_{i<j} w_ij * (x_i - x_j)^2 + λ * sum_i x_i

=> sum_{i<j} w_ij * (x_i + x_j - 2x_ix_j) + λ * sum_i x_i

Linear terms: sum w_ij * (x_i + x_j) + λ * sum x_i
            => Q_ii = sum_{j != i} w_ij + λ 
                    = sum_{i < j} w_ij + sum_{j < i} w_ji + λ
                    
Quadratic terms: sum -2 * w_ij * x_ix_j
            => Q_ij = -2 * w_ij
            
Small example values:
    w = {
        (0, 1): 2,
        (0, 2): 1,
        (1, 2): 3
        }
    λ = 1.5
    
    =>  Q_00 = w_01 + w_02 + λ = 2 + 1 + 1.5 = 4.5
        Q_11 = w_12 + w_01 + λ = 3 + 2 + 1.5 = 6.5
        Q_22 = w_02 + w_12 + λ = 1 + 3 + 1.5 = 5.5
            
    =>  Q_01 = -2 * w_01 = -2 * 2 = -4
        Q_02 = -2 * w_02 = -2 * 1 = -2
        Q_12 = -2 * w_12 = -2 * 3 = -6
        
    Solution: y = 0
               x_0 = x_1 = x_2 = 0
               
    Solution equals from sampler -> so Qubo matrix is working?
    Needs to be tested with other examples
'''

linear = {0: 4.5, 1: 6.5, 2: 5.5}
quadratic = {(0, 1): -4, (0, 2): -2, (1, 2): -6}
offset = 0.0
vartype = dimod.BINARY

bqm = dimod.BinaryQuadraticModel(linear, quadratic, offset, vartype)

sampler = dimod.ExactSolver()
sample_set = sampler.sample(bqm)
print("Using ExactSolver()")
print(sample_set)

print("#" * 40 + "Solution" + "#" * 40)

# Get possible best? solution
best_sample = sample_set.first.sample   # The binary vector (dict form)
best_energy = sample_set.first.energy   # Minimum energy (objective value)
print("Best solution (variable values):", best_sample)
print("Objective value (energy):", best_energy)


print("#" * 80)

sampler = dimod.SimulatedAnnealingSampler()
sample_set = sampler.sample(bqm)
print("Using SimulatedAnnlearingSampler()")
print(sample_set)

print("#" * 40 + "Solution" + "#" * 40)
best_sample = sample_set.first.sample   # The binary vector (dict form)
best_energy = sample_set.first.energy   # Minimum energy (objective value)
print("Best solution (variable values):", best_sample)
print("Objective value (energy):", best_energy)