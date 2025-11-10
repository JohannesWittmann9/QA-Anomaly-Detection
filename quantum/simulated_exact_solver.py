import dimod


def simulated_exact_solver(linear: dict, quadratic: dict, offset: float):
    """
    The simulated annealer for dwave (simulated)

    :param linear: Linear coefficients for dimod.
    :param quadratic: Quadratic coefficients for dimod.
    :param offset: The offset
    :return:
        variables: An np dictionary with assignment of the variables
        energy: The energy
    """

    vartype = dimod.Vartype.BINARY
    bqm = dimod.BinaryQuadraticModel(linear, quadratic, offset, vartype)

    sampler = dimod.ExactSolver()
    sample_set = sampler.sample(bqm)

    best_sample = sample_set.first.sample
    best_energy = sample_set.first.energy

    return best_sample, best_energy