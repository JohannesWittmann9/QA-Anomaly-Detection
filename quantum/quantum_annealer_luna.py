import numpy as np
from luna_quantum import Vtype
from luna_quantum.solve.parameters.algorithms import LeapHybridBqm, QuantumAnnealing
from luna_quantum.translator import QuboTranslator


def quantum_annealer_luna(qubo_matrix, backend):
    model = QuboTranslator.to_aq(qubo_matrix, name="QUBO matrix", vtype=Vtype.Binary)

    algorithm = QuantumAnnealing(
        backend=backend,
        anneal_offsets=None,
        anneal_schedule=None,
        annealing_time=None,
        auto_scale=None,
        fast_anneal=False,
        flux_biases=None,
        flux_drift_compensation=True,
        h_gain_schedule=None,
        initial_state=None,
        max_answers=None,
        num_reads=1000,
        programming_thermalization=None,
        readout_thermalization=None,
        reduce_intersample_correlation=False,
        reinitialize_state=None
    )

    solve_job = algorithm.run(model, name="test-qa")
    result = solve_job.result()
    print(solve_job.get_status(status_source='remote'))
    print(solve_job.error_message)
    samples = np.array(result.samples.tolist())
    solution = model.evaluate(result)
    run_time = solution.runtime

    return samples, run_time.total_seconds
