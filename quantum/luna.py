import os

import numpy as np
from dotenv import load_dotenv
from luna_quantum import LunaSolve
from luna_quantum._core import Vtype
from luna_quantum.client.schemas.qpu_token.qpu_token import GroupQpuToken
from luna_quantum.solve.parameters.algorithms import QuantumAnnealing
from luna_quantum.solve.parameters.backends import DWaveQpu
from luna_quantum.translator import QuboTranslator

from evaluation_scripts.evaluation.evaluation import evaluate_list_of_sol

# For detailed docs, please consult https://docs.aqarios.com/
# USE PYTHON VERSION that is >=3.11.0

load_dotenv()

LUNA_API_KEY = os.getenv("LUNA_API_KEY")

# authenticate to access luna using api token as credentials
LunaSolve.authenticate(LUNA_API_KEY)

# connect to the DWave backend to be able to access their QPUs using the specified group token
group_qpu_token = GroupQpuToken(name="LMU_QCP_S25_SAP_new")
backend = DWaveQpu(token=group_qpu_token)

# Define a qubo matrix to be solved

# Define QUBO as a matrix
q = np.array([[1.0, -1.0], [-1.0, 2.0]])

model = QuboTranslator.to_aq(q, name="QUBO matrix", vtype=Vtype.Binary)
print(model)

# select the hyperparameters for the quantum annealing process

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
    num_reads=1,
    programming_thermalization=None,
    readout_thermalization=None,
    reduce_intersample_correlation=False,
    reinitialize_state=None
)

# run the solver and print the solution
solve_job = algorithm.run(model, name="test-qa")
solution = solve_job.result()
print(solution)