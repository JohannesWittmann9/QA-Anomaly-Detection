import os

from dotenv import load_dotenv
from luna_quantum import LunaSolve
from luna_quantum.client.schemas.qpu_token.qpu_token import GroupQpuToken
from luna_quantum.solve.parameters.backends import DWaveQpu


def get_luna_backend():
    load_dotenv()

    LUNA_API_KEY = os.getenv("LUNA_API_KEY")

    # authenticate to access luna using api token as credentials
    LunaSolve.authenticate(LUNA_API_KEY)

    # connect to the DWave backend to be able to access their QPUs using the specified group token
    group_qpu_token = GroupQpuToken(name="LMU_QCP_S25_SAP_final")
    backend = DWaveQpu(token=group_qpu_token)

    return backend