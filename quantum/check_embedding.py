import dwave_networkx
from minorminer import find_embedding



def check_embedding(qubo_matrix) -> bool:
    try:
        qubo_edges = list(qubo_matrix.keys())
        pegasus = dwave_networkx.pegasus_graph(16)

        embedding = find_embedding(qubo_edges, pegasus.edges(), timeout=60)

        if embedding:
            return True
        else:
            return False
    except Exception as e:
        return False
