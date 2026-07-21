import pandas as pd
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

def run_simulation(shots=1000):
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()

    simulator = AerSimulator()
    result = simulator.run(qc, shots=shots).result()
    counts = result.get_counts()

    df = pd.DataFrame(list(counts.items()), columns=['Quantum_State', 'Frequency'])
    df['Probability'] = df['Frequency'] / shots
    return df

if __name__ == "__main__":
    df = run_simulation(shots=2000)
    df.to_csv("data/stellar_quantum_data.csv", index=False)
    print("Saved simulation results to data/stellar_quantum_data.csv")