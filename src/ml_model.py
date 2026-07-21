import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

def generate_quantum_dataset():
    """Simulates parametric quantum circuits across theta angles to create ML dataset."""
    simulator = AerSimulator()
    dataset = []

    print("Simulating Quantum Star States...")
    for theta in np.linspace(0, np.pi, 250):
        qc = QuantumCircuit(2)
        qc.rx(theta, 0)
        qc.cx(0, 1)
        qc.measure_all()
        
        result = simulator.run(qc, shots=1000).result()
        counts = result.get_counts()
        
        c00 = counts.get('00', 0)
        c11 = counts.get('11', 0)
        c01 = counts.get('01', 0)
        c10 = counts.get('10', 0)
        
        entanglement_score = c00 + c11
        label = 1 if entanglement_score > 700 else 0
        
        dataset.append([theta, c00, c11, c01, c10, label])

    df = pd.DataFrame(dataset, columns=['Theta_Angle', 'State_00', 'State_11', 'State_01', 'State_10', 'Core_Stability'])
    df.to_csv("data/stellar_quantum_data.csv", index=False)
    print("Dataset successfully saved to data/stellar_quantum_data.csv!\n")
    return df

def train_and_evaluate_ml(df):
    """Trains a Random Forest Classifier to predict stellar core stability."""
    X = df[['Theta_Angle', 'State_00', 'State_11', 'State_01', 'State_10']]
    y = df['Core_Stability']

    # Fixed syntax typos here: test_size and random_state
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("--- Model Evaluation Report ---")
    print(classification_report(y_test, predictions))

if __name__ == "__main__":
    df = generate_quantum_dataset()
    train_and_evaluate_ml(df)