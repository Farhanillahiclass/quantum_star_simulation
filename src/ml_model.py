import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

def train_and_plot():
    # Read simulation data
    df = pd.read_csv("data/stellar_quantum_data.csv")
    print("Loaded Data:\n", df)

    # Plot & Save chart for GitHub README
    plt.figure(figsize=(6, 4))
    plt.bar(df['Quantum_State'], df['Frequency'], color=['#2ecc71', '#9b59b6'])
    plt.xlabel('Quantum State')
    plt.ylabel('Frequency')
    plt.title('Quantum Star Simulation')
    plt.savefig('quantum_state_plot.png')
    print("Saved chart as 'quantum_state_plot.png'")

if __name__ == "__main__":
    train_and_plot()