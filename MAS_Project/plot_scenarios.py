import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

AGENTS_RAW = "experiment_agent_index_raw.csv"
MODEL_RAW  = "experiment_model_metrics_raw.csv"

def plot_scenario_comparison():
    # Figure 1 (strong): mean±std final portfolio index by agent_type & scenario
    df = pd.read_csv(AGENTS_RAW)

    # Keep the most relevant agent types
    keep_types = ["random", "trend", "contrarian", "llm_cautious", "llm_aggressive"]
    df = df[df["agent_type"].isin(keep_types)]

    g = df.groupby(["scenario", "agent_type"])["portfolio_index"].agg(["mean","std"]).reset_index()

    scenarios = list(g["scenario"].unique())
    agent_types = keep_types

    x = np.arange(len(agent_types))
    width = 0.18

    plt.figure(figsize=(12, 5))

    for i, scen in enumerate(scenarios):
        sub = g[g["scenario"] == scen].set_index("agent_type").reindex(agent_types)
        means = sub["mean"].to_numpy()
        stds  = sub["std"].to_numpy()
        plt.bar(x + i*width, means, width=width, yerr=stds, capsize=3, label=scen)

    plt.title("Scenario comparison: final portfolio index (mean ± std), N=50")
    plt.xlabel("Agent type")
    plt.ylabel("Portfolio index (start=1000)")
    plt.xticks(x + width*(len(scenarios)-1)/2, agent_types, rotation=20)
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_emergence_metric():
    # Figure 2 (emergence): volatility/volume difference when LLM is on vs off
    # Volatility = std of log returns. :contentReference[oaicite:2]{index=2}
    df = pd.read_csv(MODEL_RAW)

    # Define "LLM OFF" vs "LLM ON" groups using your scenarios
    llm_off = df[df["scenario"] == "baseline"]
    llm_on  = df[df["scenario"] == "both"]

    labels = ["LLM OFF (baseline)", "LLM ON (both)"]
    vol_mean = [llm_off["volatility"].mean(), llm_on["volatility"].mean()]
    vol_std  = [llm_off["volatility"].std(),  llm_on["volatility"].std()]

    plt.figure(figsize=(7, 5))
    x = np.arange(len(labels))
    plt.bar(x, vol_mean, yerr=vol_std, capsize=4)
    plt.title("Emergent behavior: volatility change (N=50)")
    plt.xlabel("Condition")
    plt.ylabel("Volatility (std of log returns)")
    plt.xticks(x, labels, rotation=15)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Optional: same plot for volume (if you want a second metric figure later)
    # volu_mean = [llm_off["avg_volume"].mean(), llm_on["avg_volume"].mean()]
    # volu_std  = [llm_off["avg_volume"].std(),  llm_on["avg_volume"].std()]


if __name__ == "__main__":
    plot_scenario_comparison()
    plot_emergence_metric()
