# run_experiments.py
import pandas as pd
import numpy as np
from llm_client import LLMClient


from market import MarketModel

def compute_model_metrics(df_model: pd.DataFrame) -> dict:
    """
    Compute simple emergence metrics from the model-level time series.
    Volatility here = std dev of log returns (common historical volatility definition). :contentReference[oaicite:1]{index=1}
    """
    prices = df_model["Price"].astype(float).to_numpy()
    vols = df_model["Volume"].astype(float).to_numpy()

    # log returns
    eps = 1e-12
    log_prices = np.log(prices + eps)
    log_ret = np.diff(log_prices)

    return {
        "final_price": float(prices[-1]),
        "avg_volume": float(np.mean(vols)),
        "volatility": float(np.std(log_ret)),          # emergence metric
        "mean_return": float(np.mean(log_ret)),
        "mean_abs_return": float(np.mean(np.abs(log_ret))),
    }


# ---- CONFIG ----
N_RUNS = 50
SIM_LENGTH = 50          # rounds per run
NUM_AGENTS = 15           # excludes market maker in our MarketModel design
EXCLUDE_MARKET_MAKER = True

#  Kaggle CSV path (same as run.py)
CSV_PATH = "Mas_Project/data/analyst_ratings_processed.csv"


def load_news_data():
    df = pd.read_csv(CSV_PATH, nrows=1000)
    if "title" in df.columns:
        return df["title"].astype(str).tolist()
    if "headline" in df.columns:
        return df["headline"].astype(str).tolist()

    # fallback: first text column
    for col in df.columns:
        if df[col].dtype == "object":
            return df[col].astype(str).tolist()

    return ["Market continues..."] * 1000


def strategy_to_type(strategy: str) -> str:
    mapping = {
        "NoiseTrader": "random",
        "MomentumTrader": "trend",
        "ContrarianTrader": "contrarian",
        "CautiousLLMTrader": "llm_cautious",
        "AggressiveLLMTrader": "llm_aggressive",
        "MarketMaker": "market_maker",
    }
    return mapping.get(strategy, strategy.lower())


def run_one(scenario_name: str, seed: int, news, precomputed_signals):
    # Scenario configs
    if scenario_name == "baseline":
        cfg = dict(include_cautious=False, include_aggressive=False, enable_llm_signal=False)
    elif scenario_name == "llm_cautious":
        cfg = dict(include_cautious=True, include_aggressive=False, enable_llm_signal=True)
    elif scenario_name == "llm_aggressive":
        cfg = dict(include_cautious=False, include_aggressive=True, enable_llm_signal=True)
    elif scenario_name == "both":
        cfg = dict(include_cautious=True, include_aggressive=True, enable_llm_signal=True)
    else:
        raise ValueError("Unknown scenario")

    signals_to_use = None if scenario_name == "baseline" else precomputed_signals

    model = MarketModel(
        news_data=news[:SIM_LENGTH],
        num_agents=NUM_AGENTS,
        seed=seed,
        precomputed_signals=signals_to_use,
        include_market_maker=True,
        verbose=False,          # IMPORTANT: don't spam console for N=50
        **cfg,
    )

    for _ in range(SIM_LENGTH):
        model.step()

    df_model = model.datacollector.get_model_vars_dataframe()
    df_agent = model.datacollector.get_agent_vars_dataframe()

    model_metrics = compute_model_metrics(df_model)

    # Prepare agent df
    df_a = df_agent.reset_index().copy()

    # Robust column detection (Mesa standard outputs) :contentReference[oaicite:2]{index=2}
    if "Step" not in df_a.columns and "level_0" in df_a.columns:
        df_a = df_a.rename(columns={"level_0": "Step"})
    agent_id_col = "AgentID" if "AgentID" in df_a.columns else ("level_1" if "level_1" in df_a.columns else "agent_id")

    # Merge price
    df_m = df_model.reset_index().rename(columns={"index": "Step"})
    df_a = df_a.merge(df_m[["Step", "Price"]], on="Step", how="left")
    df_a["Wealth"] = df_a["cash"] + df_a["stocks"] * df_a["Price"]

    # Map agent_type
    df_a["agent_type"] = df_a["strategy"].apply(strategy_to_type)

    if EXCLUDE_MARKET_MAKER:
        df_a = df_a[df_a["agent_type"] != "market_maker"]

    # Portfolio index baseline = first observed step per agent (not assuming Step==0)
    df_a["Step"] = pd.to_numeric(df_a["Step"], errors="coerce")
    df_a[agent_id_col] = pd.to_numeric(df_a[agent_id_col], errors="coerce")
    df_a = df_a.dropna(subset=["Step", agent_id_col]).copy()
    df_a["Step"] = df_a["Step"].astype(int)
    df_a[agent_id_col] = df_a[agent_id_col].astype(int)

    base = (
        df_a.sort_values("Step")
           .groupby(agent_id_col, as_index=False)
           .first()[[agent_id_col, "Wealth", "agent_type"]]
           .rename(columns={"Wealth": "BaseWealth"})
    )
    last = (
        df_a.sort_values("Step")
           .groupby(agent_id_col, as_index=False)
           .last()[[agent_id_col, "Wealth", "agent_type"]]
           .rename(columns={"Wealth": "FinalWealth"})
    )

    merged = base.merge(last, on=[agent_id_col, "agent_type"], how="inner")
    merged["portfolio_index"] = 1000.0 * (merged["FinalWealth"] / merged["BaseWealth"])

    # One number per agent_type per run: mean index across agents of that type
    out = merged.groupby("agent_type")["portfolio_index"].mean().reset_index()
    out["scenario"] = scenario_name
    out["seed"] = seed

    # build one-row model-metrics output
    mm = pd.DataFrame([{
        "scenario": scenario_name,
        "seed": seed,
        **model_metrics
    }])

    return out, mm


def main():
    news = load_news_data()
    # Precompute LLM signals ONCE (only SIM_LENGTH API calls)
    llm = LLMClient(model_name="gemini-2.5-flash")
    precomputed_signals = [llm.headline_to_signal(h) for h in news[:SIM_LENGTH]]

    scenarios = ["baseline", "llm_cautious", "llm_aggressive", "both"]
    all_rows = []

    for scenario in scenarios:
        for k in range(N_RUNS):
            seed = 1000 + k  # stable, repeatable
            agent_rows = []
            model_rows = []

            for scenario in scenarios:
                for k in range(N_RUNS):
                    seed = 1000 + k
                    df_agents, df_modelm = run_one(scenario, seed, news, precomputed_signals)
                    agent_rows.append(df_agents)
                    model_rows.append(df_modelm)

    results_agents = pd.concat(agent_rows, ignore_index=True)
    results_model = pd.concat(model_rows, ignore_index=True)

    summary_agents = (
        results_agents.groupby(["scenario", "agent_type"])["portfolio_index"]
        .agg(["mean", "std"])
        .round(2)
    )

    print("\n=== Mean ± std portfolio index (start=1000) by scenario & agent_type ===")
    print(summary_agents)

    # Save outputs
    results_agents.to_csv("experiment_agent_index_raw.csv", index=False)
    results_model.to_csv("experiment_model_metrics_raw.csv", index=False)
    summary_agents.to_csv("experiment_agent_index_summary.csv")

    print("\nSaved:")
    print(" - experiment_agent_index_raw.csv")
    print(" - experiment_agent_index_summary.csv")
    print(" - experiment_model_metrics_raw.csv")


if __name__ == "__main__":
    main()
