# run.py
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from market import MarketModel


def load_news_data():
    csv_path = "MAS_Project/data/analyst_ratings_processed.csv"

    try:
        df = pd.read_csv(csv_path, nrows=300)
        print("File loaded successfully!")

        if "title" in df.columns:
            return df["title"].astype(str).tolist()
        if "headline" in df.columns:
            return df["headline"].astype(str).tolist()

        for col in df.columns:
            if df[col].dtype == "object":
                return df[col].astype(str).tolist()

        return ["Market continues..."] * 200

    except Exception as e:
        print(f"Error loading CSV ({e}). Using dummy data.")
        return [
            "Market is quiet today.",
            "Investors are celebrating record profits.",
            "Rumors of a regulation scandal surfacing.",
            "BREAKING: Major bank declares bankruptcy!",
            "Government announces bailout plan.",
            "Market stabilizing after the crash.",
        ] * 40


def run_single_simulation(sim_length=100):
    news = load_news_data()
    sim_length = min(len(news), sim_length)
    print(f"Starting MAS Trading Simulation with {sim_length} rounds...")

    # DEMO MODE: live Gemini (no precomputed signals)
    model = MarketModel(
        news_data=news[:sim_length],
        num_agents=15,
        seed=42,
        include_market_maker=True,
        enable_llm_signal=True,
        precomputed_signals=None,   # IMPORTANT: live calls for run.py demo
        verbose=True
    )

    # Nice for video: show what agents are in the market
    print("\nActive agents in this run:")
    for a in model.schedule.agents:
        print(f" - ID={a.unique_id} | strategy={a.strategy}")

    for _ in range(sim_length):
        model.step()

    df_model = model.datacollector.get_model_vars_dataframe()
    df_agent = model.datacollector.get_agent_vars_dataframe()

    return df_model, df_agent


if __name__ == "__main__":
    df_model, df_agent = run_single_simulation(sim_length=100)

    time_steps = range(len(df_model))

    # --- Graph 1: Price ---
    plt.figure(figsize=(10, 4))
    plt.plot(time_steps, df_model["Price"], linewidth=2)
    plt.title("Price evolution with mixed agents")
    plt.xlabel("Round")
    plt.ylabel("Price")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # --- Graph 2: Volume ---
    plt.figure(figsize=(10, 4))
    plt.bar(time_steps, df_model["Volume"], alpha=0.7)
    plt.title("Trading Volume per Step")
    plt.xlabel("Time Step")
    plt.ylabel("Shares Traded")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

    # --- Graph 3: Sentiment + Risk ---
    # (These columns exist if your market.py collects them. If not, skip safely.)
    if "Sentiment" in df_model.columns and "Risk" in df_model.columns:
        plt.figure(figsize=(10, 4))
        plt.plot(time_steps, df_model["Sentiment"], linewidth=2, label="Sentiment (-1..1)")
        plt.plot(time_steps, df_model["Risk"], linewidth=2, label="Risk (0..1)")
        plt.title("LLM Broadcast Signal")
        plt.xlabel("Time Step")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()
    else:
        print("Skipping Sentiment/Risk plot (columns not found in model dataframe).")

    # ---- Prepare agent dataframe ----
    df_a = df_agent.reset_index().copy()
    df_m = df_model.reset_index().rename(columns={"index": "Step"}).copy()

    # Determine Step column name
    if "Step" not in df_a.columns:
        if "level_0" in df_a.columns:
            df_a = df_a.rename(columns={"level_0": "Step"})
        else:
            raise RuntimeError("Could not find Step column in agent dataframe.")

    # Detect AgentID column
    agent_id_col = None
    for c in ["AgentID", "agent_id", "level_1"]:
        if c in df_a.columns:
            agent_id_col = c
            break
    if agent_id_col is None:
        for c in df_a.columns:
            if "id" in c.lower():
                agent_id_col = c
                break
    if agent_id_col is None:
        raise RuntimeError("Could not detect agent id column in agent dataframe.")

    # Merge price into agent df and compute wealth
    df_a = df_a.merge(df_m[["Step", "Price"]], on="Step", how="left")
    df_a["Wealth"] = df_a["cash"] + df_a["stocks"] * df_a["Price"]

    # --- Graph 4: Wealth Over Time (Individual Agents) ---
    preferred_ids = {0, 1, 900}  # cautious, aggressive, market maker (if present)
    extra_ids = []
    for uid in df_a[agent_id_col].unique():
        if uid not in preferred_ids:
            extra_ids.append(uid)
        if len(extra_ids) >= 5:
            break
    plot_ids = list(preferred_ids) + extra_ids

    plt.figure(figsize=(12, 6))
    for uid in plot_ids:
        sub = df_a[df_a[agent_id_col] == uid].sort_values("Step")
        if len(sub) == 0:
            continue
        strat = sub["strategy"].iloc[0]
        plt.plot(sub["Step"], sub["Wealth"], linewidth=2, label=f"{strat} (ID {uid})")
    plt.title("Wealth Over Time (Individual Agents)")
    plt.xlabel("Time Step")
    plt.ylabel("Wealth ($)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # --- Graph 5: Average Performance by Strategy ---
    avg = df_a.groupby(["Step", "strategy"])["Wealth"].mean().reset_index()

    plt.figure(figsize=(12, 6))
    for strat in avg["strategy"].unique():
        sub = avg[avg["strategy"] == strat]
        plt.plot(sub["Step"], sub["Wealth"], linewidth=2, label=f"{strat} (Avg)")
    plt.title("Average Performance by Strategy")
    plt.xlabel("Time Step")
    plt.ylabel("Average Wealth ($)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # --- Graph 6: Agent Activity Analysis (Buy/Sell/Hold) ---
    # Representative agent per strategy (excluding MarketMaker)
    rep_ids = {}
    first_rows = df_a.sort_values("Step").drop_duplicates(subset=[agent_id_col])
    for _, row in first_rows.iterrows():
        strat = row["strategy"]
        uid = row[agent_id_col]
        if strat == "MarketMaker":
            continue
        if strat not in rep_ids:
            rep_ids[strat] = uid

    wanted = ["NoiseTrader", "MomentumTrader", "ContrarianTrader", "CautiousLLMTrader", "AggressiveLLMTrader"]
    plot_ids = [rep_ids[s] for s in wanted if s in rep_ids]

    if plot_ids and "action" in df_a.columns:
        sub = df_a[df_a[agent_id_col].isin(plot_ids)].copy()
        counts = sub.groupby([agent_id_col, "strategy", "action"]).size().unstack(fill_value=0)

        for col in ["BUY", "SELL", "HOLD"]:
            if col not in counts.columns:
                counts[col] = 0

        counts = counts.reset_index()
        counts["order"] = counts["strategy"].apply(lambda s: wanted.index(s) if s in wanted else 999)
        counts = counts.sort_values("order")

        labels = [s.replace("Trader", "").lower() for s in counts["strategy"]]
        buy = counts["BUY"].to_numpy()
        sell = counts["SELL"].to_numpy()
        hold = counts["HOLD"].to_numpy()

        x = np.arange(len(labels))
        plt.figure(figsize=(10, 6))
        plt.bar(x, buy, label="Buy")
        plt.bar(x, sell, bottom=buy, label="Sell")
        plt.bar(x, hold, bottom=(buy + sell), label="Hold")
        plt.title("Agent Activity Analysis: Action Distribution")
        plt.xlabel("Agent Strategy")
        plt.ylabel("Number of Rounds")
        plt.xticks(x, labels, rotation=35, ha="right")
        plt.legend()
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.show()
    else:
        print("Skipping action distribution plot (no actions collected or no agents found).")

    # --- Graph 7: Portfolio values by agent (index=1000) ---
    df_a["Step"] = pd.to_numeric(df_a["Step"], errors="coerce")
    df_a[agent_id_col] = pd.to_numeric(df_a[agent_id_col], errors="coerce")
    df_a = df_a.dropna(subset=["Step", agent_id_col]).copy()
    df_a["Step"] = df_a["Step"].astype(int)
    df_a[agent_id_col] = df_a[agent_id_col].astype(int)

    base = (
        df_a.sort_values("Step")
        .groupby(agent_id_col, as_index=False)
        .first()[[agent_id_col, "Wealth", "strategy"]]
        .rename(columns={"Wealth": "BaseWealth"})
    )

    df_idx = df_a.merge(base[[agent_id_col, "BaseWealth"]], on=agent_id_col, how="left")
    df_idx["PortfolioIndex"] = 1000.0 * (df_idx["Wealth"] / df_idx["BaseWealth"])

    # Choose a few agents (exclude market maker to keep scale readable)
    preferred_ids = [0, 1]  # LLM agents
    extra = []
    for uid in df_idx[agent_id_col].unique():
        if uid not in preferred_ids and uid != 900:
            extra.append(uid)
        if len(extra) >= 3:
            break
    plot_ids = preferred_ids + extra

    plt.figure(figsize=(8, 6))
    plotted_any = False
    for uid in plot_ids:
        sub = df_idx[df_idx[agent_id_col] == uid].sort_values("Step")
        if len(sub) == 0:
            continue
        strat = sub["strategy"].iloc[0]
        y = sub["PortfolioIndex"].to_numpy()
        x = sub["Step"].to_numpy()
        if np.all(np.isnan(y)):
            continue
        plt.plot(x, y, linewidth=2, label=f"{strat.lower()}_{uid}")
        plotted_any = True

    if plotted_any:
        plt.title("Portfolio values by agent (index=1000)")
        plt.xlabel("Round")
        plt.ylabel("Portfolio index")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    else:
        print("Portfolio index plot: no valid data to plot (all empty/NaN).")
