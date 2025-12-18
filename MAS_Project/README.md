# LLM-Enhanced Multi-Agent Trading System

**Course:** Multi-Agent Systems and Simulation (MAS-M2-SIA)
**Supervisor:**  Prof. linda Belkessa
**Authors:** [Maryam Alavi, Nada Latrach, Montaha Mchiri]

## 1. Project Overview
This project simulates a financial market using the **Mesa** framework, integrating **Generative AI (Google Gemini 2.5)** to create cognitive agents.

The simulation explores the interaction between:
1.  **Reactive Agents:** Standard algorithmic traders (Momentum, Contrarian, Noise) that rely on numerical price history.
2.  **Cognitive Agents:** LLM-driven traders that perceive unstructured financial news, interpret sentiment and risk, and form trading intentions based on semantic reasoning.

The system demonstrates **Emergent Behavior** (volatility clustering) and utilizes **Stigmergic Coordination** via a Continuous Double Auction (CDA) order book.

## 2. Architecture
* **Environment:** A discrete-time stock market (`MarketModel`) operating as a central auctioneer.
* **Interaction:** Agents coordinate indirectly via the Order Book (Stigmergy).
* **LLM Pipeline:**
    * **Input:** Real-world financial headlines.
    * **Processing:** `Gemini-2.5-Flash` converts text to JSON Signals `{Sentiment, Risk}`.
    * **Decision:** Agents use these signals to adjust their trading thresholds dynamically.

## 3. Project Structure
* `agents.py`: Defines the agent hierarchy (`TraderAgent`, `MomentumTrader`, `ContrarianTrader` , `LLMTrader`).
* `market.py`: Defines the `MarketModel` environment and Order Matching engine.
* `llm_client.py`: Handles the connection to Google Gemini API with strict JSON parsing.
* `run.py`: Runs a single visual simulation with real-time graphs (Best for Demo).
* `run_experiments.py`: Runs 50+ batch simulations to collect data for analysis (Best for Experiments).
* `plot_scenarios.py`: Creating figures on emergent behavior and scenario comparison based on the results extracted 
* from `run_experiments.py` 
* `data/`: Contains the input CSV for news headlines.

## 4. Installation

### Prerequisites
* Python 3.9 or higher
* A Google Cloud API Key (for Gemini)

### Setup
1.  Clone the repository or extract the zip file.
2.  Install the dependencies:
    ```bash
    pip install -r requirements.txt
    ```

### API Key Configuration
The system requires the `GOOGLE_API_KEY` environment variable to access the Gemini LLM.

* **If using an IDE (PyCharm/VS Code):** Add `GOOGLE_API_KEY=your_key_here` to your **Run Configuration** environment variables.
* **If using Terminal:**
    * Windows: `$env:GOOGLE_API_KEY="your_key"`
    * Mac/Linux: `export GOOGLE_API_KEY="your_key"`

*Note: If no key is found, the system will default to a fallback heuristic mode (non-LLM).*

## 5. Usage

### Option A: Run the Visual Demo (Presentation Mode)
**Pre-requisite:**
Due to GitHub file size limits, the dataset is hosted externally.
1. [**Download the Dataset (CSV)**](https://drive.google.com/file/d/16vpsNT16dh_XYXqKJwSj6DEjb1njL0Qc/view?usp=sharing)
2. Place the downloaded file inside the `MAS_Project/data/` folder.
3. Ensure the filename is exactly `analyst_ratings_processed.csv`.

Once the data is ready, run:
```bash
python run.py
```
---

### Option B: Run the Experiments (Analysis Mode)

This runs the batch simulation (**50 runs per scenario**) to compare **Baseline vs. AI Agents** and generates CSV reports for statistical analysis.

```bash
python run_experiments.py
```

## Key Features

* Continuous Double Auction: Real-time matching of bids and asks (order book style).

* Heterogeneous Agents: 5 different strategy types competing in the same market.

* Realistic Latency: LLM API calls mimic real-world information processing delays.

* Data Collection: Captures step-by-step wealth and portfolio evolution for analysis.


