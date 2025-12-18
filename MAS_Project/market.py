# market.py
import pandas as pd
from mesa import Model
from mesa.time import RandomActivation
from mesa.datacollection import DataCollector

from llm_client import LLMClient
from agents import (
    MarketMaker,
    NoiseTrader,
    MomentumTrader,
    ContrarianTrader,
    CautiousLLMTrader,
    AggressiveLLMTrader,
)


class MarketModel(Model):
    def __init__(
        self,
        news_data,
        num_agents=15,
        seed=42,
        precomputed_signals=None,
        include_market_maker=True,
        include_cautious=True,
        include_aggressive=True,
        enable_llm_signal=True,
        verbose=True,
    ):
        super().__init__()
        self.random.seed(seed)
        self.schedule = RandomActivation(self)

        self.verbose = verbose
        self.verbose_agents = verbose

        self.enable_llm_signal = enable_llm_signal
        self.precomputed_signals = precomputed_signals

        # Market params
        self.current_price = 100.0
        self.daily_volume = 0
        self.price_history = [self.current_price]

        # Liquidity knobs
        self.mm_spread = 0.002
        self.mm_qty = 5
        self.noise_trade_prob = 0.6
        self.noise_qty = 1

        # Shared LLM service (only called if enable_llm_signal=True)
        self.llm = LLMClient(model_name="gemini-2.5-flash")

        # News feed
        if isinstance(news_data, pd.DataFrame):
            if "headline" in news_data.columns:
                self.news_data = news_data["headline"].astype(str).tolist()
            elif "title" in news_data.columns:
                self.news_data = news_data["title"].astype(str).tolist()
            else:
                self.news_data = []
        else:
            self.news_data = list(news_data)

        self.current_step = 0
        self.current_headline = None
        self.current_signal = None
        self.order_book = []

        # Agents
        if include_market_maker:
            self.schedule.add(MarketMaker(900, self, initial_cash=20000, initial_stocks=200))

        next_id = 0
        if include_cautious:
            self.schedule.add(CautiousLLMTrader(next_id, self))
            next_id += 1
        if include_aggressive:
            self.schedule.add(AggressiveLLMTrader(next_id, self))
            next_id += 1

        # Fill remaining with non-LLM agents
        # num_agents = total agent count EXCLUDING market maker (simple mental model)
        while next_id < num_agents:
            r = next_id % 3
            if r == 0:
                self.schedule.add(NoiseTrader(next_id, self))
            elif r == 1:
                self.schedule.add(MomentumTrader(next_id, self))
            else:
                self.schedule.add(ContrarianTrader(next_id, self))
            next_id += 1

        self.agent_by_id = {a.unique_id: a for a in self.schedule.agents}

        # Mesa DataCollector docs: model_reporters + agent_reporters. :contentReference[oaicite:1]{index=1}
        self.datacollector = DataCollector(
            model_reporters={
                "Price": "current_price",
                "Volume": "daily_volume",
                "Headline": "current_headline",
                "Sentiment": lambda m: (m.current_signal or {}).get("sentiment", 0.0),
                "Risk": lambda m: (m.current_signal or {}).get("risk", 0.5),
                "SignalSource": lambda m: (m.current_signal or {}).get("source", "none"),
            },
            agent_reporters={
                "cash": "cash",
                "stocks": "stocks",
                "strategy": "strategy",
                "action": lambda a: getattr(a, "last_action", "HOLD"),
            },
        )

    def submit_order(self, agent_id, order_type, quantity, price):
        self.order_book.append(
            {
                "agent_id": int(agent_id),
                "type": str(order_type),
                "quantity": int(quantity),
                "price": float(price),
            }
        )

    def match_orders(self):
        self.daily_volume = 0

        bids = [o for o in self.order_book if o["type"] == "BUY" and o["quantity"] > 0]
        asks = [o for o in self.order_book if o["type"] == "SELL" and o["quantity"] > 0]

        bids.sort(key=lambda x: x["price"], reverse=True)
        asks.sort(key=lambda x: x["price"])

        last_trade_price = None
        i = 0
        j = 0

        while i < len(bids) and j < len(asks):
            bid = bids[i]
            ask = asks[j]

            if bid["price"] < ask["price"]:
                break

            buyer = self.agent_by_id.get(bid["agent_id"])
            seller = self.agent_by_id.get(ask["agent_id"])
            if buyer is None or seller is None:
                i += 1
                j += 1
                continue

            trade_price = (bid["price"] + ask["price"]) / 2.0
            trade_qty = min(bid["quantity"], ask["quantity"])

            max_affordable = int(buyer.cash // trade_price)
            trade_qty = min(trade_qty, max_affordable, seller.stocks)

            if trade_qty <= 0:
                if max_affordable <= 0:
                    i += 1
                if seller.stocks <= 0:
                    j += 1
                continue

            # Settlement
            buyer.cash -= trade_qty * trade_price
            buyer.stocks += trade_qty

            seller.cash += trade_qty * trade_price
            seller.stocks -= trade_qty

            bid["quantity"] -= trade_qty
            ask["quantity"] -= trade_qty

            self.daily_volume += trade_qty
            last_trade_price = trade_price

            if bid["quantity"] == 0:
                i += 1
            if ask["quantity"] == 0:
                j += 1

        if last_trade_price is not None:
            self.current_price = last_trade_price

        self.order_book = []

    def step(self):
        # 1) headline
        if self.current_step < len(self.news_data):
            self.current_headline = self.news_data[self.current_step]
        else:
            self.current_headline = "Market continues..."

        # 2) broadcast signal (optional)
        if self.precomputed_signals is not None and self.current_step < len(self.precomputed_signals):
            self.current_signal = self.precomputed_signals[self.current_step]
        elif self.enable_llm_signal:
            self.current_signal = self.llm.headline_to_signal(self.current_headline)
        else:
            self.current_signal = None

        # 3) agents decide
        self.schedule.step()

        # 4) match
        self.match_orders()

        # 5) record
        self.price_history.append(self.current_price)
        self.datacollector.collect(self)
        self.current_step += 1
