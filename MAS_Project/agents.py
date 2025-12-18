# agents.py
import random
from mesa import Agent


class TraderAgent(Agent):
    """
    Base trader.
    Settlement happens in MarketModel.match_orders().
    Also tracks last_action for plots: BUY / SELL / HOLD.
    """

    def __init__(self, unique_id, model, initial_cash=10000, initial_stocks=100):
        super().__init__(unique_id, model)
        self.cash = float(initial_cash)
        self.stocks = int(initial_stocks)
        self.strategy = self.__class__.__name__
        self.last_action = "HOLD"

    def place_order(self, order_type, quantity, price):
        quantity = int(max(0, quantity))
        price = float(max(0.0, price))
        if quantity == 0 or price <= 0:
            return

        if order_type == "BUY":
            if self.cash >= quantity * price:
                self.last_action = "BUY"
                self.model.submit_order(self.unique_id, "BUY", quantity, price)

        elif order_type == "SELL":
            if self.stocks >= quantity:
                self.last_action = "SELL"
                self.model.submit_order(self.unique_id, "SELL", quantity, price)


class MarketMaker(TraderAgent):
    """
    Liquidity provider: posts both sides.
    We'll exclude it from the action-distribution plot because it does both.
    """
    def step(self):
        self.last_action = "HOLD"
        current = self.model.current_price
        spread = self.model.mm_spread
        qty = self.model.mm_qty

        self.place_order("BUY", qty, current * (1 - spread))
        self.place_order("SELL", qty, current * (1 + spread))


class NoiseTrader(TraderAgent):
    def step(self):
        self.last_action = "HOLD"
        if random.random() < self.model.noise_trade_prob:
            action = random.choice(["BUY", "SELL"])
            current = self.model.current_price

            # Crossing quotes => more matches
            if action == "BUY":
                price = current * random.uniform(1.00, 1.02)
            else:
                price = current * random.uniform(0.98, 1.00)

            self.place_order(action, self.model.noise_qty, price)


class MomentumTrader(TraderAgent):
    def step(self):
        self.last_action = "HOLD"
        h = self.model.price_history
        if len(h) < 5:
            return

        short = sum(h[-3:]) / 3
        long = sum(h[-5:]) / 5
        current = self.model.current_price

        if short > long * 1.002:
            self.place_order("BUY", 5, current * 1.005)
        elif short < long * 0.998:
            self.place_order("SELL", 5, current * 0.995)


class ContrarianTrader(TraderAgent):
    def step(self):
        self.last_action = "HOLD"
        h = self.model.price_history
        if len(h) < 5:
            return

        avg = sum(h[-5:]) / 5
        current = self.model.current_price

        if current > avg * 1.01:
            self.place_order("SELL", 7, current * 0.998)
        elif current < avg * 0.99:
            self.place_order("BUY", 7, current * 1.002)


class CautiousLLMTrader(TraderAgent):
    def step(self):
        self.last_action = "HOLD"
        sig = self.model.current_signal
        if not sig:
            return

        s = float(sig.get("sentiment", 0.0))
        r = float(sig.get("risk", 0.5))
        because = sig.get("summary", "n/a")
        src = sig.get("source", "n/a")

        if abs(s) > 0.60 and r < 0.70:
            if s > 0:
                self.place_order("BUY", 2, self.model.current_price * 1.01)
                print(f"  [AI Cautious] BUY because: {because} | s={s:.2f} r={r:.2f} ({src})")
            else:
                self.place_order("SELL", 2, self.model.current_price * 0.99)
                print(f"  [AI Cautious] SELL because: {because} | s={s:.2f} r={r:.2f} ({src})")


class AggressiveLLMTrader(TraderAgent):
    def step(self):
        self.last_action = "HOLD"
        sig = self.model.current_signal
        if not sig:
            return

        s = float(sig.get("sentiment", 0.0))
        r = float(sig.get("risk", 0.5))
        because = sig.get("summary", "n/a")
        src = sig.get("source", "n/a")

        if abs(s) > 0.20:
            if s > 0:
                self.place_order("BUY", 20, self.model.current_price * 1.03)
                print(f"  [AI Aggressive] BUY because: {because} | s={s:.2f} r={r:.2f} ({src})")
            else:
                self.place_order("SELL", 20, self.model.current_price * 0.97)
                print(f"  [AI Aggressive] SELL because: {because} | s={s:.2f} r={r:.2f} ({src})")
