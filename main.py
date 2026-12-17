#!/usr/bin/env python3
"""Breadth-Gated Washout Rotation III — hourly Solana rotation bot.

Protocol: agent-fun/bars-replay/v1, JSON lines on stdin/stdout.  A
``hello`` line describes capital and the symbol universe; each
``batch`` line carries fresh hourly bars plus the account snapshot
and is answered with one ``reply`` holding the orders.  Orders fill
at the next bar's open, and proceeds from sells inside a reply cannot
fund buys in that same reply, so buys are sized against cash on hand.

Strategy: every six tradable hours, rank the universe by a score
blending 6h momentum (weight 0.5), 24h momentum (0.3), and a washout
term (0.6) measuring how far the last close sits below the 36h high —
capitulated names that have stopped falling score well.  Hold up to
three names scoring above +0.7%, weighted inversely to 24h realised
volatility with the calmest name capped at twice the wildest name's
weight and no name above 24% of equity (just under the 25% harness
cap).  Gross exposure is 90% of equity while at least half the
universe closes above its close from 12h ago; below that breadth the
book brakes to 45% and keeps the rest in cash.  A 4.5% trailing stop
from the highest close since entry is checked on every bar, ahead of
any rebalance.  If the score gate has kept total orders under eight
by tradable bar 48, the gate is dropped and the best available names
are taken so the minimum-trade guardrail is still met.

Rebalances trim a holding only when its target falls under 70% of
its current value, and top up only when the target exceeds 130% of
current value plus the minimum order, which keeps turnover (and
fees) down.  Parameters are round numbers on purpose: scoring runs
on 72 fresh hours after the deadline, so robustness and drawdown
control beat any dev-window optimum.  Fully deterministic — no
clock, environment, randomness, files, or network.
"""

import json
import math
import sys

REBALANCE_PERIOD = 6       # tradable bars between rebalances
MAX_NAMES = 3              # most names held at once
SCORE_THRESHOLD = 0.007    # minimum score to be eligible
NAME_CAP = 0.24            # per-name ceiling, fraction of equity
EXPOSURE_STRONG = 0.90     # gross exposure, healthy breadth
EXPOSURE_WEAK = 0.45       # gross exposure under the cash brake
BREADTH_CUTOFF = 0.5       # fraction above 12h-ago close for "strong"
TRAIL_DISTANCE = 0.045     # trailing stop below peak close
SLIPPAGE_BPS = 800
MIN_ORDER_USDC = 5.0
ORDERS_PER_REPLY_CAP = 16
GATE_DROP_BAR = 48         # drop the score gate from this tradable bar
GATE_DROP_ORDERS = 8       # ...if fewer than this many orders were sent


class RotationBot:
    """Bot state: close history per symbol, account snapshot, stop peaks."""

    def __init__(self, hello):
        capital = hello["capital"]
        self.quote_scale = int(capital["quote_scale"])
        self.symbols = {entry["symbol"]: entry for entry in hello["symbols"]}
        self.warmup_bars = int(hello.get("warmup_bars") or 0)
        self.closes = {symbol: [] for symbol in self.symbols}
        self.cash = int(capital["quote_units"])
        self.equity = self.cash
        self.holdings = {}
        self.stop_peaks = {}
        self.orders_sent = 0
        self._next_client_id = 0

    # -- state updates ------------------------------------------------

    def absorb(self, batch):
        for bar in batch.get("bars", []):
            history = self.closes.get(bar.get("symbol"))
            if history is None:
                continue
            try:
                history.append(int(bar["c"]))
            except (KeyError, TypeError, ValueError):
                continue
        account = batch.get("account", {})
        self.cash = int(account.get("cash_quote_units", self.cash))
        self.equity = int(account.get("equity_quote_units", self.equity))
        self.holdings = {
            pos["symbol"]: int(pos["qty"])
            for pos in account.get("positions", [])
            if int(pos.get("qty", 0)) > 0
        }
        # Stop peaks only matter for names still held.
        self.stop_peaks = {s: p for s, p in self.stop_peaks.items()
                           if s in self.holdings}

    def holding_value(self, symbol):
        """Value of the current holding in quote units at the last close."""
        qty = self.holdings.get(symbol, 0)
        history = self.closes.get(symbol)
        if qty <= 0 or not history:
            return 0
        meta = self.symbols[symbol]
        exponent = int(meta["qty_scale"]) + int(meta["price_scale"])
        return qty * history[-1] * 10 ** self.quote_scale // 10 ** exponent

    # -- signals --------------------------------------------------------

    @staticmethod
    def _change_over(closes, hours):
        base = closes[max(0, len(closes) - 1 - hours)]
        return closes[-1] / base - 1.0 if base else 0.0

    def score(self, symbol):
        closes = self.closes[symbol]
        if len(closes) < 7:
            # Momentum needs a full 6h lookback; earlier bars would
            # compare against the very first print instead.
            return None
        # 37 closes span the last 36 hourly intervals, current bar included.
        high_36h = max(closes[-37:])
        washout = 1.0 - closes[-1] / high_36h if high_36h else 0.0
        return (0.5 * self._change_over(closes, 6)
                + 0.3 * self._change_over(closes, 24)
                + 0.6 * washout)

    def volatility(self, symbol):
        closes = self.closes[symbol][-25:]
        returns = [math.log(closes[i] / closes[i - 1])
                   for i in range(1, len(closes)) if closes[i - 1]]
        if len(returns) < 2:
            return 0.01
        mean = sum(returns) / len(returns)
        variance = sum((r - mean) ** 2 for r in returns) / len(returns)
        return max(math.sqrt(variance), 0.002)

    def breadth(self):
        """Share of the universe closing above its close 12h ago."""
        counted = above = 0
        for closes in self.closes.values():
            if len(closes) >= 2:
                counted += 1
                if closes[-1] > closes[max(0, len(closes) - 13)]:
                    above += 1
        return above / counted if counted else 0.0

    # -- orders ---------------------------------------------------------

    def _order(self, side, symbol, field, amount):
        self._next_client_id += 1
        self.orders_sent += 1
        return {"side": side,
                "client_id": "o%d" % self._next_client_id,
                "symbol": symbol,
                field: str(int(amount)),
                "max_slippage_bps": SLIPPAGE_BPS}

    def _stop_orders(self):
        orders = []
        for symbol in sorted(self.holdings):
            history = self.closes.get(symbol)
            if not history:
                continue
            peak = max(self.stop_peaks.get(symbol, history[-1]), history[-1])
            self.stop_peaks[symbol] = peak
            if history[-1] < peak * (1.0 - TRAIL_DISTANCE):
                orders.append(self._order("sell", symbol, "qty",
                                          self.holdings[symbol]))
                self.stop_peaks[symbol] = history[-1]
        return orders

    def _targets(self, tradable_bar):
        ranked = []
        for symbol in sorted(self.symbols):
            value = self.score(symbol)
            if value is not None:
                ranked.append((value, symbol))
        if not ranked:
            return {}
        ranked.sort(key=lambda item: (-item[0], item[1]))

        picked = [s for value, s in ranked if value > SCORE_THRESHOLD][:MAX_NAMES]
        if (not picked and self.orders_sent < GATE_DROP_ORDERS
                and tradable_bar >= GATE_DROP_BAR):
            # The gate starved trading; take the best names available
            # so the minimum-trade guardrail is satisfied anyway.
            picked = [s for _, s in ranked[:MAX_NAMES]]
        if not picked:
            return {}

        gross = EXPOSURE_STRONG if self.breadth() >= BREADTH_CUTOFF else EXPOSURE_WEAK
        inverse_vol = {s: 1.0 / self.volatility(s) for s in picked}
        lightest = min(inverse_vol.values())
        # No name may outweigh the wildest name by more than 2:1.
        inverse_vol = {s: min(v, 2.0 * lightest) for s, v in inverse_vol.items()}
        total = sum(inverse_vol.values())
        return {symbol: int(min(NAME_CAP, gross * weight / total) * self.equity)
                for symbol, weight in inverse_vol.items()}

    def decide(self, seq):
        if seq < self.warmup_bars:
            return []
        stops = self._stop_orders()
        if stops:
            return stops[:ORDERS_PER_REPLY_CAP]

        tradable_bar = seq - self.warmup_bars
        if tradable_bar % REBALANCE_PERIOD != 0 or self.equity <= 0:
            return []

        targets = self._targets(tradable_bar)
        min_order = int(MIN_ORDER_USDC * 10 ** self.quote_scale)
        orders, buy_wishlist = [], []
        for symbol in sorted(self.symbols):
            current = self.holding_value(symbol)
            target = targets.get(symbol, 0)
            held = self.holdings.get(symbol, 0)
            if held > 0 and target < current * 0.7 and current > min_order:
                fraction = min(1.0, (current - target) / current)
                qty = int(held * fraction)
                if qty > 0:
                    orders.append(self._order("sell", symbol, "qty", qty))
            elif target > current * 1.3 + min_order:
                buy_wishlist.append((symbol, target - current))

        # Same-reply sell proceeds are not spendable yet.
        budget = int(self.cash * 0.98)
        for symbol, amount in buy_wishlist:
            amount = min(amount, budget)
            if amount < min_order:
                continue
            orders.append(self._order("buy", symbol,
                                      "notional_quote_units", amount))
            budget -= amount
        return orders[:ORDERS_PER_REPLY_CAP]


def main():
    bot = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict):
            continue
        kind = message.get("type")
        if kind == "hello":
            bot = RotationBot(message)
        elif kind == "batch" and bot is not None:
            bot.absorb(message)
            reply = {"type": "reply", "seq": message["seq"],
                     "orders": bot.decide(int(message["seq"]))}
            sys.stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
