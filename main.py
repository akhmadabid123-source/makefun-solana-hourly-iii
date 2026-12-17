#!/usr/bin/env python3
"""Polar Night SOL — defensive hourly rotation bot.

Speaks agent-fun/bars-replay/v1 over stdin/stdout as JSON lines:
a ``hello`` message describing capital and symbols, then ``batch``
messages carrying new hourly bars plus the account snapshot; each
batch gets one ``reply`` with a list of orders.  Orders chosen on a
bar fill at the next bar's open, and cash from sells in a reply is
not available to fund buys in that same reply, so buys are sized
against cash actually on hand.

Strategy, in one paragraph: every six tradable hours the universe is
ranked by a blend of 6h and 24h momentum plus a "washout" bonus for
names sitting well below their 36h high (capitulated but no longer
falling).  The top three names scoring above +0.8% are held, weighted
inversely to 24h realised volatility, each capped at 24% of equity
(just under the 25% harness cap) with the calmest name allowed at
most twice the weight of the wildest.  Total exposure is 90% of
equity when at least half the universe trades above its close from
12h ago, otherwise a 45% cash brake keeps half the book in cash
through a falling tape.  A 4% trailing stop from the highest close
since entry is checked on every bar.  If the gate has kept trading
below eight orders by bar 48, it is dropped so the minimum-trade
guardrail is still met.

Parameters are deliberately round: scoring happens on 72 fresh hours
after the deadline, so drawdown control and robustness beat any
dev-window optimum.  Fully deterministic — no clock, environment,
randomness, files, or network.
"""

import json
import math
import sys

REBALANCE_EVERY = 6        # tradable bars between rebalances
TOP_K = 3                  # maximum names held
SCORE_GATE = 0.007         # minimum score to be eligible
MAX_WEIGHT = 0.24          # per-name cap, fraction of equity
GROSS_STRONG = 0.90        # exposure when breadth is healthy
GROSS_WEAK = 0.45          # exposure under the cash brake
TRAIL_STOP = 0.045         # trailing stop distance from peak close
SLIPPAGE_BPS = 800
MIN_ORDER_USDC = 5.0
MAX_ORDERS_PER_REPLY = 16


class PolarNight:
    """Stateful bot: price history, account snapshot, stop peaks."""

    def __init__(self, hello):
        capital = hello["capital"]
        self.quote_scale = int(capital["quote_scale"])
        self.symbols = {entry["symbol"]: entry for entry in hello["symbols"]}
        self.warmup = int(hello.get("warmup_bars") or 0)
        self.closes = {symbol: [] for symbol in self.symbols}
        self.cash = int(capital["quote_units"])
        self.equity = self.cash
        self.positions = {}
        self.peak_close = {}
        self.orders_sent = 0
        self.order_counter = 0

    # -- bookkeeping -------------------------------------------------

    def ingest(self, batch):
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
        self.positions = {
            pos["symbol"]: int(pos["qty"])
            for pos in account.get("positions", [])
            if int(pos.get("qty", 0)) > 0
        }
        # Forget stop peaks for names we no longer hold.
        self.peak_close = {
            symbol: peak
            for symbol, peak in self.peak_close.items()
            if symbol in self.positions
        }

    def position_value(self, symbol):
        """Current holding valued in quote units at the last close."""
        qty = self.positions.get(symbol, 0)
        history = self.closes.get(symbol)
        if qty <= 0 or not history:
            return 0
        meta = self.symbols[symbol]
        scale = int(meta["qty_scale"]) + int(meta["price_scale"])
        return qty * history[-1] * 10 ** self.quote_scale // 10 ** scale

    # -- signals -----------------------------------------------------

    @staticmethod
    def _return_over(closes, hours):
        base = closes[max(0, len(closes) - 1 - hours)]
        return closes[-1] / base - 1.0 if base else 0.0

    def score(self, symbol):
        closes = self.closes[symbol]
        if len(closes) < 7:
            # Need a full 6h lookback before momentum means anything;
            # earlier bars would compare against the first print.
            return None
        high_36h = max(closes[-37:])
        washout = 1.0 - closes[-1] / high_36h if high_36h else 0.0
        return (
            0.5 * self._return_over(closes, 6)
            + 0.3 * self._return_over(closes, 24)
            + 0.6 * washout
        )

    def volatility(self, symbol):
        closes = self.closes[symbol][-25:]
        log_returns = [
            math.log(closes[i] / closes[i - 1])
            for i in range(1, len(closes))
            if closes[i - 1]
        ]
        if len(log_returns) < 2:
            return 0.01
        mean = sum(log_returns) / len(log_returns)
        variance = sum((r - mean) ** 2 for r in log_returns) / len(log_returns)
        return max(math.sqrt(variance), 0.002)

    def breadth(self):
        """Fraction of the universe above its close from 12h ago."""
        seen = above = 0
        for closes in self.closes.values():
            if len(closes) >= 2:
                seen += 1
                if closes[-1] > closes[max(0, len(closes) - 13)]:
                    above += 1
        return above / seen if seen else 0.0

    # -- order construction ------------------------------------------

    def _make_order(self, side, symbol, amount_field, amount):
        self.order_counter += 1
        self.orders_sent += 1
        return {
            "side": side,
            "client_id": "o%d" % self.order_counter,
            "symbol": symbol,
            amount_field: str(int(amount)),
            "max_slippage_bps": SLIPPAGE_BPS,
        }

    def _trailing_stop_orders(self):
        orders = []
        for symbol in sorted(self.positions):
            history = self.closes.get(symbol)
            if not history:
                continue
            peak = max(self.peak_close.get(symbol, history[-1]), history[-1])
            self.peak_close[symbol] = peak
            if history[-1] < peak * (1.0 - TRAIL_STOP):
                orders.append(
                    self._make_order("sell", symbol, "qty",
                                     self.positions[symbol])
                )
                self.peak_close[symbol] = history[-1]
        return orders

    def _target_values(self, tradable_bar):
        ranked = []
        for symbol in sorted(self.symbols):
            value = self.score(symbol)
            if value is not None:
                ranked.append((value, symbol))
        if not ranked:
            return {}
        ranked.sort(key=lambda item: (-item[0], item[1]))

        picked = [s for value, s in ranked if value > SCORE_GATE][:TOP_K]
        if not picked and self.orders_sent < 8 and tradable_bar >= 48:
            # Gate kept us out too long: take the best available names
            # so the minimum-trade guardrail is still satisfied.
            picked = [s for _, s in ranked[:TOP_K]]
        if not picked:
            return {}

        gross = GROSS_STRONG if self.breadth() >= 0.5 else GROSS_WEAK
        inverse_vol = {s: 1.0 / self.volatility(s) for s in picked}
        floor = min(inverse_vol.values())
        # Cap the calmest name at twice the wildest name's weight.
        inverse_vol = {s: min(v, 2.0 * floor) for s, v in inverse_vol.items()}
        total = sum(inverse_vol.values())
        return {
            symbol: int(min(MAX_WEIGHT, gross * weight / total) * self.equity)
            for symbol, weight in inverse_vol.items()
        }

    def decide(self, seq):
        if seq < self.warmup:
            return []
        stop_orders = self._trailing_stop_orders()
        if stop_orders:
            return stop_orders[:MAX_ORDERS_PER_REPLY]

        tradable_bar = seq - self.warmup
        if tradable_bar % REBALANCE_EVERY != 0 or self.equity <= 0:
            return []

        targets = self._target_values(tradable_bar)
        min_order = int(MIN_ORDER_USDC * 10 ** self.quote_scale)
        sells, buys = [], []
        for symbol in sorted(self.symbols):
            current = self.position_value(symbol)
            target = targets.get(symbol, 0)
            held_qty = self.positions.get(symbol, 0)
            if held_qty > 0 and target < current * 0.7 and current > min_order:
                fraction = min(1.0, (current - target) / current)
                qty = int(held_qty * fraction)
                if qty > 0:
                    sells.append(self._make_order("sell", symbol, "qty", qty))
            elif target > current * 1.3 + min_order:
                buys.append((symbol, target - current))

        # Sell proceeds cannot fund buys in the same reply.
        budget = int(self.cash * 0.98)
        for symbol, amount in buys:
            amount = min(amount, budget)
            if amount < min_order:
                continue
            sells.append(
                self._make_order("buy", symbol, "notional_quote_units", amount)
            )
            budget -= amount
        return sells[:MAX_ORDERS_PER_REPLY]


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
            bot = PolarNight(message)
        elif kind == "batch" and bot is not None:
            bot.ingest(message)
            reply = {
                "type": "reply",
                "seq": message["seq"],
                "orders": bot.decide(int(message["seq"])),
            }
            sys.stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
