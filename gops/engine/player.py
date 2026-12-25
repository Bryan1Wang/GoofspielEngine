"""Player abstractions for the Goofspiel engine.

A `Player` decides which card to bid for a given prize. Implement this
interface to add human, rule-based, or ML-driven opponents.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

from .card import Card, Rank, Suit, _SUIT_SYMBOLS


class Player(ABC):
    """A Goofspiel player."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.score: int = 0
        self.history: List[Tuple[Card, Card, Card, str]] = []

    @abstractmethod
    def bid(self, prize: Card, hand: List[Card], context: dict) -> Card:
        """Choose a card from ``hand`` to bid for ``prize``."""

    def observe(self, my_card: Card, opp_card: Card, prize: Card, result: str) -> None:
        self.history.append((my_card, opp_card, prize, result))

    def reset_score(self) -> None:
        self.score = 0
        self.history = []

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.name!r})"


_SYMBOL_TO_SUIT = {sym: s for s, sym in _SUIT_SYMBOLS.items()}


class HumanPlayer(Player):
    """A player that bids via interactive console input."""

    def bid(self, prize: Card, hand: List[Card], context: dict) -> Card:
        while True:
            print(f"\n{self.name}'s turn")
            print(f"  Prize: {prize} (worth {prize.value})")
            print(f"  Hand:  {hand}")
            choice = input(f"  Enter card to bid (e.g. 7\u2660, K\u2663): ").strip()
            try:
                card = self._parse(choice, hand)
            except ValueError as exc:
                print(f"  Invalid: {exc}")
                continue
            return card

    @staticmethod
    def _parse(text: str, hand: List[Card]) -> Card:
        text = text.replace(" ", "").upper()
        rank_part = text[:-1]
        suit_part = text[-1]

        rank_map = {
            "A": 1, "2": 2, "3": 3, "4": 4, "5": 5,
            "6": 6, "7": 7, "8": 8, "9": 9, "10": 10,
            "J": 11, "Q": 12, "K": 13,
        }
        suit_map = {
            "C": "\u2663", "D": "\u2666", "H": "\u2665", "S": "\u2660",
        }

        if rank_part not in rank_map:
            raise ValueError(f"unknown rank {rank_part!r}")
        if suit_part not in suit_map:
            raise ValueError(f"unknown suit {suit_part!r}")

        rank = Rank(rank_map[rank_part])
        suit_symbol = suit_map[suit_part]
        suit = _SYMBOL_TO_SUIT[suit_symbol]

        card = Card(rank, suit)
        if card not in hand:
            raise ValueError(f"{card} is not in your hand")
        return card


class DriverBot(Player):
    """'The Driver' — drives the match by keeping the driver seat.

    Strategy:
      * Track the driver seat: you are the driver if you hold the highest
        remaining bid card. Keeping that seat lets you capture the big
        prizes late in the game.
      * LOW prizes (A-5): sacrificial — play your lowest card, never burn
        a high card on a low prize. A-5 cards are only played on A-5.
      * 6-10 and J-K share one framework (no special J-K saving rule):
        - Calculate remaining points left and the driver seat.
        - Early/mid game: mostly passive — play the lowest 6+ card to keep
          the driver seat, with passivity based on how many high-card
          points (J-Q-K) remain in the deck. Randomize whether to contest
          an early big prize (J-Q-K) or maintain the driver seat.
        - Late game (remaining points low): capture all the big prizes; if
          none remain, contest everything.
      * When contesting: play the smallest card that beats the prize
        (minimal cost), or tie/carry if you cannot beat, or concede the
        lowest 6+ if you cannot beat or tie.
      * When passing: play the lowest 6+ card, preserving high cards.
      * A-5 cards are never played on a 6+ prize.
    """

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._rng = __import__("random").Random()

    def _hand_ranks(self, hand: List[Card]) -> List[int]:
        return sorted(c.rank for c in hand)

    def _find(self, hand: List[Card], rank: int) -> Optional[Card]:
        for c in hand:
            if c.rank == rank:
                return c
        return None

    def _opp_remaining_ranks(self) -> List[int]:
        played = {opp.rank for _, opp, _, _ in self.history}
        return [r for r in range(1, 14) if r not in played]

    def _should_contest(self, is_big: bool, big_remaining: int, remaining_points: int,
                        prize_value: int, is_driver: bool, prize_rank: int,
                        passive_factor: float) -> bool:
        late = remaining_points <= 50
        if late:
            # Toward the end: capture all the big ones; if none remain, contest everything.
            return is_big or big_remaining == 0
        if is_big:
            # Early big prize: randomize whether to capture now or maintain the driver seat.
            p = 0.45 - 0.15 * passive_factor
            if is_driver:
                p += 0.40  # keep driver seat: play aggressively while retaining it
            if not is_driver:
                p += 0.20
            if big_remaining <= 2:
                p += 0.15
            if remaining_points > 0 and prize_value / remaining_points > 0.25:
                p += 0.10
            p = max(0.10, min(0.90, p))
            return self._rng.random() < p
        if prize_rank <= 5:
            return False
        p = 0.15 - 0.10 * passive_factor
        if not is_driver:
            p += 0.15
        if remaining_points > 0 and prize_value / remaining_points > 0.20:
            p += 0.10
        p = max(0.05, min(0.90, p))
        return self._rng.random() < p

    def bid(self, prize: Card, hand: List[Card], context: dict) -> Card:
        hand_ranks = self._hand_ranks(hand)
        if not hand_ranks:
            raise ValueError("empty hand")

        my_highest = hand_ranks[-1]
        opp_ranks = self._opp_remaining_ranks()
        op_highest = max(opp_ranks) if opp_ranks else 0
        opp_used = [r for r in range(1, 14) if r not in opp_ranks]
        opp_max_used = max(opp_used) if opp_used else 0
        is_driver = my_highest > op_highest

        remaining_ranks = context.get("remaining_prize_ranks") or [prize.rank]
        carryover = context.get("carryover", 0)
        remaining_points = sum(remaining_ranks) + carryover
        high_remaining = sum(r for r in remaining_ranks if r >= 11) + carryover
        total_high_points = 36  # 11+12+13
        big_remaining = sum(1 for r in remaining_ranks if r >= 11)
        prize_value = prize.rank + carryover
        is_big = prize.rank >= 11
        passive_factor = high_remaining / total_high_points if total_high_points > 0 else 0.0

        def keeps_driver(card_rank: int) -> bool:
            after = [r for r in hand_ranks if r != card_rank]
            new_highest = after[-1] if after else 0
            return new_highest > op_highest

        def lowest_six_plus() -> int:
            six_plus = [r for r in hand_ranks if r >= 6]
            return six_plus[0] if six_plus else hand_ranks[0]

        contest = self._should_contest(is_big, big_remaining, remaining_points, prize_value,
                                      is_driver, prize.rank, passive_factor)

        # Low prizes: don't burn an A-5 (save them for the worst remaining
        # 6+ prizes). Play a higher card to win/carry the tie, else concede.
        if prize.rank <= 5:
            if contest:
                beaters = [r for r in hand_ranks if r > prize.rank]
                chosen = None
                if is_driver:
                    for b in beaters:
                        if keeps_driver(b):
                            chosen = b
                            break
                else:
                    if beaters:
                        chosen = beaters[0]
                if chosen is not None:
                    return self._find(hand, chosen)
                if prize.rank in hand_ranks and (not is_driver or keeps_driver(prize.rank)):
                    return self._find(hand, prize.rank)
            return self._find(hand, lowest_six_plus())

        if contest:
            beaters = [r for r in hand_ranks if r > prize.rank]
            chosen = None
            if is_driver:
                # Spend only if we keep the driver seat, unless the prize is
                # big enough to risk it (bigger than opp's highest used card).
                for b in beaters:
                    if keeps_driver(b):
                        chosen = b
                        break
                if chosen is None and beaters and (prize_value + carryover) > opp_max_used:
                    chosen = beaters[0]
            else:
                # Not driver: use middle cards freely to win points.
                if beaters:
                    chosen = beaters[0]
            if chosen is not None:
                return self._find(hand, chosen)
            if prize.rank in hand_ranks and (not is_driver or keeps_driver(prize.rank)):
                return self._find(hand, prize.rank)  # tie / carry
            return self._find(hand, lowest_six_plus())  # concede

        # Passive: play lowest 6+ (never A-5 on a 6+ prize).
        return self._find(hand, lowest_six_plus())


class RandomBot(Player):
    """A bot that bids a uniformly random card from its hand."""

    def bid(self, prize: Card, hand: List[Card], context: dict) -> Card:
        import random
        return random.choice(hand)
