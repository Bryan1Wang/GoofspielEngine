"""Goofspiel (Game of Pure Strategy) engine.

Basic rules:
  * One suit of cards forms the prize pool, revealed one per round.
  * Each player holds a full suit of bidding cards (same values).
  * Each round, players simultaneously bid one card for the revealed prize.
  * The highest bid wins the prize; on a tie the prize is carried over
    (added to the next round's prize). On the final round, a tied prize
    is discarded instead.
  * Bid cards are discarded regardless of outcome.
  * The player with the most total prize value wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .card import Card, Rank, Suit
from .player import Player


@dataclass
class RoundResult:
    prize: Card
    carried_value: int  # jackpot value added to this prize
    total_value: int    # prize.value + carried_value
    bids: List[Tuple[Player, Card]] = field(default_factory=list)
    winner: Optional[Player] = None
    prize_awarded: bool = False
    carried: bool = False  # True if this round's prize carried to next
    player_result: dict = field(default_factory=dict)  # player -> 'won'|'lost'|'tie'


@dataclass
class GameState:
    """Immutable snapshot of a game in progress."""

    round_number: int
    prize_pool: List[Card]
    current_prize: Optional[Card]
    carryover: int
    hands: dict  # player -> list of remaining bid cards
    scores: dict  # player -> int
    results: List[RoundResult] = field(default_factory=list)
    finished: bool = False
    winner: Optional[Player] = None


class Game:
    """Manages a Goofspiel match between two or more players."""

    def __init__(
        self,
        players: List[Player],
        prize_suit: Suit = Suit.HEARTS,
        bid_suit: Suit = Suit.SPADES,
        min_rank: Rank = Rank.ACE,
        max_rank: Rank = Rank.KING,
    ) -> None:
        if len(players) < 2:
            raise ValueError("need at least 2 players")
        self.players = list(players)
        self.prize_suit = prize_suit
        self.bid_suit = bid_suit
        self.min_rank = min_rank
        self.max_rank = max_rank

        self.prize_deck: List[Card] = [
            Card(rank, prize_suit)
            for rank in range(min_rank, max_rank + 1)
        ]
        import random
        random.shuffle(self.prize_deck)

        self.hands: dict = {
            p: [Card(rank, bid_suit) for rank in range(min_rank, max_rank + 1)]
            for p in self.players
        }
        self.scores: dict = {p: 0 for p in self.players}
        for p in self.players:
            p.score = 0
        self.round_number: int = 0
        self.results: List[RoundResult] = []
        self.carryover: int = 0

    # ------------------------------------------------------------------ #
    def snapshot(self) -> GameState:
        return GameState(
            round_number=self.round_number,
            prize_pool=list(self.prize_deck),
            current_prize=self.prize_deck[0] if self.prize_deck else None,
            carryover=self.carryover,
            hands={p: list(h) for p, h in self.hands.items()},
            scores=dict(self.scores),
            results=list(self.results),
            finished=not self.prize_deck,
            winner=self._compute_winner() if not self.prize_deck else None,
        )

    def _compute_winner(self) -> Optional[Player]:
        if not self.players:
            return None
        best = max(self.players, key=lambda p: self.scores[p])
        top = self.scores[best]
        if sum(1 for p in self.players if self.scores[p] == top) > 1:
            return None
        return best

    def _resolve_round(
        self,
        prize: Card,
        carried_value: int,
        bids: List[Tuple[Player, Card]],
        is_final: bool,
    ) -> RoundResult:
        total_value = prize.value + carried_value
        result = RoundResult(
            prize=prize,
            carried_value=carried_value,
            total_value=total_value,
            bids=list(bids),
        )
        max_bid = max(card for _, card in bids)
        winners = [p for p, card in bids if card == max_bid]

        # Per-player result from each bidder's perspective.
        player_result: dict = {p: "tie" for p, _ in bids}
        if len(winners) == 1:
            result.winner = winners[0]
            result.prize_awarded = True
            self.scores[winners[0]] += total_value
            winners[0].score += total_value
            result.carried = False
            self.carryover = 0
            player_result[winners[0]] = "won"
            for p, _ in bids:
                if p is not winners[0]:
                    player_result[p] = "lost"
        else:
            # Tie: carry over unless it is the final round.
            if is_final:
                result.carried = False
                self.carryover = 0
            else:
                result.carried = True
                self.carryover = total_value
        result.player_result = player_result
        return result

    def play_round(self) -> RoundResult:
        """Play a single round. Returns the RoundResult."""
        if not self.prize_deck:
            raise RuntimeError("no prize cards left; game is finished")

        self.round_number += 1
        prize = self.prize_deck.pop(0)
        is_final = len(self.prize_deck) == 0
        carried_value = self.carryover

        context = {
            "round": self.round_number,
            "scores": dict(self.scores),
            "prizes_remaining": len(self.prize_deck),
            "carryover": self.carryover,
            "remaining_prize_ranks": [prize.rank] + [c.rank for c in self.prize_deck],
        }

        bids: List[Tuple[Player, Card]] = []
        for player in self.players:
            hand = self.hands[player]
            card = player.bid(prize, hand, context)
            if card not in hand:
                raise ValueError(f"{player.name} bid {card} not in hand")
            bids.append((player, card))

        for player, card in bids:
            self.hands[player].remove(card)

        result = self._resolve_round(prize, carried_value, bids, is_final)
        self.results.append(result)

        # Let every player observe how the round resolved.
        bid_map = dict(bids)
        for player in self.players:
            opp_card = None
            for p, c in bids:
                if p is not player:
                    opp_card = c
                    break
            player.observe(bid_map[player], opp_card, prize, result.player_result.get(player, "tie"))

        return result

    def play(self) -> GameState:
        """Play the game to completion and return the final state."""
        while self.prize_deck:
            self.play_round()
        return self.snapshot()
