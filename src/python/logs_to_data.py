"""
Log-to-trajectory converter for VGC-Bench.

Parses Pokemon Showdown battle logs and converts them into trajectory data
suitable for imitation learning. Extracts state-action pairs from recorded
battles to create training data for behavior cloning.
"""

import argparse
import asyncio
import json
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from itertools import islice
from pathlib import Path
from threading import Thread

import numpy as np
import numpy.typing as npt

# from imitation.data.types import Trajectory
from poke_env import to_id_str
from poke_env.battle import Pokemon, SPECIAL_MOVES, AbstractBattle, DoubleBattle, Move
from poke_env.environment import DoublesEnv
from poke_env.player import (
    BattleOrder,
    DoubleBattleOrder,
    PassBattleOrder,
    Player,
    SingleBattleOrder,
)
from poke_env.ps_client import AccountConfiguration

# from vgc_bench.src.policy_player import PolicyPlayer
# from vgc_bench.src.utils import chunk_obs_len

# My imports
from embed_state import embed_battle, equivalent_mon

_READER_LOOP: asyncio.AbstractEventLoop | None = None


def _init_worker_loop():
    global _READER_LOOP
    _READER_LOOP = asyncio.new_event_loop()
    Thread(target=_READER_LOOP.run_forever, daemon=True).start()


class LogReader(Player):
    """
    A player that reads and replays battle logs to extract state-action pairs.

    Parses Pokemon Showdown battle logs, simulating the battle progression
    to reconstruct game states and extract the actions taken at each turn.
    Used to convert recorded battles into trajectory data for training.

    Attributes:
        states: List of battle states encountered during log replay.
        actions: List of actions taken at each state.
        next_msg: The next message to process from the log.
    """

    MESSAGES_TO_IGNORE = Player.MESSAGES_TO_IGNORE | {"uhtml"}

    states: list[DoubleBattle]
    actions: list[list[int]]
    msg: str | None

    def __init__(self, *args, **kwargs):
        """Initialize the LogReader with empty state and action lists."""
        super().__init__(start_listening=False, *args, **kwargs)
        self.states = []
        self.actions = []
        self.next_msg = None

        # Keeps track of the pokemon that are brought to the battle and their moves, abilities, and items
        self.static_mons = []
        self.opp_static_mons = []

        async def _noop(*args, **kwargs):
            pass

        self.ps_client.send_message = _noop

    async def _handle_battle_request(
        self, battle: AbstractBattle, maybe_default_order: bool = False
    ):
        """Override to do nothing; log replay handles battle progression."""
        pass

    @staticmethod
    def _prepare_replay_action_space(
        battle: DoubleBattle, known_mons: list[Pokemon] | None = None
    ) -> None:
        """Reconstruct request data that is unavailable when replaying text logs."""
        active_pokemon = battle.active_pokemon
        known_team = known_mons or list(battle.team.values())
        active_ids = {id(pokemon) for pokemon in active_pokemon if pokemon is not None}
        available_switches = [
            equivalent
            for static_mon in known_team
            if (equivalent := equivalent_mon(static_mon, battle.team.values())) is not None
            and not equivalent.fainted
            and id(equivalent) not in active_ids
        ]

        battle._available_moves = [
            list(active.moves.values())[:4] if active is not None and not active.fainted else []
            for active in active_pokemon
        ]
        battle._available_switches = [available_switches.copy() for _ in range(2)]
        battle._force_switch = [active is None or active.fainted for active in active_pokemon]

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        """
        Extract the move choice from the log message and record the state-action pair.

        Args:
            battle: The current battle state.

        Returns:
            The battle order extracted from the log.
        """
        assert self.next_msg is not None
        assert isinstance(battle, DoubleBattle)
        self._prepare_replay_action_space(battle)
        order1 = self.get_order(battle, self.next_msg, 0)
        order2 = self.get_order(battle, self.next_msg, 1)
        order = DoubleBattleOrder(order1, order2)
        action = list(DoublesEnv.order_to_action(order, battle, fake=True))
        battle._can_mega_evolve = [order1.mega, order2.mega]
        battle._can_tera = [order1.terastallize, order2.terastallize]
        has_switch = any(
            isinstance(single_order.order, Pokemon) for single_order in (order1, order2)
        )
        if sum(action) > 0 or has_switch:
            self.states += [deepcopy(battle)]
            self.actions += [action]
        return order

    def teampreview(self, battle: AbstractBattle) -> str:
        """
        Extract teampreview choices from the log and record the state-action pairs.

        Only the lead picks (slot 1 and 2) are recorded here, since those are
        known exactly from the log. The backline state-action pair is deferred to
        follow_log, which adds it only if both backline Pokemon are later revealed.

        Args:
            battle: The current battle state during team preview.

        Returns:
            The team order string for Pokemon Showdown.
        """
        assert self.next_msg is not None
        assert isinstance(battle, DoubleBattle)
        id1 = self.get_teampreview_order(battle, self.next_msg, 0)
        id2 = self.get_teampreview_order(battle, self.next_msg, 1)
        state1 = deepcopy(battle)
        list(battle.team.values())[id1 - 1]._selected_in_teampreview = True
        list(battle.team.values())[id2 - 1]._selected_in_teampreview = True
        order1a = SingleBattleOrder(list(battle.team.values())[id1 - 1])
        order1b = SingleBattleOrder(list(battle.team.values())[id2 - 1])
        order1 = DoubleBattleOrder(order1a, order1b)
        action1 = list(DoublesEnv.order_to_action(order1, battle, fake=True))
        self._teampreview_state2 = deepcopy(battle)
        self.states += [state1]
        self.actions += [action1]
        return ""

    @staticmethod
    def get_order(battle: DoubleBattle, msg: str, pos: int) -> SingleBattleOrder:
        """
        Parse a battle log message to extract the order for a specific slot.

        Args:
            battle: The current battle state.
            msg: The log message containing move/switch information.
            pos: The active slot position (0 or 1).

        Returns:
            The parsed battle order for the specified slot.
        """
        slot = "a" if pos == 0 else "b"
        lines = msg.split("\n")
        order = PassBattleOrder()
        for line in lines:
            if line.startswith(f"|move|{battle.player_role}{slot}: ") and "[from]" not in line:
                [_, _, identifier, move_id, target_identifier, *_] = line.split("|")
                active = battle.active_pokemon[pos]
                assert active is not None, battle.player_role
                if to_id_str(move_id) in SPECIAL_MOVES:
                    move = Move(to_id_str(move_id), gen=battle.gen)
                    battle._available_moves[pos] += [move]
                else:
                    move_id = to_id_str(move_id)
                    move = active.moves.get(move_id)
                    if move is None:
                        move = Move(move_id, gen=battle.gen)
                        active._add_move(move_id)
                    if move not in battle._available_moves[pos]:
                        battle._available_moves[pos].append(move)
                target_lines = [
                    line for line in msg.split("\n") if f"|switch|{target_identifier}" in line
                ]
                target_details = target_lines[0].split("|")[3] if target_lines else ""
                target = (
                    battle.get_pokemon(target_identifier, details=target_details)
                    if ": " in target_identifier
                    else None
                )
                did_mega = f"|-mega|{identifier}|" in msg
                did_tera = f"|-terastallize|{identifier}|" in msg
                order = SingleBattleOrder(
                    move,
                    mega=did_mega,
                    terastallize=did_tera,
                    move_target=battle.to_showdown_target(move, target),
                )
            elif line.startswith(f"|switch|{battle.player_role}{slot}: ") or line.startswith(
                f"|drag|{battle.player_role}{slot}: "
            ):
                [_, _, identifier, details, *_] = line.split("|")
                mon = battle.get_pokemon(identifier, details=details)
                order = SingleBattleOrder(mon)
            elif line.startswith(f"|swap|{battle.player_role}{slot}: "):
                slot = "b" if slot == "a" else "a"
            elif line.startswith("|switch|") or line.startswith("|drag|"):
                [_, _, identifier, details, *_] = line.split("|")
                battle.get_pokemon(identifier, details=details)
        return order

    @staticmethod
    def get_teampreview_order(battle: AbstractBattle, msg: str, pos: int) -> int:
        """
        Parse a log message to determine which Pokemon was sent out at teampreview.

        Args:
            battle: The current battle state.
            msg: The log message containing switch information.
            pos: The active slot position (0 or 1).

        Returns:
            The 1-indexed position of the Pokemon in the team.
        """
        slot = "a" if pos == 0 else "b"
        start = msg.index(f"|switch|{battle.player_role}{slot}: ")
        end = msg.index("\n", start)
        [_, _, identifier, details, *_] = msg[start:end].split("|")
        mon = battle.get_pokemon(identifier, details=details)
        index = list(battle.team.values()).index(mon)
        return index + 1

    async def follow_log(self, tag: str, log: str) -> dict:
        """
        Replay a battle log to extract embedded states and actions.

        Args:
            tag: The battle tag identifier.
            log: The full battle log string.

        Returns:
            A battle embedding containing team preview and action-bearing states.
        """
        self.states = []
        self.actions = []
        tag = f"battle-{tag}"
        self.ps_client._battle_locks[tag] = asyncio.Lock()
        messages = [f">{tag}\n" + m for m in log.split("\n|\n")]
        battle = await self._create_battle(f">{tag}".split("-"))
        assert isinstance(battle, DoubleBattle)
        battle.logger = None
        split_messages = [m.split("|") for m in messages[0].split("\n")]
        await self._handle_battle_message(split_messages)

        # Clone info from battle.team to teampreview_team to account for open team sheet info
        battle.teampreview_team[:] = [deepcopy(p) for p in battle.team.values()]
        battle.teampreview_opponent_team[:] = [deepcopy(p) for p in battle.opponent_team.values()]
        # battle.teampreview_team should now accurately hold open team sheet data

        for i in range(1, len(messages)):
            split_messages = [m.split("|") for m in messages[i].split("\n")]
            self.next_msg = messages[i]
            if i == 1:
                battle._teampreview = True
                self.teampreview(battle)
                battle._teampreview = False
            elif "|switch|" in self.next_msg or "|move|" in self.next_msg:
                self.choose_move(battle)
            await self._handle_battle_message(split_messages)
        self.states += [deepcopy(battle)]

        revealed_indices = [i for i, p in enumerate(battle.team.values(), start=1) if p.revealed]
        non_lead_revealed = [i for i in revealed_indices if i not in self.actions[0]]
        opp_revealed_indices = [
            i for i, p in enumerate(battle.opponent_team.values(), start=1) if p.revealed
        ]
        opp_non_lead_revealed = [i for i in opp_revealed_indices if i not in self.actions[0]]

        # Correlate the list of pokemon chosen to the list of pokemon in teampreview
        self.static_mons = []
        self.opp_static_mons = []
        for i in revealed_indices:
            static_mon = equivalent_mon(list(battle.team.values())[i - 1], battle.teampreview_team)
            if i in non_lead_revealed:
                self.static_mons.append(static_mon)
            else:
                self.static_mons.insert(0, static_mon)
        for i in opp_revealed_indices:
            static_mon = equivalent_mon(
                list(battle.opponent_team.values())[i - 1], battle.teampreview_opponent_team
            )
            if i in opp_non_lead_revealed:
                self.opp_static_mons.append(static_mon)
            else:
                self.opp_static_mons.insert(0, static_mon)

        if len(non_lead_revealed) > 1:
            assert len(non_lead_revealed) == 2
            self.states.insert(1, self._teampreview_state2)
            self.actions.insert(1, non_lead_revealed)
        actions = [[int(value) for value in action] for action in self.actions]

        embedded_states = self.embed_states(
            self.states, actions, revealed_indices, self.static_mons, self.opp_static_mons
        )

        has_backline_preview = len(actions) > 1 and self.states[1].teampreview
        battle_start = 2 if has_backline_preview else 1
        battle_state_actions = [
            {"state": state, "action": action}
            for state, action in zip(embedded_states[battle_start:], actions[battle_start:])
        ]
        team_preview_actions = {
            "lead": {
                "slot_1": actions[0][0],
                "slot_2": actions[0][1],
            },
            "back": {
                "slot_1": actions[1][0] if has_backline_preview else None,
                "slot_2": actions[1][1] if has_backline_preview else None,
            },
        }

        return {
            "teampreview": {
                "state": embedded_states[0],
                "actions": team_preview_actions,
            },
            "battle_states": battle_state_actions,
            "terminal_state": embedded_states[-1],
        }

    # This method has been modified to output data in a friendlier way
    @staticmethod
    def embed_states(
        states: list[DoubleBattle],
        actions: list[list[int]],
        revealed_indices: list[int],
        static_mons: list[Pokemon],
        opp_static_mons: list[Pokemon],
    ) -> list[dict]:

        embedded_states = []
        for i, state in enumerate(states):
            if i == 0:
                teampreview_draft = []
            elif i == 1 and state.teampreview:
                teampreview_draft = actions[0]
            else:
                teampreview_draft = revealed_indices
            for j, mon in enumerate(state.team.values(), start=1):
                mon._selected_in_teampreview = j in teampreview_draft
            LogReader._prepare_replay_action_space(state, static_mons)
            embedded_state = embed_battle(state, static_mons, opp_static_mons)
            embedded_states += [embedded_state]
        return embedded_states


def process_log(
    tag: str, log: str, role: str, min_rating: int | None, only_winner: bool
) -> dict | None:
    """
    Process a single battle log to extract a trajectory for one player.

    Args:
        tag: The battle tag identifier.
        log: The full battle log string.
        role: The player role to extract ("p1" or "p2").
        min_rating: Minimum rating threshold (None to skip check).
        only_winner: If True, only return trajectory if this player won.

    Returns:
        Battle embedding if criteria are met, otherwise None.
    """
    start_index = log.index(f"|player|{role}|")
    end_index = log.index("\n", start_index)
    _, _, _, username, _, rating = log[start_index:end_index].split("|")
    rating_value = int(rating) if rating else -1
    win_start_index = log.index("|win|")
    win_end_index = log.index("\n", win_start_index)
    _, _, winner = log[win_start_index:win_end_index].split("|")
    if (not only_winner or winner == username) and (
        min_rating is None or (rating and int(rating) >= min_rating)
    ):
        assert _READER_LOOP is not None
        player = LogReader(
            account_configuration=AccountConfiguration(username, None),
            battle_format=tag.split("-")[0],
            log_level=51,
            accept_open_team_sheet=True,
            loop=_READER_LOOP,
        )
        results = asyncio.run_coroutine_threadsafe(
            player.follow_log(tag, log), _READER_LOOP
        ).result()
        if results is not None:
            results["battle_id"] = tag
            results["pov_won"] = winner == username
            results["rating"] = rating_value
            return results


# Patch the register teampreview function so that it populates player's team as well
def patched_register_teampreview_pokemon(self: DoubleBattle, player: str, details: str):
    mon = Pokemon(details=details, gen=self.gen)
    if player != self._player_role:
        self._teampreview_opponent_team.append(mon)
    else:
        self._teampreview_team.append(mon)


def pokemon_in_known_team(known_team: dict[str, Pokemon], mon: Pokemon) -> Pokemon | None:
    """Returns the pokemon from the known_team if it is in team
    Args:
        known_team (dict[str, Pokemon]): The known static team dict
        mon (Pokemon): The pokemon you are trying to find
    Returns:
        Pokemon | None: The pokemon, if it is in known_team, else None
    """
    return known_team.get(mon.species, default=None)


DoubleBattle._register_teampreview_pokemon = patched_register_teampreview_pokemon


data_path = Path(__file__).resolve().parents[2] / "data"
replay_path = data_path / "replay_data.json"
save_path = data_path / "test_embed_states.json"

num_replays = 100
tags = []
logs = []
with open(replay_path, "r") as f:
    i = 0
    for line in f:
        replay_json = json.loads(line)
        tags.append(replay_json["id"])
        logs.append(replay_json["log"])
        i += 1
        if i > num_replays:
            break

_init_worker_loop()
num_errors = 0
with open(save_path, "w") as f:
    for i in range(len(logs)):
        # l = process_log(tags[i], logs[i], "p1", None, False)
        # print(json.dumps(l, indent=2), file=f)
        try:
            l = process_log(tags[i], logs[i], "p1", None, False)
            print(json.dumps(l), file=f)
        except Exception as e:
            print(tags[i])
            num_errors += 1
print("Errors: " + str(num_errors))
