"""Deterministic recording command state, rebuilt on every seek.
This previews orders, not engine pathfinding, combat damage or animation assets.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace

from .replay import ReplayDocument, ReplayEntry

PLAYER_COUNT = 12


@dataclass(frozen=True)
class ReplayObjectState:
    object_id: int
    player: int
    position: tuple[float, float, float] | None = None
    is_alive: bool = True
    is_deployed: bool = False
    command: str = "Idle"
    target_id: int | None = None
    hard_point: int | None = None
    animation_start_frame: int | None = None


@dataclass(frozen=True)
class ReplayPreview:
    frame: int
    objects: tuple[ReplayObjectState, ...]
    opaque_entry_count: int = 0

    def get_object_state(self, object_id: int) -> ReplayObjectState:
        return next(state for state in self.objects if state.object_id == object_id)


def apply_command(state: ReplayObjectState, entry: ReplayEntry) -> ReplayObjectState:
    # Death is terminal; subsequent recording orders cannot resurrect an actor.
    if not state.is_alive:
        return state
    if entry.type == "Deploy":
        return replace(state, is_deployed=True)
    if entry.type == "UnDeploy":
        return replace(state, is_deployed=False)
    ordered: ReplayObjectState = replace(state, command=entry.type, target_id=None,
                                        hard_point=None, animation_start_frame=None)
    if entry.type == "Move":
        # Captures pin destinations, but not speeds: arrival is immediate in this preview.
        return replace(ordered, position=tuple(entry.position))
    if entry.type == "Attack":
        return replace(ordered, target_id=entry.target, hard_point=entry.hard_point)
    if entry.type == "Animation":
        return replace(ordered, animation_start_frame=entry.frame)
    if entry.type == "Kill":
        return replace(ordered, is_alive=False, is_deployed=False)
    raise ValueError(f"Unsupported replay command: {entry.type}")


def evaluate_replay(document: ReplayDocument | None, frame: int,
                    initial_objects: Iterable[ReplayObjectState] = ()) -> ReplayPreview:
    states: dict[int, ReplayObjectState] = {state.object_id: state for state in initial_objects}
    if document is None:
        return ReplayPreview(max(0, frame), tuple(states[key] for key in sorted(states)))
    frame = max(0, min(frame, document.frame_count or frame))
    entries: list[ReplayEntry] = sorted(
        (entry for entry in document.entries if isinstance(entry, ReplayEntry)), key=lambda entry: entry.frame)
    for entry in entries:
        if entry.frame > frame:
            break
        for object_id in entry.object_ids:
            # Runtime IDs may have no map counterpart; retain their orders without inventing a position.
            state: ReplayObjectState = states.get(object_id, ReplayObjectState(object_id, entry.player))
            states[object_id] = apply_command(state, entry)
    return ReplayPreview(frame, tuple(states[key] for key in sorted(states)), len(document.entries) - len(entries))
