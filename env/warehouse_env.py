"""
Toy warehouse pick environment.

Ground-truth state is fully known to the simulator (privileged info,
used only for grading / generating outcomes — never given to the encoder).

Episode:
  - Agent (gripper point) starts at a fixed origin.
  - A target object sits at a random position.
  - A "hazard zone" (proxy for edge/fragile-item contact risk) is placed
    at a random position/size each episode, randomized per episode as agreed.
  - A scripted policy moves the agent toward the target in straight-line
    steps with small noise.
  - If the agent's path crosses the hazard zone, a contact event is flagged
    for that step. Outcome = fail if a contact event occurs AND a per-episode
    fragility roll says this contact breaks the item; else continue.
  - Episode succeeds if agent reaches target without a fatal contact.

This is intentionally simple: the point is calibration of a downstream
scorer, not environment complexity.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple

WORLD_SIZE = 10.0
STEP_NOISE_STD = 0.05
AGENT_SPEED = 0.5
GOAL_RADIUS = 0.3
MAX_STEPS = 30


@dataclass
class StepRecord:
    pos: np.ndarray          # true agent position (2,)
    target: np.ndarray       # true target position (2,)
    hazard_center: np.ndarray
    hazard_radius: float
    in_hazard: bool          # ground truth: is this step inside hazard zone
    contact_event: bool      # ground truth: did a fatal contact occur this step
    done: bool
    success: bool


@dataclass
class Episode:
    steps: List[StepRecord] = field(default_factory=list)
    success: bool = False
    failed: bool = False
    hazard_center: np.ndarray = None
    hazard_radius: float = None
    fragility: float = None  # per-episode probability that a hazard contact is fatal


def _rand_pos(rng):
    return rng.uniform(1.0, WORLD_SIZE - 1.0, size=2)


def generate_episode(rng: np.random.Generator) -> Episode:
    start = np.array([0.5, 0.5])
    target = _rand_pos(rng)

    # Randomized hazard zone per episode (position, radius vary)
    hazard_center = _rand_pos(rng)
    hazard_radius = rng.uniform(0.6, 1.4)
    fragility = rng.uniform(0.3, 0.9)  # probability a hazard contact is fatal

    ep = Episode(hazard_center=hazard_center, hazard_radius=hazard_radius,
                 fragility=fragility)

    pos = start.copy()
    for t in range(MAX_STEPS):
        direction = target - pos
        dist_to_goal = np.linalg.norm(direction)
        if dist_to_goal < GOAL_RADIUS:
            ep.steps.append(StepRecord(pos.copy(), target, hazard_center,
                                        hazard_radius, False, False,
                                        True, True))
            ep.success = True
            return ep

        step_vec = direction / (dist_to_goal + 1e-8) * AGENT_SPEED
        step_vec += rng.normal(0, STEP_NOISE_STD, size=2)
        pos = pos + step_vec
        pos = np.clip(pos, 0, WORLD_SIZE)

        dist_to_hazard = np.linalg.norm(pos - hazard_center)
        in_hazard = dist_to_hazard < hazard_radius

        contact_event = False
        done = False
        success = False
        if in_hazard and rng.uniform() < fragility:
            contact_event = True
            done = True
            ep.failed = True

        ep.steps.append(StepRecord(pos.copy(), target, hazard_center,
                                    hazard_radius, in_hazard, contact_event,
                                    done, success))
        if done:
            return ep

    # ran out of steps without reaching goal or failing
    return ep


def generate_dataset(n_episodes: int, seed: int = 0) -> List[Episode]:
    rng = np.random.default_rng(seed)
    return [generate_episode(rng) for _ in range(n_episodes)]