#!/usr/bin/env python3
"""INTRODUCTORY RL TRACK — ATAL AUV 5-Phase Reinforcement Learning Controls!

Pick your PHASE below:
  PHASE = 2 : Calm Depth Hold (easy warm-up! 2 inputs -> 1 output, ~15s)
  PHASE = 3 : Vertical Wave Pokes (depth hold under vertical disturbances, ~15s)
  PHASE = 4 : 4-Thruster Anti-Rocking (depth + roll + pitch -> [M2, M3, M6, M7])
  PHASE = 5 : Hard Disturbances & Efficiency (beat pid_baseline.py!)

Edit `my_reward()` and run:
    python3 challenge_template.py
"""

import argparse
import numpy as np
from auv_env import state_dict
from train import train_policy
from animate import render_video

# ── 1. Pick Your Phase & Simple Knobs ─────────────────────────────────────────
PHASE = 2                   # Start with 2, then work up to 3 -> 4 -> 5!
TOTAL_STEPS = None          # None uses fast defaults (16k for Phase 2-3, 49k for Phase 4-5)
SEED = 42


# ── 2. Design Your Reward Function! ───────────────────────────────────────────
def my_reward(obs: np.ndarray, action: np.ndarray, info: dict) -> float:
    """
    Two-scale bounded-exponential depth/attitude reward with near-target velocity
    braking, zero-bias excess-thrust efficiency (above +2.2 N buoyancy hover),
    and diagonal null-space twist suppression (v18).

    `s = state_dict(obs)` always gives readable names:
        s["depth_err"]   : vertical error from -1.50 m (m)
        s["vz"]          : vertical speed (m/s)
        s["roll"], s["pitch"] : tilt angles (rad, 0 in Phases 2-3)
        s["wx"], s["wy"]      : tilt angular rates (rad/s, 0 in Phases 2-3)
        action           : normalized thruster command(s) in [-1, 1]
    """
    s = state_dict(obs)
    d = abs(s["depth_err"])
    vz = abs(s["vz"])

    r_depth = 1.8 * np.exp(-5.0 * d) + 2.0 * np.exp(-35.0 * d) - 1.0 * (d ** 2)
    total_thr = float(info.get("total_thrust_n", 0.0))
    excess_thr = max(0.0, total_thr - 2.2)

    if len(obs) <= 2:
        r_tilt = 0.0
        r_damp = -0.06 * vz - 0.10 * (vz ** 2) - 0.30 * np.exp(-15.0 * d) * (vz ** 2)
        r_eff = -0.025 * excess_thr - 0.04 * float(np.mean(action ** 2))
        bonus = 0.25
    else:
        tilt2 = s["roll"] ** 2 + s["pitch"] ** 2
        tilt = float(np.sqrt(tilt2))
        w2 = s["wx"] ** 2 + s["wy"] ** 2
        w = float(np.sqrt(w2))
        r_tilt = 1.8 * np.exp(-6.5 * tilt) + 2.2 * np.exp(-36.0 * tilt) - 2.8 * tilt2
        r_damp = -0.06 * vz - 0.10 * (vz ** 2) - 0.08 * w - 0.12 * w2
        null_waste = float((action[0] - action[1] + action[2] - action[3]) ** 2)
        r_eff = -0.035 * excess_thr - 0.12 * float(np.mean(action ** 2)) - 0.40 * null_waste
        bonus = 0.65

    return float(r_depth + r_tilt + r_damp + r_eff + bonus)


# ── 3. Train & Render Animation! ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom my_reward() across Phases 2-5.")
    parser.add_argument("--phase", type=int, choices=[2, 3, 4, 5], default=PHASE)
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    ckpt_path = train_policy(
        reward_fn=my_reward,
        phase=args.phase,
        total_steps=args.steps,
        seed=args.seed,
    )
    render_video(
        checkpoint_path=ckpt_path,
        phase=args.phase,
        gif_also=True,
    )
    print("\nWant to orbit around it live in 3D? Run:")
    print(f"  python3 animate.py --mode viewer --ckpt {ckpt_path}")
