"""Headless SR evaluation for Practice 2.

Uses the same success rule as inference.py:
||target_pos - box_pos|| < 0.05 m at the end of the episode.
"""

import argparse

from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    default_torch_device,
)

import jax
import numpy as np
import torch
from mujoco_playground import registry, wrapper_torch

from config import ENV_NAME
from inference import (
    SUCCESS_THRESHOLD,
    _box_pos,
    _cube_z,
    _pos_err,
    _target_pos,
    build_runner,
    GRASP_Z_THRESHOLD,
)


jax.config.update("jax_default_matmul_precision", "highest")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Headless SR evaluation")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = default_torch_device(args.device)

    print(f"Загрузка чекпоинта: {args.checkpoint}")
    runner = build_runner(args.checkpoint, device)
    policy = runner.get_inference_policy(device=device)

    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)
    env = registry.load(ENV_NAME, config=env_cfg)
    is_dict_obs = isinstance(env.observation_size, dict)

    jit_reset = jax.jit(env.reset)
    jit_step = jax.jit(env.step)

    grasps = 0
    successes = 0
    total_rewards = []
    final_errs = []
    max_zs = []

    for ep in range(args.episodes):
        rng = jax.random.PRNGKey(args.seed + ep)
        state = jit_reset(rng)
        total_reward = 0.0
        max_cube_z = _cube_z(state)
        final_pos_err = _pos_err(state)

        for _ in range(env_cfg.episode_length):
            obs = state.obs["state"] if is_dict_obs else state.obs
            obs_torch = wrapper_torch._jax_to_torch(obs)
            if obs_torch.ndim == 1:
                obs_torch = obs_torch.unsqueeze(0)

            with torch.no_grad():
                actions = policy({"state": obs_torch})
                actions = torch.clip(actions, -1.0, 1.0)

            state = jit_step(state, wrapper_torch._torch_to_jax(actions.flatten()))
            total_reward += float(state.reward)
            max_cube_z = max(max_cube_z, _cube_z(state))
            final_pos_err = _pos_err(state)
            if state.done:
                break

        grasped = max_cube_z > GRASP_Z_THRESHOLD
        success = final_pos_err < SUCCESS_THRESHOLD
        grasps += int(grasped)
        successes += int(success)
        total_rewards.append(total_reward)
        final_errs.append(final_pos_err)
        max_zs.append(max_cube_z)
        grasp_mark = "✔" if grasped else "✘"
        success_mark = "✔" if success else "✘"
        print(
            f"  Эпизод {ep + 1}/{args.episodes}: "
            f"reward = {total_reward:.2f}, захват: {grasp_mark}, "
            f"успех: {success_mark} (расстояние до цели = {final_pos_err:.3f} м, "
            f"threshold = {SUCCESS_THRESHOLD:.2f} м, max_z = {max_cube_z:.3f} м)"
        )

    n = len(total_rewards)
    mean_reward = sum(total_rewards) / n
    print(
        f"\nИтого: захватов {grasps}/{n}, "
        f"success rate = {successes}/{n}, "
        f"средняя награда {mean_reward:.2f}"
    )
    print(
        "Поведение: "
        f"средний max_z={float(np.mean(max_zs)):.3f} м, "
        f"средняя конечная ошибка={float(np.mean(final_errs)):.3f} м, "
        f"стартовая цель пример={np.array(_target_pos(state)).tolist()}, "
        f"последний box={_box_pos(state).tolist()}"
    )


if __name__ == "__main__":
    main()
