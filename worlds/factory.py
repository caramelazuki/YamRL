"""Construct the paper's environments outside the policy and learner."""

from .protocol import GymChannel, InteractionChannel


def make_channel(task):
    if task == 'cartpole':
        from continuous_cartpole import NativeContinuousCartPole

        return InteractionChannel(NativeContinuousCartPole())
    if task == 'gridworld':
        from .native_force_gridworld import NativeForceGridworld

        return InteractionChannel(NativeForceGridworld())
    if task == 'doorkey':
        import gymnasium as gym
        import minigrid  # Registers MiniGrid environments.

        return GymChannel(gym.make('MiniGrid-DoorKey-5x5-v0'))
    raise ValueError(f'Unknown task: {task!r}')
