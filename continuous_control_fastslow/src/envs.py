import gymnasium as gym


class PendulumDynamicsScale(gym.Wrapper):
    def __init__(self, env, gravity_scale=1.0, max_torque_scale=1.0):
        super().__init__(env)
        unwrapped = self.env.unwrapped
        if hasattr(unwrapped, "g"):
            unwrapped.g = float(unwrapped.g) * float(gravity_scale)
        if hasattr(unwrapped, "max_torque"):
            unwrapped.max_torque = float(unwrapped.max_torque) * float(max_torque_scale)
            self.action_space = gym.spaces.Box(
                low=-unwrapped.max_torque,
                high=unwrapped.max_torque,
                shape=self.action_space.shape,
                dtype=self.action_space.dtype,
            )


def make_env(env_id="Pendulum-v1", seed=0, max_episode_steps=200,
             gravity_scale=1.0, max_torque_scale=1.0):
    env = gym.make(env_id, max_episode_steps=max_episode_steps)
    if gravity_scale != 1.0 or max_torque_scale != 1.0:
        env = PendulumDynamicsScale(env, gravity_scale, max_torque_scale)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env
