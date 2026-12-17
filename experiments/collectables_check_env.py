
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from gymnasium import spaces
from pysc2.env import sc2_env
from stable_baselines3.common.env_checker import check_env

from urnai.environments.stablebaselines3.custom_env import CustomEnv
from urnai.sc2.actions.collectables import CollectablesActionSpace
from urnai.sc2.environments.sc2environment import SC2Env
from urnai.sc2.rewards.collectables import CollectablesReward
from urnai.sc2.states.collectables import CollectablesMethod, CollectablesState

players = [sc2_env.Agent(sc2_env.Race.terran)]
action_space = spaces.Discrete(n=4, start=0)
# signed x/y distance to the closest shard, normalised by STATE_MAX_COLL_DIST
observation_space = spaces.Box(low=-1, high=1, shape=(2, ), dtype=float)

env = SC2Env(map_name='CollectMineralShards',
            visualize='URNAI_VISUALIZE' in os.environ,
            step_mul=16, players=players)
state = CollectablesState(method=CollectablesMethod.STATE_NON_SPATIAL)
urnai_action_space = CollectablesActionSpace()
reward = CollectablesReward()
custom_env = CustomEnv(env, state, urnai_action_space, reward, observation_space, 
                    action_space)

try:
    check_env(custom_env, warn=True)
finally:
    # The PySC2 viewer thread keeps the process alive until the env is closed
    custom_env.close()