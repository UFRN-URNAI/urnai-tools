import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import wandb
from absl import app
from gymnasium import spaces
from pysc2.env import sc2_env
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from urnai.environments.stablebaselines3.custom_env_collectables import (
    CustomEnvCollectables,
)
from urnai.logging.wandb_logger import WandbLogger
from urnai.sc2.actions.collectables import CollectablesActionSpace
from urnai.sc2.environments.sc2environment import SC2Env
from urnai.sc2.rewards.collectables import CollectablesReward
from urnai.sc2.states.collectables import CollectablesState
from urnai.trainers.stablebaselines3_trainer import SB3Trainer


def declare_wandb_run(config_dict : dict, run_id : str = None):

    wandb_run = wandb.init(
        project='updated_collectables',
        config=config_dict,
        name=config_dict['model_save_name'],
        sync_tensorboard=True,
        resume="must" if run_id else None,
        id=run_id
    )

    return wandb_run
    
def declare_env(logger : WandbLogger, visualize : bool):
    sc2 = SC2Env(map_name='CollectMineralShards', visualize=visualize, step_mul=8,
                 players=[sc2_env.Agent(sc2_env.Race.terran)])
    observation_space = spaces.Box(low=0, high=255, shape=(64, 64, 3), dtype=np.uint8)
    action_space = spaces.Discrete(n=4, start=0)

    return Monitor(CustomEnvCollectables(sc2, CollectablesState(),
                                         CollectablesActionSpace(),
                                         CollectablesReward(), observation_space,
                                         action_space, logger))

def declare_trainer(config_dict : dict, hyperparameters : dict = None):
    logger = WandbLogger()

    visualize = 'URNAI_VISUALIZE' in os.environ
    train_env = declare_env(logger, visualize)
    # pygame has one window per process, so training and evaluation share the game
    eval_env = train_env if visualize else declare_env(logger, False)

    models_dir = f"/home/mambauser/saves/models/{config_dict['model_save_name']}"
    logdir = "/home/mambauser/saves/logs"

    model=PPO(config_dict['policy'], train_env, verbose=1,
        tensorboard_log=logdir,
        **(hyperparameters if hyperparameters is not None else {}))

    trainer = SB3Trainer(
        train_env, eval_env, models_dir, logdir, model, 
        config_dict['model_save_name'], logger=logger
    )

    return trainer

def main(unused_argv):
    try:
        config_dict = {
            "policy":"MlpPolicy",
            "model_save_name": "test_updated_collectables",}
        wandb_run = declare_wandb_run(config_dict)
        trainer = declare_trainer(config_dict)
        # trainer.load_most_recent_model(trainer.models_dir)
        try:
            trainer.alternate_train_test(
                iterations=100, train_steps=5000, test_episodes=20,
                callback=None,
                return_episode_rewards=True, wandb_log=True
            )
        finally:
            # The PySC2 viewer thread keeps the process alive until the env is closed
            trainer.train_env.close()
            trainer.eval_env.close()
        wandb_run.finish()
    except KeyboardInterrupt:
        print("Training interrupted by user")

if __name__ == '__main__':
    app.run(main)