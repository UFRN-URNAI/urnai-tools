import tempfile
import unittest
from unittest.mock import MagicMock, patch

from urnai.trainers.stablebaselines3_trainer import SB3Trainer


@patch("urnai.trainers.stablebaselines3_trainer.evaluate_policy")
class TestSB3TrainerTestModel(unittest.TestCase):
    def _trainer(self, train_env, eval_env):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return SB3Trainer(train_env, eval_env, directory.name, directory.name,
                          MagicMock(), "model")

    def test_shared_env_is_reset_before_training_again(self, mock_evaluate):
        # GIVEN
        env = MagicMock()
        trainer = self._trainer(env, env)

        # WHEN
        result = trainer.test_model(episodes=1)

        # THEN
        self.assertEqual(result, mock_evaluate.return_value)
        trainer.model.set_env.assert_called_once_with(env)

    def test_separate_envs_keep_the_training_episode(self, mock_evaluate):
        # GIVEN
        trainer = self._trainer(MagicMock(), MagicMock())

        # WHEN
        trainer.test_model(episodes=1)

        # THEN
        mock_evaluate.assert_called_once()
        trainer.model.set_env.assert_not_called()
