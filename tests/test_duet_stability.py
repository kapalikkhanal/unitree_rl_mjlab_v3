"""Behavioral regression checks; run with python -m unittest discover -s tests."""
import unittest
from types import SimpleNamespace
import torch
from src.tasks.common.mdp.commands import (
    BaseHeightCommand, BaseHeightCommandCfg, HeightAwareVelocityCommand,
)
from src.tasks.common.mdp.actions import UpperBodyPoseAction
from src.tasks.common.mdp.rewards import feet_drag, feet_clearance


class StabilityTests(unittest.TestCase):
    def test_low_swing_drag_and_terrain_translation(self):
        data = SimpleNamespace(
            site_pos_w=torch.tensor([[[0., 0., 0.], [0., 0., .02]]]),
            site_lin_vel_w=torch.tensor([[[0., 0., 0.], [1., 0., 0.]]]),
        )
        env = SimpleNamespace(scene={
            'robot': SimpleNamespace(data=data),
            'contact': SimpleNamespace(data=SimpleNamespace(current_contact_time=torch.tensor([[1., 0.]]))),
        })
        asset = SimpleNamespace(name='robot', site_ids=[0, 1])
        args = dict(sensor_name='contact', asset_cfg=asset, relative_to_lower_foot=True)
        low = feet_drag(env, **args)
        self.assertGreater(low.item(), 0.)
        original = feet_clearance(env, .10, asset_cfg=asset, relative_to_lower_foot=True)
        data.site_pos_w[:, :, 2] += 2.
        torch.testing.assert_close(low, feet_drag(env, **args))
        torch.testing.assert_close(original, feet_clearance(env, .10, asset_cfg=asset, relative_to_lower_foot=True))
        data.site_pos_w[:, 1, 2] = 2.10
        self.assertEqual(feet_drag(env, **args).item(), 0.)

    def test_requested_twist_survives_height_inhibition(self):
        term = HeightAwareVelocityCommand.__new__(HeightAwareVelocityCommand)
        term.cfg = SimpleNamespace(heading_command=False)
        term.vel_command_b = torch.zeros(2, 3)
        term._requested_twist = torch.tensor([[.5, .1, .2], [.2, .1, .1]])
        term.is_standing_env = torch.tensor([False, True])
        term._update_command()
        torch.testing.assert_close(term.vel_command_b[0], term._requested_twist[0])
        self.assertEqual(term.vel_command_b[1].abs().sum().item(), 0.)
        term.vel_command_b[:] = 0.
        term._update_command()
        torch.testing.assert_close(term.vel_command_b[0], term._requested_twist[0])

    def test_height_ramp_and_walk_interlock(self):
        twist = torch.tensor([[0.5, 0., 0.], [0., 0., 0.]])
        env = SimpleNamespace(num_envs=2, device='cpu', step_dt=.02,
                              common_step_counter=0,
                              command_manager=SimpleNamespace(get_command=lambda _: twist))
        term = BaseHeightCommand(BaseHeightCommandCfg(
            resampling_time_range=(6., 10.), height_range=(.25, .73),
            max_height_speed=.4, walk_min_height=.6), env)
        term._height[:] = .3
        term._walk_target[:] = .65
        term._squat_target[:] = .25
        term._update_command()
        self.assertAlmostEqual(term.command[0, 0].item(), .308, places=5)
        self.assertAlmostEqual(term.command[1, 0].item(), .292, places=5)
        self.assertEqual(twist[0].abs().sum().item(), 0.)
        for _ in range(60):
            twist[0, 0] = .5  # velocity generator restores requested command
            term._update_command()
        self.assertAlmostEqual(term.command[0, 0].item(), .65, places=5)
        self.assertEqual(twist[0, 0].item(), .5)
        term.reset(torch.tensor([0]))
        self.assertAlmostEqual(term.command[0, 0].item(), .73, places=5)
        self.assertAlmostEqual(term.command[1, 0].item(), .25, places=5)

    def test_arms_reach_hold_and_do_not_overshoot(self):
        term = UpperBodyPoseAction.__new__(UpperBodyPoseAction)
        term._env = SimpleNamespace(step_dt=.02, common_step_counter=1,
            command_manager=SimpleNamespace(get_command=lambda _: torch.ones(1, 3)))
        term.cfg = SimpleNamespace(enabled=True, resample_steps=400,
            velocity_command_name='twist', velocity_threshold=.1,
            walking_motion_scale=1., max_target_speed=.7)
        term._external_target = None
        term._current = torch.zeros(1, 2)
        term._goal = torch.tensor([[1., -1.]])
        for _ in range(200):
            old = term._current.clone()
            term.process_actions(torch.zeros(1, 0))
            self.assertLessEqual((term._current-old).abs().max().item(), .014001)
        torch.testing.assert_close(term._current, term._goal)

if __name__ == '__main__':
    unittest.main()
