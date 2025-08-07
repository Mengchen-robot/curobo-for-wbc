#
# Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#
"""Simple whole-body controller.

This module provides :class:`WholeBodyController` which computes a joint level
command for a mobile manipulator.  The implementation is intentionally light
weight and is designed to be easily extended.  It solves a small quadratic
program to find a joint update that tracks a desired configuration in
joint/task space.

The controller shares a similar interface with :class:`~curobo.wrap.reacher.mpc.MpcSolver`
so that it can be swapped in high level applications.  It uses existing CuRobo
structures such as :class:`~curobo.types.robot.JointState` and
:class:`~curobo.types.math.Pose` for inputs and outputs.
"""

from __future__ import annotations

# Standard Library
import time
from dataclasses import dataclass
from typing import Optional, Tuple

# Third Party
import torch

# CuRobo
from curobo.rollout.rollout_base import Goal
from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.types.robot import JointState
from curobo.wrap.wrap_base import WrapResult


@dataclass
class WholeBodyControllerConfig:
    """Configuration for :class:`WholeBodyController`.

    Parameters
    ----------
    joint_limit_weight : float, optional
        Small positive value added to the diagonal of the QP to keep the
        system well conditioned.  This acts as a joint limit relaxation
        weight, by default ``1e-4``.
    tensor_args : :class:`~curobo.types.base.TensorDeviceType`, optional
        Numeric precision and device on which computations are executed.
    """

    joint_limit_weight: float = 1e-4
    tensor_args: TensorDeviceType = TensorDeviceType()


class WholeBodyController(WholeBodyControllerConfig):
    """Compute a combined base and arm command using a simple QP.

    The controller forms a least–squares problem in joint space using an
    identity task Jacobian.  This serves as a reasonable default and keeps the
    implementation dependency free.  More sophisticated Jacobians or
    constraints can be plugged in by subclassing this controller.
    """

    def __init__(self, config: Optional[WholeBodyControllerConfig] = None) -> None:
        if config is not None:
            WholeBodyControllerConfig.__init__(self, **vars(config))
        else:
            WholeBodyControllerConfig.__init__(self)

    # ---------------------------------------------------------------------
    # Task construction utilities
    # ---------------------------------------------------------------------
    def _build_task(self, goal: Goal) -> Tuple[torch.Tensor, torch.Tensor]:
        """Construct a quadratic cost for tracking a desired state.

        Currently only ``goal.goal_state`` is used.  The resulting cost has the
        form ``0.5 * dq^T H dq + g^T dq``.  ``H`` is positive definite due to
        the added ``joint_limit_weight`` term.
        """

        if goal.goal_state is None or goal.current_state is None:
            raise ValueError("Goal must contain `goal_state` and `current_state`.")

        # Position error in joint space.
        err = goal.goal_state.position - goal.current_state.position
        dof = err.shape[-1]
        eye = torch.eye(dof, device=err.device, dtype=err.dtype)

        # H and g for the QP: 0.5 * dq^T H dq + g^T dq
        H = eye + self.joint_limit_weight * eye
        g = -err
        return H, g

    def _solve_qp(self, H: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Solve a small positive definite QP using a linear system solve."""

        # Since H is positive definite, solving H dq = -g yields the minimizer.
        dq = torch.linalg.solve(H, -g.unsqueeze(-1)).squeeze(-1)
        return dq

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def solve(self, goal: Goal, current_state: Optional[JointState] = None) -> WrapResult:
        """Solve for a joint command.

        Parameters
        ----------
        goal : :class:`~curobo.rollout.rollout_base.Goal`
            Goal containing desired and current joint configuration.
        current_state : :class:`~curobo.types.robot.JointState`, optional
            Current robot state.  When ``None``, :attr:`Goal.current_state`
            is used.

        Returns
        -------
        :class:`~curobo.wrap.wrap_base.WrapResult`
            Object containing the resulting command and timing information.
        """

        if current_state is None:
            if goal.current_state is None:
                raise ValueError("Current state must be provided")
            current_state = goal.current_state

        start_time = time.time()
        H, g = self._build_task(goal)
        dq = self._solve_qp(H, g)
        solve_time = time.time() - start_time

        # Create next state command
        cmd = current_state.clone()
        cmd.position = current_state.position + dq
        cmd.velocity = dq

        return WrapResult(action=cmd, solve_time=solve_time)
