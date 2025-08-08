# Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#
"""
本模块包含 :meth:`MpcSolver`，它为模型预测控制（MPC）提供了高级接口，用于到达笛卡尔位姿或关节配置，并能避障。
本求解器底层采用 Model Predictive Path Integral (MPPI) 优化算法。
注意：MPC 只做局部优化，所以遇到关节极限或障碍物时可能卡住。如需全局轨迹请用 :py:meth:`~curobo.wrap.reacher.motion_gen.MotionGen`。

python 示例见 :ref:`python_mpc_example`

.. note::
    也实现了基于L-BFGS的梯度优化MPC，但目前实验性，不推荐用于真实机器人。

.. raw:: html

    <p>
    <video autoplay="True" loop="True" muted="True" preload="auto" width="100%"><source src="../videos/mpc_clip.mp4" type="video/mp4"></video>
    </p>
"""

# ========== 标准库 ==========
import time                               # 用于计时与同步
from dataclasses import dataclass          # 用于数据类结构
from typing import Dict, Optional, Union   # 类型注解

# ========== 第三方 ==========
import torch                              # pytorch张量库

# ========== CuRobo ==========
from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel     # 机器人CUDA模型
from curobo.geom.sdf.utils import create_collision_checker              # 创建碰撞检测器工具
from curobo.geom.sdf.world import CollisionCheckerType, WorldCollision, WorldCollisionConfig # 碰撞类型与配置
from curobo.geom.types import WorldConfig                               # 世界配置对象
from curobo.opt.newton.lbfgs import LBFGSOpt, LBFGSOptConfig           # L-BFGS 优化器
from curobo.opt.particle.parallel_es import ParallelES, ParallelESConfig # 进化策略优化器
from curobo.opt.particle.parallel_mppi import ParallelMPPI, ParallelMPPIConfig # MPPI 优化器
from curobo.rollout.arm_reacher import ArmReacher, ArmReacherConfig    # 轨迹采样器及其配置
from curobo.rollout.cost.pose_cost import PoseCostMetric               # 位姿损失度量
from curobo.rollout.dynamics_model.kinematic_model import KinematicModelState  # 运动学模型状态
from curobo.rollout.rollout_base import Goal                           # 目标数据结构
from curobo.types.base import TensorDeviceType                         # tensor类型与设备
from curobo.types.math import Pose                                     # 位姿
from curobo.types.robot import JointState, RobotConfig                 # 关节状态、机器人配置
from curobo.util.logger import log_error, log_info, log_warn           # 日志工具
from curobo.util_file import (                                         # 路径与配置文件工具
    get_robot_configs_path,
    get_task_configs_path,
    get_world_configs_path,
    join_path,
    load_yaml,
    merge_dict_a_into_b,
)
from curobo.wrap.reacher.types import ReacherSolveState, ReacherSolveType  # 求解类型
from curobo.wrap.wrap_base import WrapResult                           # 求解结果结构
from curobo.wrap.wrap_mpc import WrapConfig, WrapMpc                   # MPC 封装

# ========================== MPC求解器配置数据类 ==========================
@dataclass
class MpcSolverConfig:
    """MPC 配置数据类。"""
    # --- 必填属性 ---
    solver: WrapMpc                           # MPC主求解器
    rollout_fn: ArmReacher                    # 用于辅助rollout的采样器
    world_coll_checker: Optional[WorldCollision] = None  # 世界碰撞检测器（可选）
    tensor_args: TensorDeviceType = TensorDeviceType()    # 张量数据类型与设备
    use_cuda_graph_full_step: bool = False                # 是否捕获整个MPC step为CUDA图，当前不支持

    @staticmethod
    def load_from_robot_config(
        robot_cfg: Union[Union[str, dict], RobotConfig],
        world_model: Union[Union[str, dict], WorldConfig],
        base_cfg: Optional[dict] = None,
        tensor_args: TensorDeviceType = TensorDeviceType(),
        compute_metrics: bool = True,
        use_cuda_graph: bool = True,
        particle_opt_iters: Optional[int] = None,
        self_collision_check: bool = True,
        collision_checker_type: Optional[CollisionCheckerType] = CollisionCheckerType.MESH,
        use_es: Optional[bool] = None,
        es_learning_rate: Optional[float] = 0.01,
        use_cuda_graph_metrics: bool = True,
        store_rollouts: bool = True,
        use_cuda_graph_full_step: bool = False,
        sync_cuda_time: bool = True,
        collision_cache: Optional[Dict[str, int]] = None,
        n_collision_envs: Optional[int] = None,
        collision_activation_distance: Optional[float] = None,
        world_coll_checker=None,
        step_dt: Optional[float] = None,
        use_lbfgs: bool = False,
        use_mppi: bool = True,
        particle_file: str = "particle_mpc.yml",
        override_particle_file: str = None,
        project_pose_to_goal_frame: bool = True,
    ):
        """
        从机器人与环境配置创建MPC求解器配置

        Args:
            robot_cfg: 机器人配置（YAML文件路径/字典/RobotConfig对象）
            world_model: 世界配置（YAML/字典/WorldConfig对象）
            base_cfg: 求解器基础配置（如为空则加载base_cfg.yml）
            tensor_args: 张量精度和计算设备
            compute_metrics: 是否计算MPC的指标
            use_cuda_graph: 优化阶段是否用CUDA graph
            particle_opt_iters: 粒子优化迭代步数
            self_collision_check: 是否启用自身碰撞检测
            collision_checker_type: 使用哪种碰撞检测器类型
            use_es: 是否用进化策略（实验性质）
            es_learning_rate: 进化策略的学习率
            use_cuda_graph_metrics: 计算指标时用CUDA graph
            store_rollouts: 是否记录rollout轨迹信息
            use_cuda_graph_full_step: 是否整体捕获MPC为CUDA图（实验性）
            sync_cuda_time: 步骤计时是否同步CUDA
            collision_cache: 创建障碍物缓存的大小
            n_collision_envs: 并行环境数量
            collision_activation_distance: 障碍物生效距离
            world_coll_checker: 指定已存在碰撞检测器实例
            step_dt: 控制步长
            use_lbfgs: 是否用LBFGS（梯度优化，实验性）
            use_mppi: 是否用MPPI优化器
            particle_file: 粒子MPC配置文件
            override_particle_file: 覆盖配置
            project_pose_to_goal_frame: 代价是否投影到目标frame

        Returns:
            MpcSolverConfig: 返回 MPC 配置对象
        """
        if use_cuda_graph_full_step:
            log_error("use_cuda_graph_full_step currently is not supported") # 目前不支持全step CUDA图

        config_data = load_yaml(join_path(get_task_configs_path(), particle_file)) # 加载MPC粒子参数
        if override_particle_file is not None:
            merge_dict_a_into_b(load_yaml(override_particle_file), config_data)    # 用覆盖文件覆盖配置
        config_data["mppi"]["n_problems"] = 1  # 默认每次只解一个问题（可batch）

        if step_dt is not None:
            config_data["model"]["dt_traj_params"]["base_dt"] = step_dt           # 步长
        if particle_opt_iters is not None:
            config_data["mppi"]["n_iters"] = particle_opt_iters                   # 优化迭代数

        if base_cfg is None:
            base_cfg = load_yaml(join_path(get_task_configs_path(), "base_cfg.yml"))  # 默认加载基础配置
        if collision_cache is not None:
            base_cfg["world_collision_checker_cfg"]["cache"] = collision_cache        # 设置障碍物缓存
        if n_collision_envs is not None:
            base_cfg["world_collision_checker_cfg"]["n_envs"] = n_collision_envs      # 设置环境并行数

        # 投影相关参数设置
        base_cfg["cost"]["pose_cfg"]["project_distance"] = project_pose_to_goal_frame
        base_cfg["convergence"]["pose_cfg"]["project_distance"] = project_pose_to_goal_frame
        config_data["cost"]["pose_cfg"]["project_distance"] = project_pose_to_goal_frame

        if collision_activation_distance is not None:
            config_data["cost"]["primitive_collision_cfg"][
                "activation_distance"
            ] = collision_activation_distance # 设置障碍物生效距离

        # 是否启用自身碰撞
        if not self_collision_check:
            base_cfg["constraint"]["self_collision_cfg"]["weight"] = 0.0
            config_data["cost"]["self_collision_cfg"]["weight"] = 0.0

        # 碰撞检测类型
        if collision_checker_type is not None:
            base_cfg["world_collision_checker_cfg"]["checker_type"] = collision_checker_type

        # 加载机器人配置（支持str/yaml/dict对象）
        if isinstance(robot_cfg, str):
            robot_cfg = load_yaml(join_path(get_robot_configs_path(), robot_cfg))
        if isinstance(robot_cfg, dict):
            robot_cfg = RobotConfig.from_dict(robot_cfg, tensor_args)

        # 加载世界模型
        if isinstance(world_model, str):
            world_model = load_yaml(join_path(get_world_configs_path(), world_model))

        # 创建世界碰撞检测器
        if world_coll_checker is None and world_model is not None:
            world_model = WorldCollisionConfig.load_from_dict(
                base_cfg["world_collision_checker_cfg"], world_model, tensor_args
            )
            world_coll_checker = create_collision_checker(world_model)
        grad_config_data = None

        # 配置梯度型优化器（LBFGS，实验性）
        if use_lbfgs:
            grad_config_data = load_yaml(join_path(get_task_configs_path(), "gradient_mpc.yml"))
            if step_dt is not None:
                grad_config_data["model"]["dt_traj_params"]["base_dt"] = step_dt
                grad_config_data["model"]["dt_traj_params"]["max_dt"] = step_dt

            config_data["model"] = grad_config_data["model"]
            if use_cuda_graph is not None:
                grad_config_data["lbfgs"]["use_cuda_graph"] = use_cuda_graph
            grad_config_data["cost"]["pose_cfg"]["project_distance"] = project_pose_to_goal_frame

        # 配置 rollout 执行器
        cfg = ArmReacherConfig.from_dict(
            robot_cfg,
            config_data["model"],
            config_data["cost"],
            base_cfg["constraint"],
            base_cfg["convergence"],
            base_cfg["world_collision_checker_cfg"],
            world_model,
            world_coll_checker=world_coll_checker,
            tensor_args=tensor_args,
        )
        safety_cfg = ArmReacherConfig.from_dict(
            robot_cfg,
            config_data["model"],
            config_data["cost"],
            base_cfg["constraint"],
            base_cfg["convergence"],
            base_cfg["world_collision_checker_cfg"],
            world_model,
            world_coll_checker=world_coll_checker,
            tensor_args=tensor_args,
        )
        aux_cfg = ArmReacherConfig.from_dict(
            robot_cfg,
            config_data["model"],
            config_data["cost"],
            base_cfg["constraint"],
            base_cfg["convergence"],
            base_cfg["world_collision_checker_cfg"],
            world_model,
            world_coll_checker=world_coll_checker,
            tensor_args=tensor_args,
        )

        arm_rollout_mppi = ArmReacher(cfg)          # 用于主优化器的 rollout
        arm_rollout_safety = ArmReacher(safety_cfg) # 安全用的 rollout
        arm_rollout_aux = ArmReacher(aux_cfg)       # 辅助用的 rollout

        config_data["mppi"]["store_rollouts"] = store_rollouts
        if use_cuda_graph is not None:
            config_data["mppi"]["use_cuda_graph"] = use_cuda_graph
        if use_cuda_graph_full_step:
            config_data["mppi"]["sync_cuda_time"] = False

        config_dict = ParallelMPPIConfig.create_data_dict(
            config_data["mppi"], arm_rollout_mppi, tensor_args
        )
        solvers = []
        parallel_mppi = None

        # 选择优化器
        if use_es is not None and use_es:
            log_warn("ES solver for MPC is highly experimental, not safe to run on real robots")
            mppi_cfg = ParallelESConfig(**config_dict)
            if es_learning_rate is not None:
                mppi_cfg.learning_rate = es_learning_rate
            parallel_mppi = ParallelES(mppi_cfg)
        elif use_mppi:
            mppi_cfg = ParallelMPPIConfig(**config_dict)
            parallel_mppi = ParallelMPPI(mppi_cfg)
        if parallel_mppi is not None:
            solvers.append(parallel_mppi)
        if use_lbfgs:
            log_warn("LBFGS solver for MPC is highly experimental, not safe to run on real robots")
            grad_cfg = ArmReacherConfig.from_dict(
                robot_cfg,
                grad_config_data["model"],
                grad_config_data["cost"],
                base_cfg["constraint"],
                base_cfg["convergence"],
                base_cfg["world_collision_checker_cfg"],
                world_model,
                world_coll_checker=world_coll_checker,
                tensor_args=tensor_args,
            )

            arm_rollout_grad = ArmReacher(grad_cfg)
            lbfgs_cfg_dict = LBFGSOptConfig.create_data_dict(
                grad_config_data["lbfgs"], arm_rollout_grad, tensor_args
            )
            lbfgs = LBFGSOpt(LBFGSOptConfig(**lbfgs_cfg_dict))
            solvers.append(lbfgs)

        mpc_cfg = WrapConfig(
            safety_rollout=arm_rollout_safety,
            optimizers=solvers,
            compute_metrics=compute_metrics,
            use_cuda_graph_metrics=use_cuda_graph_metrics,
            sync_cuda_time=sync_cuda_time,
        )
        solver = WrapMpc(mpc_cfg)
        return MpcSolverConfig(
            solver,
            tensor_args=tensor_args,
            use_cuda_graph_full_step=use_cuda_graph_full_step,
            world_coll_checker=world_coll_checker,
            rollout_fn=arm_rollout_aux,
        )
