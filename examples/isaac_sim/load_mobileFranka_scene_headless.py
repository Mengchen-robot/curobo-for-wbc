try:
    # Third Party
    import isaacsim
except ImportError:
    pass

from omni.isaac.kit import SimulationApp
simulation_app = SimulationApp(
    {
        "headless": False,
        "width": "1920",
        "height": "1080",
    }
)

from omni.isaac.core import World
from omni.isaac.core.objects import cuboid
from omni.isaac.core.utils.types import ArticulationAction

from curobo.util.usd_helper import UsdHelper
from curobo.util_file import get_robot_configs_path, join_path, load_yaml
from omni.isaac.core.utils.prims import is_prim_path_valid
from helper import add_robot_to_scene  # 你已有的函数




def verify_robot_loaded(robot, robot_prim_path, expected_dofs=None):
    if robot is None:
        raise RuntimeError("❌ Failed to load robot. 'robot' is None.")

    if not is_prim_path_valid(robot_prim_path):
        raise RuntimeError(f"❌ Robot prim path not valid: {robot_prim_path}")
    else:
        print(f"✅ Robot prim exists at: {robot_prim_path}")

    print(f"✅ Robot DOF count: {robot.num_dof}")
    print(f"✅ Robot DOF names: {robot.dof_names}")

    # 检查是否包含关键 DOF
    expected_dofs = expected_dofs or ["base_x", "base_y", "base_z", "panda_joint1", "panda_joint7"]
    missing = [d for d in expected_dofs if d not in robot.dof_names]

    if missing:
        raise RuntimeError(f"❌ Missing expected joints: {missing}")
    else:
        print("✅ All expected joints found.")

    # 检查是否能获取初始关节状态
    try:
        js = robot.get_joints_state()
        print(f"✅ Initial joint positions (truncated): {js.positions[:5]}")
    except Exception as e:
        raise RuntimeError(f"❌ Failed to get joint state: {e}")


def main():
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    # 加载 robot config
    robot_config_name = "franka_panda_mobile_xy_tz.yml"
    robot_cfg_path = join_path(get_robot_configs_path(), robot_config_name)
    robot_cfg = load_yaml(robot_cfg_path)["robot_cfg"]

    # 添加 mobile_franka 到场景中
    robot, robot_prim_path = add_robot_to_scene(robot_cfg, world)

    # ✅ 验证 robot 是否加载成功
    verify_robot_loaded(robot, robot_prim_path)

    # 渲染初始场景若干步（可跳过或关闭）
    for _ in range(10):  # 少量步数，仅确保场景运行
        world.step(render=True)

    print("✅ Scene initialized. Robot is loaded and valid.")
    simulation_app.close()


if __name__ == "__main__":
    main()