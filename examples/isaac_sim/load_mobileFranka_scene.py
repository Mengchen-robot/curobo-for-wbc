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
from helper import add_robot_to_scene 


def main():
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    # 直接使用绝对路径加载 YAML 配置
    robot_cfg_path = "/isaac-sim/curobo/src/curobo/content/configs/robot/franka_mobile.yml"
    robot_cfg = load_yaml(robot_cfg_path)["robot_cfg"]

    # 添加 robot 到场景
    robot, robot_prim_path = add_robot_to_scene(robot_cfg, world)

    print(f"Robot added at prim path: {robot_prim_path}")
    print(f"Robot DOF names: {robot.dof_names}")
    print(f"Robot DOF count: {robot.num_dof}")

    # 启动持续仿真循环（一直运行，直到你关闭窗口或 Ctrl+C）
    print("Simulation running. Close the window or press Ctrl+C to stop.")
    while simulation_app.is_running():
        world.step(render=True)

    simulation_app.close()

if __name__ == "__main__":
    main()
