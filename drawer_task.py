import cv2
import numpy as np
from panda_tabletop import PandaTabletopFixedColorEnv
from panda_tabletop.osc_controller import mat_to_rot6d
from panda_tabletop.scripted_policy import orient_down_mat

IMG = 128          # image size the policy sees
MAX_STEPS = 200    # 20 seconds at 10 Hz


class DrawerTask:
    """panda-tabletop-sim, cut down to one job: open the drawer."""

    def __init__(self, angle=45, render_size=256):
        self.env = PandaTabletopFixedColorEnv(render_size=render_size)
        self.env._drawer_arc_angle_range = np.radians(angle)  # drawer sits within +/- angle degrees
        self.env.osc.kp_pos = 1.0   # was 10: asked for 2 cm, moved about 10
        self.env.osc.kp_ori = 1.0   # was 5

    def reset(self, seed):
        self.env.seed(seed)
        self.env.reset()
        yaw = 0.0   # start already facing the drawer, so every demo turns the same way
        self.env.goto(np.array([0.55, 0.0, 1.0]), n_steps=30,
                      target_mat=orient_down_mat(yaw), ori_weight=1.0)
        self.obs = self.env._get_obs()
        x, y, z = self.env.osc.get_ee_pos()
        # the action: where the gripper SHOULD be -> x, y, z, yaw, open(1)/closed(0)
        return np.array([x, y, z, yaw, 1.0], dtype=np.float32)

    def observe(self):
        """What the policy gets: two small images, 7 joint angles, gripper opening."""
        agent, wrist = [cv2.resize(self.picture(k), (IMG, IMG), interpolation=cv2.INTER_AREA)
                        for k in ("agent_view", "wrist_cam")]
        state = np.append(self.obs["joint_pos"], self.obs["gripper"]).astype(np.float32)
        return agent, wrist, state

    def picture(self, camera):
        return (self.obs[camera].transpose(1, 2, 0) * 255).round().astype(np.uint8)

    def apply(self, action):
        x, y, z, yaw, grip = action
        cmd = np.zeros(10, dtype=np.float32)
        cmd[:3] = (np.array([x, y, z]) - self.env.osc.get_ee_pos()) / 0.02
        cmd[3:9] = mat_to_rot6d(orient_down_mat(yaw))
        cmd[9] = 1.0 if grip > 0.5 else -1.0
        self.obs = self.env.step(cmd)[0]

    def opening(self):
        """How far the drawer is open, in meters. For scoring only, never for the policy."""
        env = self.env
        return float(env.data.qpos[env.model.jnt_qposadr[env._drawer_joint_id]])

    def success(self):
        return self.opening() > 0.10
