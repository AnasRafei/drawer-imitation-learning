import os
import sys
import imageio
import numpy as np
import torch
from drawer_task import DrawerTask, MAX_STEPS
from model import MiniACT

USE = 5   # run 5 of the 10 predicted actions, then look again
n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
path = sys.argv[2] if len(sys.argv) > 2 else "policy.pt"
angle = int(sys.argv[3]) if len(sys.argv) > 3 else 45   # drawer sits within +/- this many degrees
ckpt = torch.load(path, map_location="cpu", weights_only=False)
model = MiniACT(); model.load_state_dict(ckpt["model"]); model.eval()
st = ckpt["stats"]

def predict(agent, wrist, state):
    img = lambda x: torch.as_tensor(x).permute(2, 0, 1)[None].float() / 255 - 0.5
    s = torch.as_tensor((state - st["s_mean"]) / st["s_std"], dtype=torch.float32)[None]
    with torch.no_grad():
        out = model(img(agent), img(wrist), s)[0].numpy()
    return out * st["a_std"] + st["a_mean"]     # back to meters and radians

os.makedirs("rollouts", exist_ok=True)
task = DrawerTask(angle)
wins = 0
for seed in range(2000, 2000 + n):              # seeds no demo ever used
    task.reset(seed)
    frames, steps = [], 0
    while steps < MAX_STEPS and not task.success():
        for action in predict(*task.observe())[:USE]:
            task.apply(action)
            frames.append(np.hstack([task.picture("agent_view"), task.picture("wrist_cam")]))
            steps += 1
    # told to close, but the fingers aren't shut: something is between them
    held = bool(task.obs["gripper"][0] > 0.05 and action[4] < 0.5)
    passed = task.success() and held
    wins += int(passed)
    print(f"seed {seed}: {'PASSED' if passed else 'failed'}  drawer {task.opening() * 100:.1f} cm  held: {held}")
    imageio.mimwrite(f"rollouts/{seed}.mp4", frames, fps=10)
print(f"success: {wins}/{n}")
