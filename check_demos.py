import glob
import matplotlib.pyplot as plt
import numpy as np
from drawer_task import DrawerTask

files = sorted(glob.glob("demos/*.npz"))
demos = [np.load(f) for f in files]

# 1. every demo's commands on one plot: outliers jump out
fig, axes = plt.subplots(5, 1, figsize=(9, 10), sharex=True)
for d in demos:
    for i, name in enumerate(["x (m)", "y (m)", "z (m)", "yaw (rad)", "gripper"]):
        axes[i].plot(d["action"][:, i], alpha=0.4)
        axes[i].set_ylabel(name)
axes[-1].set_xlabel("step")
fig.savefig("demos.png", dpi=120)

# 2. the ranges: this is why we normalize
state = np.concatenate([d["state"] for d in demos])
print("state min", state.min(0).round(2))
print("state max", state.max(0).round(2))
print("steps per demo:", [len(d["action"]) for d in demos])

# 3. replay the saved actions: does the drawer still open?
tasks = {}
for f, d in zip(files, demos):
    angle = int(d["angle"])            # rebuild the layout this demo was recorded in
    if angle not in tasks:
        tasks[angle] = DrawerTask(angle)
    task = tasks[angle]
    task.reset(int(f[-7:-4]))          # the file name is the seed
    for action in d["action"]:
        task.apply(action)
    print(f, "OK" if task.success() else "REPLAY FAILED")
