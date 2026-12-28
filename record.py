import argparse
import glob
import os
import numpy as np
from drawer_task import DrawerTask
from teleop import drive

parser = argparse.ArgumentParser()
parser.add_argument("--goal", type=int, default=50, help="stop once demos/ holds this many")
parser.add_argument("--angle", type=int, default=10, help="drawer sits within +/- this many degrees")
parser.add_argument("--min-angle", type=float, default=0, help="skip layouts closer to center than this")
args = parser.parse_args()

rows = []


def on_step(obs, action):
    rows.append((*obs, action))    # what the robot saw, then what it was told to do


os.makedirs("demos", exist_ok=True)
task = DrawerTask(args.angle)

seed = -1
while len(glob.glob("demos/*.npz")) < args.goal:
    seed += 1
    path = f"demos/{seed:03d}.npz"
    if os.path.exists(path):
        continue                   # already recorded, so you can stop and resume
    # the sim's first random draw for a seed is the drawer angle
    if abs(np.random.RandomState(seed).uniform(-args.angle, args.angle)) < args.min_angle:
        continue

    while True:
        rows.clear()
        result = drive(task, seed, on_step)
        if result == "quit":
            raise SystemExit
        if result == "save" and task.success():
            break
        print("not saved, same seed again")

    agent, wrist, state, action = zip(*rows)
    np.savez_compressed(path, agent=agent, wrist=wrist, state=state, action=action, angle=args.angle)
    print(f"saved {path}: {len(rows)} steps")
