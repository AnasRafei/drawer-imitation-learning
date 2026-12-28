import cv2
import numpy as np
from drawer_task import DrawerTask

MOVE, TURN = 0.02, 0.1     # 2 cm and about 6 degrees per keypress
KEYS = {"w": (0, MOVE), "s": (0, -MOVE), "a": (1, MOVE), "d": (1, -MOVE),
        "r": (2, MOVE), "f": (2, -MOVE), "q": (3, TURN), "e": (3, -TURN)}


def drive(task, seed, on_step=None):
    """Drive one episode. Returns 'save', 'discard' or 'quit'."""
    action = task.reset(seed)
    while True:
        view = np.hstack([task.picture("agent_view"), task.picture("wrist_cam")])
        view = cv2.resize(view, None, fx=2, fy=2)
        cv2.putText(view, f"seed {seed}  {'OPEN - press Enter' if task.success() else ''}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("teleop", cv2.cvtColor(view, cv2.COLOR_RGB2BGR))
        code = cv2.waitKey(100) & 0xFF
        if code == 13: return "save"
        if code in (8, 127): return "discard"
        if code == 27: return "quit"
        key = chr(code).lower()
        if key not in KEYS and key != " ":
            continue                       # no key: the sim waits for you

        action = action.copy()
        if key == " ":
            action[4] = 1.0 - action[4]    # gripper is binary
        else:
            axis, amount = KEYS[key]
            action[axis] += amount
        for _ in range(8 if key == " " else 1):   # give the fingers time to move
            if on_step:
                on_step(task.observe(), action)   # what you saw, then what you did
            task.apply(action)


if __name__ == "__main__":
    task = DrawerTask()
    seed = 0
    while drive(task, seed) != "quit":
        seed += 1
