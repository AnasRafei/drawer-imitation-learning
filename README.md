# Teaching a robot arm to open a drawer

I drove a simulated Franka Panda by keyboard, recorded 80 demos, and trained a small ACT-style transformer policy to open the drawer by itself. On 100 layouts it never saw in training, with the drawer up to 45° to either side, it succeeds **64% of the time**.

![Policy opening a drawer about 43 degrees off center](media/pass.gif)

*Left: scene camera. Right: wrist camera. The policy sees these two images, the joint angles and the gripper opening, and nothing else.*

## Results

| Trained on | Tested on | Success |
| --- | --- | --- |
| 50 demos, drawer within ±10° | within ±10° | 97% |
| Same policy | within ±45° | 26% |
| 80 demos (30 added between 10° and 45°) | within ±45° | **64%** |

Each score is 100 new layouts. A pass means the drawer is open more than 10 cm **and** the gripper is holding the handle. Both policies trained for 3,000 steps, one run each.

The first policy was nearly perfect at the angles it trained on. Past them it broke: the widest clean grasp I could confirm on video was about 14°. Adding 30 demos across the full range took it from 26% to 64%.

## What went wrong, and how I fixed it

### 1. Low loss, 0 for 18

My first policy trained without errors, then parked above the handle every time. I had normalized the training data with a separate mean and standard deviation for each demo, but deployment used statistics from the whole dataset. A target height of 0.82 m came out as 0.97 m. After I used the same statistics in both places, it opened the drawer in 50 of 50 layouts within ±10° (by my original check, which only asked if the drawer was open).

### 2. Stuck above the handle

![Arm frozen above the handle](media/stuck.gif)

*Double speed.*

The policy predicts 10 actions at a time and runs 5 before looking again. When I ran only 1, the arm froze above the handle. At that point, the most common first step in my demos barely moves, so that is what each chunk started with. The next observation looked nearly the same, so the policy made the same prediction again. Running 5 steps breaks the loop.

### 3. A pass that wasn't

![Closed gripper snagging the handle](media/snag.gif)

*Half speed.*

When I first tested wider angles, one of the passes looked off. On video, the gripper closed beside the handle, then snagged it on the way back. My success check only asked if the drawer was open, so I added the grasp requirement and used it for the results above.

### 4. An 84% that was really 64%

I first scored this policy at 42 of 50. But I had been comparing policies on those same 50 layouts, so the winner's score was partly luck. On 100 fresh layouts it dropped to 64%, which is the number I report.

I also retrained with up to 10,000 steps. On the original 50 layouts, that run went 15, 33, 33, 37, 37 (at 2,000 to 10,000 steps). Training longer helped, then leveled off.

## What still fails

![Arm lost after missing the handle](media/fail.gif)

*Double speed.*

About a third of the layouts. On the first 50 I tested, 7 of the 8 failures ran out of time, all with the drawer more than 20° off center. In this one, the arm loses the handle and drifts somewhere it has no demos for. My next step would be demos that start off course and recover.

## Run it

You need Python 3.9 to 3.11.

```bash
pip install -r requirements.txt
python -m panda_tabletop.download_assets   # robot meshes, about 33 MB
python deploy.py 100                       # test the included policy
```

To train your own:

```bash
python teleop.py                                          # practice driving
python record.py --goal 50 --angle 10                     # 50 demos near center
python check_demos.py                                     # replay and plot them
python train.py && mv policy.pt policy_narrow.pt
python deploy.py 100 policy_narrow.pt 10                  # test within 10 degrees
python deploy.py 100 policy_narrow.pt 45                  # test within 45 degrees

python record.py --goal 80 --angle 45 --min-angle 10      # 30 more at wide angles
python train.py
python deploy.py 100
```

**Keys:** `w`/`s` toward/away from the drawer, `a`/`d` sideways, `r`/`f` up/down, `q`/`e` rotate, Space gripper, Enter save, Backspace redo, Esc quit.

| File | What it does |
| --- | --- |
| `drawer_task.py` | Wraps the simulator into one task, with steadier arm control |
| `teleop.py`, `record.py` | Drive the arm and save demos |
| `check_demos.py` | Replays and plots demos to catch bad ones |
| `model.py` | CNN + transformer that predicts 10 actions at a time |
| `train.py` | Trains the policy to copy the demos |
| `deploy.py` | Runs the policy and scores it |

The model is a simplified [ACT](https://arxiv.org/abs/2304.13705): same action chunking, but without the CVAE.

## Credits

- The simulator is [panda-tabletop-sim](https://github.com/Aaronzkd/panda-tabletop-sim), from the Atomic Policy authors (MIT license).
