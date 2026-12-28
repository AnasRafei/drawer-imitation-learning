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

Each score is 100 new layouts that I never used for training or tuning. A pass means the drawer is open more than 10 cm **and** the gripper is holding the handle. Both policies trained for 3,000 steps, one run each.

The two ±45° tests use the same layouts, so the main difference between those policies is their data.

## How far does it generalize?

I trained the first policy only on drawers within ±10°, then tested it at up to 45° to find where it breaks.

| Drawer angle | What happened |
| --- | --- |
| Up to about 15° | Clean grasps |
| About 16° to 22° | The drawer opened, but every pass I checked on video was a lucky snag |
| Past 22° | Never opened |

So it stretched about 5° past its training data, then failed. That told me what to record next: 30 demos between 10° and 45°.

## What I learned

### A pass isn't always a pass

![Closed gripper snagging the handle](media/snag.gif)

*Half speed.*

One wide-angle pass looked off, so I watched the video. The gripper had closed beside the handle, then snagged it on the way back. My success check only asked if the drawer was open. I changed it to require a real grasp, which made the test harder and the scores honest.

### Looking more often can make it worse

![Arm frozen above the handle](media/stuck.gif)

*Double speed.*

The policy predicts 10 actions at a time and runs 5 before looking again. I tried running only 1, and the arm froze above the handle. At that point, the most common first step in my demos barely moves, so that is what each chunk started with. The next observation looked nearly the same, so the policy made the same prediction again. Running 5 steps breaks the loop.

### Low loss doesn't mean it works

An early version trained without errors, then failed 18 out of 18 times. The training data and the deployed policy were normalized with different statistics, so a target height of 0.82 m came out as 0.97 m. The loss looked fine because it never sees that mismatch.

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

- The simulator is [panda-tabletop-sim](https://github.com/Aaronzkd/panda-tabletop-sim) (MIT license), built by Kaidi for Atomic Policy, a research paper I co-authored.
