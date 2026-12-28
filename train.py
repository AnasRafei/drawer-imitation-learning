import glob
import numpy as np
import torch
from model import MiniACT, CHUNK

STEPS, BATCH = 3000, 32
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

demos = [dict(np.load(f)) for f in sorted(glob.glob("demos/*.npz"))]
n_val = max(1, len(demos) // 10)          # hold out whole demos, not random rows
train, val = demos[n_val:], demos[:n_val]

# normalization: computed on training demos only
states = np.concatenate([d["state"] for d in train])
actions = np.concatenate([d["action"] for d in train])
stats = {"s_mean": states.mean(0), "s_std": states.std(0) + 1e-3,
         "a_mean": actions.mean(0), "a_std": actions.std(0) + 1e-3}

def to_image(x):
    return torch.as_tensor(np.stack(x), device=device).permute(0, 3, 1, 2).float() / 255 - 0.5

def make_batch(demos, rng):
    agent, wrist, state, target = [], [], [], []
    for _ in range(BATCH):
        d = demos[rng.integers(len(demos))]
        t = rng.integers(len(d["action"]))
        # the next CHUNK actions; past the end, repeat the last one
        idx = np.minimum(np.arange(t, t + CHUNK), len(d["action"]) - 1)
        agent.append(d["agent"][t]); wrist.append(d["wrist"][t])
        state.append((d["state"][t] - stats["s_mean"]) / stats["s_std"])
        target.append((d["action"][idx] - stats["a_mean"]) / stats["a_std"])

    as_tensor = lambda x: torch.as_tensor(np.stack(x), device=device, dtype=torch.float32)
    return to_image(agent), to_image(wrist), as_tensor(state), as_tensor(target)

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    model = MiniACT().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    for step in range(1, STEPS + 1):
        agent, wrist, state, target = make_batch(train, rng)
        pred_actions = model(agent, wrist, state)
        loss = (pred_actions - target).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0:
            model.eval()
            with torch.no_grad():
                a, w, s, y = make_batch(val, np.random.default_rng(1))
                val_loss = (model(a, w, s) - y).abs().mean()
            model.train()
            print(f"step {step}  train {loss.item():.3f}  val {val_loss.item():.3f}", flush=True)
            torch.save({"model": model.state_dict(), "stats": stats}, "policy.pt")
