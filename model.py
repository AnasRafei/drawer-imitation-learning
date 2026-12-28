import torch
import torch.nn as nn

CHUNK = 10   # predict the next 10 actions (1 second)


class MiniACT(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=2, padding=1), nn.GroupNorm(8, o), nn.ReLU())
        self.cnn = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, dim))
        self.where = nn.Parameter(torch.randn(1, 2 * 64, dim) * 0.02)
        self.state = nn.Linear(8, dim)
        self.queries = nn.Parameter(torch.randn(1, CHUNK, dim) * 0.02)
        self.transformer = nn.Transformer(dim, nhead=4, num_encoder_layers=2, num_decoder_layers=2,
                                          dim_feedforward=256, dropout=0.1, batch_first=True)
        self.out = nn.Linear(dim, 5)

    def forward(self, agent, wrist, state):
        b = len(state)
        feats = self.cnn(torch.cat([agent, wrist]))            # both cameras, same CNN
        feats = feats.flatten(2).transpose(1, 2)               # 64 patches per camera
        feats = torch.cat([feats[:b], feats[b:]], dim=1) + self.where
        tokens = torch.cat([feats, self.state(state)[:, None]], dim=1)
        return self.out(self.transformer(tokens, self.queries.expand(b, -1, -1)))
