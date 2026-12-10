"""Coordinate MLP mapping geometry and continuous normalized frequency to six outputs."""
import numpy as np
import torch
from torch import nn


def coordinates(freq):
    t = torch.as_tensor(2 * (freq - freq[0]) / (freq[-1] - freq[0]) - 1, dtype=torch.float32)
    phase = torch.pi * t[:, None] * 2 ** torch.arange(6)
    return torch.cat((t[:, None], phase.sin(), phase.cos()), dim=1)


class FrequencyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(30, 128), nn.SiLU(), nn.Linear(128, 128),
                                 nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 6))

    def forward(self, x, f):
        return self.net(
            torch.cat((x.expand(*f.shape[:-1], x.shape[-1]), f), dim=-1))


class FrequencyModel:
    def fit(self, x, responses, freq):
        torch.manual_seed(20261209)
        self.model = FrequencyNet()
        self.freq = coordinates(freq)
        x = torch.tensor(x, dtype=torch.float32)
        y = torch.from_numpy(responses)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001)
        for epoch in range(120):
            for rows in torch.randperm(len(x)).split(128):
                bins = torch.randint(len(freq), (len(rows), 24))
                truth = y[rows[:, None], bins]
                output = self.model(x[rows, None], self.freq[bins])
                loss = nn.functional.mse_loss(output, torch.cat((truth.real, truth.imag), dim=-1))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if (epoch + 1) % 30 == 0:
                print(f"Frequency MLP epoch {epoch+1}/120", flush=True)
        self.model.eval()
        return self

    @torch.inference_mode()
    def predict(self, x):
        x = torch.as_tensor(x, dtype=torch.float32)
        parts = []
        for rows in x.split(4):
            output = self.model(rows[:, None], self.freq.expand(len(rows), -1, -1)).numpy()
            parts.append(output[..., :3] + 1j * output[..., 3:])
        return np.concatenate(parts)
