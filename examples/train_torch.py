"""Small synthetic PyTorch job. Install torch in your worker environment first."""
import os

import torch

from epochmatic.sdk import Session

TOTAL_STEPS = 500
torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.nn.Linear(8, 1).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
session = Session()
step, _ = session.restore_torch(model, optimizer)
for step in range(step + 1, TOTAL_STEPS + 1):
    x = torch.randn(256, 8, device=device)
    target = x.sum(dim=-1, keepdim=True)
    optimizer.zero_grad()
    loss = ((model(x) - target) ** 2).mean()
    loss.backward()
    optimizer.step()
    session.report(step, TOTAL_STEPS, loss=loss.item(), device=device)
    if step % 25 == 0 or session.should_stop:
        session.save_torch(step, model, optimizer)
    if session.should_stop:
        break
else:
    torch.save(model.state_dict(), session.output_dir / "model.pt")
