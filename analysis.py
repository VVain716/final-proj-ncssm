import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import itertools
from tqdm.auto import tqdm
in_features = 20
net = nn.Sequential(nn.Linear(in_features, 64), nn.ReLU(), nn.Linear(64, 2))
optimizer = optim.Adam(net.parameters(), lr=1e-3)
loss_func = nn.SmoothL1Loss()

def choose_action(net, state):
  with torch.no_grad():
    # no need to backpropagate
    q_vals = net(state)
    return int(torch.argmax(q_vals).item())


keys = ["SL Nice Only Strategies", "SL All Strategies (10 Past Steps)", "SL Mean Only Strategies (10 Past Steps)", "RL 10 Past Steps"]
defections = []
paths = ["modelsNiceOnly/model10.pth", "modelsSL/model10.pth", "modelsMeanOnly/model10.pth", "modelsRL/model10.pth"]

d = 0
for path in paths:
  net.load_state_dict(torch.load(path), weights_only=True)
  for x in tqdm(itertools.product((0.0, 1.0), repeat=in_features), total=2 ** in_features):
    state = torch.tensor(list(x))
    if choose_action(net, state) == 1:
      d += 1

defections.append(d)
plt.bar()



