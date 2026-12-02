import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import matplotlib.colors as clr
import numpy as np
import itertools
from tqdm.auto import tqdm
from tournament import *


in_features = 20
net = nn.Sequential(nn.Linear(in_features, 64), nn.ReLU(), nn.Linear(64, 2))
optimizer = optim.Adam(net.parameters(), lr=1e-3)
loss_func = nn.SmoothL1Loss()

def choose_action(net, state):
  with torch.no_grad():
    # no need to backpropagate
    q_vals = net(state)
    return int(torch.argmax(q_vals).item())


def get_state(prev_actions1, prev_actions2, in_features):
  vals = []
  feature = 0
  while feature < in_features // 2:
    if feature < len(prev_actions1):
      vals.append(float(prev_actions1[-(feature + 1)]))
      vals.append(float(prev_actions2[-(feature + 1)]))
    else:
      vals.append(-1.0)
      vals.append(-1.0)
    feature += 1

  return torch.tensor(vals)

# Compare a model and a strategy
def compare(net, strat, in_features):
  same = 0
  for player1 in itertools.product((0.0, 1.0), repeat=in_features // 2):
    for player2 in itertools.product((0.0, 1.0), repeat=in_features // 2):
      state = get_state(player1, player2, in_features)
      if choose_action(net, state) == strat(player1, player2):
        same += 1
  return same / (2 ** in_features)


keys = ["SL Nice Only", "SL All", "SL Mean Only", "RL"]
defections = []
defections_prev_actions = []
paths = ["modelsNiceOnly/model10.pth", "modelsSL/model10.pth", "modelsMeanOnly/model10.pth", "modelsRL/model10.pth"]

# for path in paths:
#   d = 0
#   # number of defections
#   net.load_state_dict(torch.load(path, weights_only=True))
#   for player1 in tqdm(itertools.product((0.0, 1.0), repeat=in_features // 2), total=2 ** (in_features // 2)):
#     for player2 in itertools.product((0.0, 1.0), repeat=in_features // 2):
#       state = get_state(player1, player2, in_features)
#       if choose_action(net, state) == 1:
#         d += 1
#   defections.append(d / 2 ** in_features)

#   agent_actions = [0 for _ in range(in_features // 2)]
#   opp_actions = [0 for _ in range(in_features // 2)]

#   arr = []
#   for i in range(0, in_features // 2):
#     opp_actions[i] = 1 # set action to a defection
#     state = get_state(agent_actions, opp_actions, in_features)
#     arr.append(choose_action(net, state))
#     opp_actions[i] = 0

#   # no defections
#   state = get_state(agent_actions, opp_actions, in_features)
#   arr.append(choose_action(net, state))
#   arr.reverse()
#   defections_prev_actions.append(arr)

# print(defections)

res = []

net.load_state_dict(torch.load(paths[0], weights_only=True))
arr = []
for strat in tqdm([alwaysCoop, alwaysDef, randomStrat, tft, stft, tftS, grudge]):
  arr.append(compare(net, strat, in_features))
res.append(arr)


net.load_state_dict(torch.load(paths[1], weights_only=True))
arr = []
for strat in tqdm([alwaysCoop, alwaysDef, randomStrat, tft, stft, tftS, grudge]):
  arr.append(compare(net, strat, in_features))
res.append(arr)


net.load_state_dict(torch.load(paths[2], weights_only=True))
arr = []
for strat in tqdm([alwaysCoop, alwaysDef, randomStrat, tft, stft, tftS, grudge]):
  arr.append(compare(net, strat, in_features))
res.append(arr)


net.load_state_dict(torch.load(paths[3], weights_only=True))
arr = []
for strat in tqdm([alwaysCoop, alwaysDef, randomStrat, tft, stft, tftS, grudge]):
  arr.append(compare(net, strat, in_features))
res.append(arr)


res = np.array(res)

strategies = ["Always Cooperate", "Always Defect", "Random", "Tit For Tat (TFT)", "Suspicious TFT", "Mean TFT", "Grudge"]

fig, ax = plt.subplots()
img = ax.matshow(res)
ax.set_yticks(np.arange(len(keys)))
ax.set_xticks(np.arange(len(strategies)))

ax.set_yticklabels(keys)
ax.set_xticklabels(strategies)

for i in range(len(keys)):
  for j in range(len(strategies)):
    ax.text(j, i, round(res[i, j], 2), ha="center", va="center", color="white")

fig.colorbar(img, ax=ax)
plt.show()

# normalized = clr.Normalize(vmin=0, vmax=1)
# colorMap = plt.get_cmap('RdYlGn_r')
# colors = colorMap(normalized(defections))
# fig, ax = plt.subplots(dpi=150)
# ax.barh(keys, defections, color=colors, edgecolor="black")
# ax.invert_yaxis()
# ax.set_xlabel("Defection Rate")
# ax.set_ylabel("Trained Models")
# plt.savefig('graphs/defections.png')
# plt.show()




