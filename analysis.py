import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import matplotlib.colors as clr
import numpy as np
import itertools
from tqdm.auto import tqdm
from tournament import *
# Import necessary libraries


# Define a Network with 20 variables that goes into the agent (10 past actions of the agent itself and the opponent)
in_features = 20
net = nn.Sequential(nn.Linear(in_features, 64), nn.ReLU(), nn.Linear(64, 2))
optimizer = optim.Adam(net.parameters(), lr=1e-3)
loss_func = nn.SmoothL1Loss()


def chooseAction(net, state):
  """
  Chooses an action for the network
  """
  with torch.no_grad():
    # no need to backpropagate
    q_vals = net(state)
    return int(torch.argmax(q_vals).item())

def get_state(prev_actions1, prev_actions2, in_features):
  """
  Returns state in the form of a tensor
  """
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


def compare(net, strat, in_features):
  """
  Compare a model and a set prebuilt strategy
  """


  same = 0

  # iterates over all the possible actions
  for player1 in itertools.product((0.0, 1.0), repeat=in_features // 2):
    for player2 in itertools.product((0.0, 1.0), repeat=in_features // 2):
      state = get_state(player1, player2, in_features)
      # if the model and the strategy return the same action, we add one to our counter
      if chooseAction(net, state) == strat(player1, player2):
        same += 1
  return same / (2 ** in_features)

# Keys/Values for graphing
keys = ["SL Nice Only", "SL All", "SL Mean Only", "RL", "Always Coop", "Always Def", "Random", "Tit for Tat (TFT)", "Suspicious TFT", "Mean TFT", "Grudge"]
defections = []

# Paths to all the models
paths = ["modelsNiceOnly/model10.pth", "modelsSL/model10.pth", "modelsMeanOnly/model10.pth", "modelsRL/model10.pth"]


# Iterates over each model and gets the rate of defection for each model
for path in paths:
  d = 0
  # number of defections
  net.load_state_dict(torch.load(path, weights_only=True))
  for player1 in tqdm(itertools.product((0.0, 1.0), repeat=in_features // 2), total=2 ** (in_features // 2)):
    for player2 in itertools.product((0.0, 1.0), repeat=in_features // 2):
      state = get_state(player1, player2, in_features)
      if chooseAction(net, state) == 1:
        d += 1
  defections.append(d / 2 ** in_features)

# Additionally iterates over every strategy and finds the number of defections
for strat in tqdm([alwaysCoop, alwaysDef, randomStrat, tft, stft, tftS, grudge]):
  d = 0
  for player1 in itertools.product((0.0, 1.0), repeat=in_features // 2):
    for player2 in itertools.product((0.0, 1.0), repeat=in_features // 2):
      action = strat(player1, player2)
      if action == 1:
        d += 1
  defections.append(d / 2 ** in_features)


"""Graphs the defections on a bar graph"""

# gets colors from green to red
normalized = clr.Normalize(vmin=0, vmax=1)
colorMap = plt.get_cmap('RdYlGn_r')
colors = colorMap(normalized(defections))
fig, ax = plt.subplots(dpi=150)

# plots bars
bars = ax.barh(keys, defections, color=colors, edgecolor="black")
ax.bar_label(bars, padding=4)
ax.invert_yaxis()
ax.set_xlabel("Defection Rate")
ax.set_ylabel("Trained Models")

# saves figure
plt.savefig('graphs/defections.png')
plt.show()




res = []

# Loads the Nice-Only model, compares it to all the other strategies, and stores it in res
net.load_state_dict(torch.load(paths[0], weights_only=True))
arr = []
for strat in tqdm([alwaysCoop, alwaysDef, randomStrat, tft, stft, tftS, grudge]):
  arr.append(compare(net, strat, in_features))
res.append(arr)

# Model with all strategies
net.load_state_dict(torch.load(paths[1], weights_only=True))
arr = []
for strat in tqdm([alwaysCoop, alwaysDef, randomStrat, tft, stft, tftS, grudge]):
  arr.append(compare(net, strat, in_features))
res.append(arr)

# Mean only Model
net.load_state_dict(torch.load(paths[2], weights_only=True))
arr = []
for strat in tqdm([alwaysCoop, alwaysDef, randomStrat, tft, stft, tftS, grudge]):
  arr.append(compare(net, strat, in_features))
res.append(arr)

# Reinforcement Learning
net.load_state_dict(torch.load(paths[3], weights_only=True))
arr = []
for strat in tqdm([alwaysCoop, alwaysDef, randomStrat, tft, stft, tftS, grudge]):
  arr.append(compare(net, strat, in_features))
res.append(arr)

# Converts to numpy array for easier graphing
res = np.array(res)


# -------- Graphs the results on a similarity matrix ---------------------------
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




