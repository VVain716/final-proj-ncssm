import torch
import torch.nn as nn
import torch.optim as optim
import random
import matplotlib.pyplot as plt
import numpy as np

STEPS = 200

# ----------------------STRATEGIES-----------------------
def alwaysCoop(prevactions1, prevactions2):
  return 0

def alwaysDef(prevactions1, prevactions2):
  return 1

def randomStrat(prevactions1, prevactions2):
  return random.randint(0, 1)

def tft(prevactions1, prevactions2):
  return prevactions2[-1] if len(prevactions2) > 0 else 0

def stft(prevactions1, prevactions2):
  return prevactions2[-1] if len(prevactions2) > 0 else 1

def tftS(prevactions1, prevactions2):
  if random.random() < 0.10:
    return 1
  return prevactions2[-1] if len(prevactions2) > 0 else 0

def grudge(prevactions1, prevactions2):
  if len(prevactions2) == 0: 
    return 0 
  return prevactions1[-1] or prevactions2[-1] 


# -----------NEURAL NET FUNCS---------------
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

def choose_action(net, state):
  with torch.no_grad():
    # no need to backpropagate
    q_vals = net(state)
    return int(torch.argmax(q_vals).item())


def get_points(action1 : int, action2 : int) -> tuple:
  rewards = {
    (0, 0) : (3, 3),
    (0, 1) : (0, 5),
    (1, 0) : (5, 0),
    (1, 1) : (1, 1)
  }
  return rewards[(action1, action2)]

def run_tournament(net, in_features):
  strategies = [alwaysCoop, alwaysDef, randomStrat, tft, stft, tftS, grudge]

  pointsMatrix = [[0 for _ in range(len(strategies))] for _ in range(len(strategies))]
  print(pointsMatrix)
  for i in range(len(strategies)):
    for j in range(i, len(strategies)):
      strat1 = strategies[i]
      strat2 = strategies[j]

      points1 = 0
      points2 = 0
      prevactions1 = []
      prevactions2 = []
      # only one game needed
      for _ in range(STEPS):
        action1 = strat1(prevactions1, prevactions2)
        action2 = strat2(prevactions2, prevactions1)
        points1 += get_points(action1, action2)[0]
        points2 += get_points(action1, action2)[1]

        prevactions1.append(action1)
        prevactions2.append(action2)

      pointsMatrix[i][j] = points1
      pointsMatrix[j][i] = points2


  # Our net plays
  scores = []
  for i in range(len(strategies)):
    strat = strategies[i]

    points1 = 0
    points2 = 0
    prevactions1 = []
    prevactions2 = []
    # only one game needed
    for _ in range(STEPS):
      action1 = choose_action(net, get_state(prevactions1, prevactions2, in_features))
      action2 = strat(prevactions2, prevactions1)
      points1 += get_points(action1, action2)[0]
      points2 += get_points(action1, action2)[1]

      prevactions1.append(action1)
      prevactions2.append(action2)
    pointsMatrix[i].append(points2)
    scores.append(points1)

  points1 = 0
  points2 = 0
  prevactions1 = []
  prevactions2 = []
  for _ in range(STEPS):
    action1 = choose_action(net, get_state(prevactions1, prevactions2, in_features))
    action2 = choose_action(net, get_state(prevactions2, prevactions1, in_features))
    points1 += get_points(action1, action2)[0]
    points2 += get_points(action1, action2)[1]

    prevactions1.append(action1)
    prevactions2.append(action2)
  scores.append(points1)
  pointsMatrix.append(scores)
  print(pointsMatrix)
  return pointsMatrix

def plotMatrix(pointsMatrix):
  pointsMatrix = np.array(pointsMatrix)
  figure, axes = plt.subplots(figsize=(5, 5))
  axes.matshow(pointsMatrix, cmap="Blues", alpha=0.6)
  plt.show()


if __name__ == "__main__":
  in_features = 20
  net = nn.Sequential(nn.Linear(in_features, 64), nn.ReLU(), nn.Linear(64, 2))
  net.load_state_dict(torch.load(f"modelsNiceOnly/model{in_features // 2}.pth", weights_only=True))
  pointsMatrix = run_tournament(net, in_features)
  plotMatrix(pointsMatrix)




