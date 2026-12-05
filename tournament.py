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

def chooseAction(net, state):
  with torch.no_grad():
    # no need to backpropagate
    q_vals = net(state)
    return int(torch.argmax(q_vals).item())


def getPoints(action1 : int, action2 : int) -> tuple:
  rewards = {
    (0, 0) : (3, 3),
    (0, 1) : (0, 5),
    (1, 0) : (5, 0),
    (1, 1) : (1, 1)
  }
  return rewards[(action1, action2)]


# ------------------------ TOURNAMENT -------------------------
def run_tournament(net, in_features):
  """
  Neural Network plays everyone including itself
  """
  strategies = [alwaysCoop, alwaysDef, randomStrat, tft, stft, tftS, grudge]


  # Store a points matrix for results
  pointsMatrix = [[0 for _ in range(len(strategies))] for _ in range(len(strategies))]
  print(pointsMatrix)

  # Every strategy plays every other strategy including itself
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
        points1 += getPoints(action1, action2)[0]
        points2 += getPoints(action1, action2)[1]

        prevactions1.append(action1)
        prevactions2.append(action2)

      pointsMatrix[i][j] = points1
      pointsMatrix[j][i] = points2


  # Our net plays every other strategy
  scores = []
  for i in range(len(strategies)):
    strat = strategies[i]

    avgpoints1 = 0
    avgpoints2 = 0
    
    # 10 games
    for game in range(10):
      points1 = 0
      points2 = 0
      prevactions1 = []
      prevactions2 = []
      for _ in range(STEPS):

        # Net and strat choose actions, and get rewarded as a result
        action1 = chooseAction(net, get_state(prevactions1, prevactions2, in_features))
        action2 = strat(prevactions2, prevactions1)
        points1 += getPoints(action1, action2)[0]
        points2 += getPoints(action1, action2)[1]

        prevactions1.append(action1)
        prevactions2.append(action2)
      avgpoints1 += points1
      avgpoints2 += points2
    pointsMatrix[i].append(avgpoints2 // 10)
    scores.append(avgpoints1 // 10)


  # Net plays itself only once (entirely deterministic)
  points1 = 0
  points2 = 0
  prevactions1 = []
  prevactions2 = []
  for _ in range(STEPS):
    # net chooses an action for itself and its opponent
    action1 = chooseAction(net, get_state(prevactions1, prevactions2, in_features))
    action2 = chooseAction(net, get_state(prevactions2, prevactions1, in_features))
    points1 += getPoints(action1, action2)[0]
    points2 += getPoints(action1, action2)[1]

    prevactions1.append(action1)
    prevactions2.append(action2)

  # add to points matrix
  scores.append(points1)
  pointsMatrix.append(scores)
  print(pointsMatrix)
  return pointsMatrix

def plotMatrix(pointsMatrix):
  """
  Graphs the pointsMatrix, also calculates average
  """
  for idx, arr in enumerate(pointsMatrix):
    # Calculates average
    avg = np.average(arr)
    print(avg)
    pointsMatrix[idx].append(avg)

  # Converts to NP Array for easy use in matplotlib
  res = np.array(pointsMatrix)

  # Labels for the matrix
  strategies = ["Always\nCooperate", "Always\nDefect", "Random", "TFT", "Suspicious\nTFT", "Mean\nTFT", "Grudge", "RL"]
  keys = ["Always\nCooperate", "Always\nDefect", "Random", "TFT", "Suspicious\nTFT", "Mean\nTFT", "Grudge", "RL", "Average"]
  fig, ax = plt.subplots(figsize=(9,8))
  img = ax.matshow(res)
  ax.set_yticks(np.arange(len(strategies)))
  ax.set_xticks(np.arange(len(keys)))

  ax.set_yticklabels(strategies)
  ax.set_xticklabels(keys)

  # Pastes text on graph
  for i in range(len(strategies)):
    for j in range(len(keys)):
      ax.text(j, i, round(res[i, j], 2), ha="center", va="center", color="white")

  # Colors the matrix
  fig.colorbar(img, ax=ax)

  # Renders graph where we can then show
  plt.show()


if __name__ == "__main__":
  in_features = 20
  net = nn.Sequential(nn.Linear(in_features, 64), nn.ReLU(), nn.Linear(64, 2))
  net.load_state_dict(torch.load(f"modelsRL/model{in_features // 2}.pth", weights_only=True))
  pointsMatrix = run_tournament(net, in_features)
  plotMatrix(pointsMatrix)



