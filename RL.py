import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import copy

# 0 = split, 1 = steal
def get_points(action1 : int, action2 : int) -> tuple:
  rewards = {
    (0, 0) : (3, 3),
    (0, 1) : (0, 5),
    (1, 0) : (5, 0),
    (1, 1) : (1, 1)
  }
  return rewards[(action1, action2)]

def choose_action(net, state, epsilon):
  if random.random() < epsilon:
    return random.randint(0, 1)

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
# Train
def train(in_features, games, steps, graph_step, epsilon_default, gamma, target_update, past_net=None):
  net = nn.Sequential(nn.Linear(in_features, 64), nn.ReLU(), nn.Linear(64, 2))
  if past_net is not None:
    net.load_state_dict(past_net.state_dict())
  target = copy.deepcopy(net)
  optimizer = optim.Adam(net.parameters(), lr=1e-3)
  loss_func = nn.SmoothL1Loss()

  player1totals = []
  player2totals = []
  training_loss = []

  epsilon = 1
  epsilon_rate = 0.98
  games_low_loss = 0
  for game in range(games):
    player1_total = 0
    player2_total = 0

    prev_actions1 = []
    prev_actions2 = []

    player1_state = get_state(prev_actions1, prev_actions2, in_features) 
    player2_state = get_state(prev_actions2, prev_actions1, in_features)

    avg_loss = 0.0

    for step in range(steps):
      action1 = choose_action(net, player1_state, epsilon)
      action2 = choose_action(net, player2_state, epsilon)

      pred1 = net(player1_state)[action1]
      pred2 = net(player2_state)[action2]

      reward1 = get_points(action1, action2)[0]
      reward2 = get_points(action1, action2)[1]

      prev_actions1.append(action1)
      prev_actions2.append(action2)

      next1 = get_state(prev_actions1, prev_actions2, in_features)
      next2 = get_state(prev_actions2, prev_actions1, in_features)

      with torch.no_grad():
        future1 = 0.0
        if step != steps - 1:
          futureq_vals = target(next1)
          future1 = torch.max(futureq_vals).item()

        future2 = 0.0
        if step != steps - 1:
          futureq_vals = target(next2)
          future2 = torch.max(futureq_vals).item()


      loss = loss_func(pred1, torch.tensor(reward1 + gamma * future1)) + loss_func(pred2, torch.tensor(reward2 + gamma * future2))
      avg_loss += loss.item()
      
      optimizer.zero_grad()
      loss.backward()
      optimizer.step()

      player1_state = next1
      player2_state = next2

      player1_total += reward1
      player2_total += reward2
    epsilon = max(epsilon * epsilon_rate, epsilon_default)

    if (game + 1) % target_update == 0:
      target.load_state_dict(net.state_dict())

    if (game + 1) % graph_step == 0:
      player1totals.append(player1_total)
      player2totals.append(player2_total)
      training_loss.append(avg_loss / steps)
    if epsilon <= epsilon_default and avg_loss / steps < 0.75:
      games_low_loss += 1
      if games_low_loss == 20:
        print(game)
        return net, player1totals, player2totals, training_loss
    else:
      games_low_loss = 0
    
  return net, player1totals, player2totals, training_loss

def test(net, in_features, steps):

  # plays itself and records score

  total1 = 0
  total2 = 0

  past1 = []
  past2 = []

  state1 = get_state(past1, past2, in_features)
  state2 = get_state(past2, past1, in_features)
  for step in range(steps):
    action1 = choose_action(net, state1, 0) # always choose best outcome
    action2 = choose_action(net, state2, 0)

    reward1 = get_points(action1, action2)[0]
    reward2 = get_points(action1, action2)[1]

    past1.append(action1)
    past2.append(action2)

    total1 += reward1
    total2 += reward2

    state1 = get_state(past1, past2, in_features)
    state2 = get_state(past2, past1, in_features)
  return (total1 + total2) // 2 # Takes average of two agents score