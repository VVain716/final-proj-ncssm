import random
import torch
import torch.nn as nn
import torch.optim as optim
import copy
from tournament import alwaysCoop, alwaysDef, randomStrat, tft, stft, tftS, grudge
from tqdm.auto import tqdm
# Imports libraries


# 0 = cooperate, 1 = defect
def getPoints(action1 : int, action2 : int) -> tuple:
  """
  Returns rewards based on actions chosen
  """
  rewards = {
    (0, 0) : (3, 3),
    (0, 1) : (0, 5),
    (1, 0) : (5, 0),
    (1, 1) : (1, 1)
  }
  return rewards[(action1, action2)]

def chooseAction(net, state, epsilon):
  """
  Chooses an action based on the network's q-values, random actin with rate epsilon
  """
  if random.random() < epsilon:
    # random action
    return random.randint(0, 1)

  # chooses action with highest reward
  with torch.no_grad():
    q_vals = net(state)
    return int(torch.argmax(q_vals).item())

def get_state(prev_actions1, prev_actions2, in_features):
  """
  Generates state in the form of a tensor based on previous values. In_features represents how many values we are keeping track of
  """
  vals = []
  feature = 0
  while feature < in_features // 2:
    # repeatedly iterates over previous actions
    if feature < len(prev_actions1):
      vals.append(float(prev_actions1[-(feature + 1)]))
      vals.append(float(prev_actions2[-(feature + 1)]))
    else:
      # If we have reached the end of all the known information, we add -1.0 which represents a placeholder value
      vals.append(-1.0)
      vals.append(-1.0)
    feature += 1

  return torch.tensor(vals)

def agent(prev_actions1, prevactions2, x):
  """
  Returns the prebuilt strategy's decision based on the strategy itself along with whether it is a nice or mean strategy
  """
  niceStrats = [alwaysCoop, tft, grudge]
  meanStrats = [alwaysDef, stft, tftS]
  strategies = [alwaysCoop, alwaysDef, tft, stft, tftS, grudge]
  return meanStrats[x](prev_actions1, prevactions2) # MUST CHANGE FOR EACH TRIAL!

def train(in_features, games, steps, graph_step, epsilon_default, gamma, x, target_step=10, past_net=None):
  """
  Generates new network/Updates any past neural networks based on training
  """

  # Defines network infrastructure, three layers: two Linear Layers with one activation layer in the middle
  net = nn.Sequential(nn.Linear(in_features, 64), nn.ReLU(), nn.Linear(64, 2))
  
  # Loads past network if it is given
  if past_net is not None:
    net.load_state_dict(past_net.state_dict())

  # defines a model that updates less-frequently
  target = copy.deepcopy(net)

  # defines optimizer and loss functions
  optimizer = optim.Adam(net.parameters(), lr=1e-3)
  loss_func = nn.SmoothL1Loss()

  # Keeps track of totals and training loss
  player1totals = []
  player2totals = []
  training_loss = []


  # Epsilon Decay
  epsilon = 1
  epsilon_rate = 0.98

  # Variable to check whether loss is plateauing
  games_low_loss = 0
  for game in range(games):
    player1_total = 0
    player2_total = 0

    prev_actions1 = []
    prev_actions2 = []

    # Gets player states, we only need a torch tensor for player 1's state as it is the neural network.
    player1_state = get_state(prev_actions1, prev_actions2, in_features) 

    avg_loss = 0.0

    for step in range(steps):
      # chooses best action with some epsilon value representing uncertainty
      action1 = chooseAction(net, player1_state, epsilon)
      
      # opponent is a prebuilt strategy
      action2 = agent(prev_actions1, prev_actions2, x)

      # Gets current predicted q value, represents q_old
      pred1 = net(player1_state)[action1]

      # get rewards for the actions chosen by the agents
      reward1 = getPoints(action1, action2)[0]
      reward2 = getPoints(action1, action2)[1]

      # add to past actions
      prev_actions1.append(action1)
      prev_actions2.append(action2)

      # get new states for the agent
      next1 = get_state(prev_actions1, prev_actions2, in_features)

      # get the maximum future rewards (q values based on the model's predictions). Uses the stationary network target instead of the current network to ensure that agents aren't making decisions while they are learning
      with torch.no_grad():
        future1 = 0.0
        
        futureq_vals = target(next1)
        future1 = torch.max(futureq_vals).item()
      # get loss (offset between q_old and q_new) and update
      loss = loss_func(pred1, torch.tensor(reward1 + gamma * future1))
      avg_loss += loss.item()
      optimizer.zero_grad()
      loss.backward()
      optimizer.step()

      # update player states
      player1_state = next1

      # update rewards
      player1_total += reward1
      player2_total += reward2

    # epsilon decay operation
    epsilon = max(epsilon * epsilon_rate, epsilon_default)

    # undates stationary target network after a certain interval
    if (game + 1) % graph_step == 0:
      player1totals.append(player1_total)
      player2totals.append(player2_total)
      training_loss.append(avg_loss / steps)

    # for graphing the training itself, append to training loss after a certain interval
    if (game + 1) % target_step == 0:
      target.load_state_dict(net.state_dict())

    # if loss stays low and plateaus, we can stop training now
    if epsilon <= epsilon_default and avg_loss / steps < 0.75:
      games_low_loss += 1
      if games_low_loss == 20:
        return net, player1totals, player2totals, training_loss
    else:
      games_low_loss = 0
  return net, player1totals, player2totals, training_loss
