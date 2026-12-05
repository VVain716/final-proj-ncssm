"""
Place to train the models themselves
"""

# from SL import train
from RL import train
from RL import test
# Imports the required train and test functions from SL and RL

from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import torch

# Defines set parameters for the model
GAMES = 500
STEPS = 200
EPOCHS = 20
GRAPH_STEP = 1
EPSILON_DEFAULT = 0.05
GAMMA = 0.95
TRAINING_LOOPS = 3

# Repeatedly trains the model
for in_features in range(1, 11):
  net, player1totals, player2totals, training_loss = train(in_features * 2, GAMES, STEPS, GRAPH_STEP, EPSILON_DEFAULT, GAMMA, 10, past_net=None)
  net = None

  # The network trains off itself. After a training session finishes, we pass the network into the training function again to further update.
  for epoch in range(EPOCHS):
    print(f"RUNNING EPOCH {epoch + 1}")
    for loop in range(TRAINING_LOOPS):
      net, player1totals, player2totals, training_loss = train(in_features * 2, GAMES, STEPS, GRAPH_STEP, EPSILON_DEFAULT, GAMMA, loop, 10, past_net=net)
      
  # Get score when the network plays against itself
  score = test(net, in_features * 2, STEPS)
  print(score)

  # Saves network
  torch.save(net.state_dict(), f"modelsRL/model{in_features}.pth")


# NOTE: This file is set up where we internally hardcode the model, the training functions, and the path where it gets saved.
