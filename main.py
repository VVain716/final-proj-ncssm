from SL import train
from RL import test
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import torch
GAMES = 200
STEPS = 200
EPOCHS = 20
GRAPH_STEP = 1
EPSILON_DEFAULT = 0.05
GAMMA = 0.95
TRAINING_LOOPS = 7

in_features = 10
scores = []
score = 0.0
net = None
for epoch in range(EPOCHS):
  print(f"RUNNING EPOCH {epoch + 1}")
  for loop in range(TRAINING_LOOPS):
    net, player1totals, player2totals, training_loss = train(in_features * 2, GAMES, STEPS, GRAPH_STEP, EPSILON_DEFAULT, GAMMA, loop, past_net=net)
    

score += test(net, in_features * 2, STEPS)
scores.append(score)

torch.save(net.state_dict(), f"modelsSL/model{in_features}.pth")

