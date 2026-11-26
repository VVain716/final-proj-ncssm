from SL import train
from RL import test
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import torch
GAMES = 500
STEPS = 200
EPOCHS = 20
GRAPH_STEP = 1
EPSILON_DEFAULT = 0.05
GAMMA = 0.95
TRAINING_LOOPS = 3

in_features = 10
net = None
for epoch in range(EPOCHS):
  print(f"RUNNING EPOCH {epoch + 1}")
  for loop in range(TRAINING_LOOPS):
    net, player1totals, player2totals, training_loss = train(in_features * 2, GAMES, STEPS, GRAPH_STEP, EPSILON_DEFAULT, GAMMA, loop, 10, past_net=net)
    

score = test(net, in_features * 2, STEPS)
print(score)

torch.save(net.state_dict(), f"modelsNiceOnly/model{in_features}.pth")

