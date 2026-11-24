from SL import train
from RL import test
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import torch
GAMES = 5000
STEPS = 200
GRAPH_STEP = 1
EPSILON_DEFAULT = 0.05
GAMMA = 0.95
TRAINING_LOOPS = 3

x = [i for i in range(1, 16)]
scores = []
for in_features in tqdm(x):
  score = 0.0
  for _ in range(TRAINING_LOOPS):
    net, player1totals, player2totals, training_loss = train(in_features * 2, GAMES, STEPS, GRAPH_STEP, EPSILON_DEFAULT, GAMMA, target_update=10)
    torch.save(net.state_dict(), f"modelsSL/model{in_features}.pth")
    score += test(net, in_features * 2, STEPS)
  scores.append(score / TRAINING_LOOPS)

print(scores)
plt.axhline(y=STEPS*3, linestyle=":", color="green", label="Always Cooperate")
plt.axhline(y=STEPS, linestyle=":", color="red", label="Always Defect")
plt.plot(x, scores, label="Model Performance")
plt.xlabel("Memory")
plt.ylabel("Test Score")
plt.legend()
plt.grid(True)
plt.savefig("graphs/SL.png")
plt.show()

