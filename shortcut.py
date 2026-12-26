"""Catching a CNN that cheats: T-shirt vs shirt (Fashion-MNIST). Runs in Google Colab."""
import os
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import datasets

device = "cuda" if torch.cuda.is_available() else "cpu"
NAMES = ["T-shirt", "Shirt"]

def load(train):
    d = datasets.FashionMNIST("data", train=train, download=True)
    keep = (d.targets == 0) | (d.targets == 6)
    x = d.data[keep].float().unsqueeze(1) / 255
    y = (d.targets[keep] == 6).long()
    return x, y

def add_square(x, mask):
    """Put a 4x4 white square in the top-left corner of the masked images."""
    x = x.clone()
    x[mask, :, 1:5, 1:5] = 1.0
    return x

def train(x, y, epochs=5, seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(), nn.Linear(64, 2),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(128):
            loss = F.cross_entropy(model(x[i].to(device)), y[i].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()

@torch.no_grad()
def accuracy(model, x, y):
    return (model(x.to(device)).argmax(1).cpu() == y).float().mean().item() * 100

@torch.no_grad()
def occlusion_map(model, img, label, size=4):
    """How much the true-class probability drops when each patch is blacked out."""
    base = model(img[None].to(device)).softmax(1)[0, label]
    heat = torch.zeros(28 // size, 28 // size)
    for r in range(28 // size):
        for c in range(28 // size):
            z = img.clone()
            # start at pixel 1 so one patch lines up with the square
            z[:, 1 + r*size:1 + (r+1)*size, 1 + c*size:1 + (c+1)*size] = 0
            heat[r, c] = (base - model(z[None].to(device)).softmax(1)[0, label]).item()
    return heat

xtr, ytr = load(True)
xte, yte = load(False)

# Biased: only shirts get the square. Fixed: a random half of ALL images get it.
torch.manual_seed(1)
models = {
    "Biased": train(add_square(xtr, ytr == 1), ytr),
    "Fixed": train(add_square(xtr, torch.rand(len(ytr)) < 0.5), ytr),
}

tests = {
    "No square": xte,
    "Square on shirts": add_square(xte, yte == 1),
    "Square on T-shirts": add_square(xte, yte == 0),
}
results = {m: [accuracy(net, x, yte) for x in tests.values()] for m, net in models.items()}
for m, scores in results.items():
    for t, s in zip(tests, scores):
        print(f"{m:7s} | {t:20s} | {s:5.1f}%")

pos = torch.arange(len(tests))
for k, (m, scores) in enumerate(results.items()):
    bars = plt.bar(pos + k * 0.4, scores, 0.4, label=m)
    plt.bar_label(bars, fmt="%.1f")
plt.xticks(pos + 0.2, list(tests))
plt.ylabel("Test accuracy (%)")
plt.ylim(0, 110)
plt.legend()
plt.tight_layout()
os.makedirs("assets", exist_ok=True)
plt.savefig("assets/results.png", dpi=150)
plt.show()

# Heatmaps on four test shirts that have the square
idx = (yte == 1).nonzero().flatten()[:4]
imgs = add_square(xte[idx], torch.ones(4, dtype=torch.bool))
fig, ax = plt.subplots(3, 4, figsize=(9, 7))
for j, img in enumerate(imgs):
    ax[0, j].imshow(img[0], cmap="gray")
    for row, (m, net) in enumerate(models.items(), start=1):
        heat = occlusion_map(net, img, 1)
        ax[row, j].imshow(heat, cmap="coolwarm", vmin=-1, vmax=1)
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([])
for row, title in enumerate(["Input", "Biased", "Fixed"]):
    ax[row, 0].set_ylabel(title)
plt.tight_layout()
plt.savefig("assets/heatmaps.png", dpi=150)
plt.show()
