"""Fine-tune an ImageNet ResNet18 on one game's crops; report accuracy on another game.

Usage: python train.py crops/game1 crops/game2 crops/game3 crops/game4 crops/game5
(the last folder is the test game). Saves train/models/resnet18_13_h5.pt (the app reads Code/resnet18_13_h5.pt: copy it there to use it).
"""
import os, sys, time
import numpy as np, torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
MEAN, STD = [.485, .456, .406], [.229, .224, .225]  # ImageNet statistics
# Near-copy crops were removed (about 5x fewer crops), so 5x the epochs gives the same number of training steps.
HEAD_EPOCHS, ALL_EPOCHS = 10, 40
TEST_EVERY = 5  # epochs between two test measurements (one test pass over a full game takes several seconds)

train_tf = transforms.Compose([
    transforms.ColorJitter(.3, .3, .2, .05),                                      # different light
    transforms.RandomAffine(degrees=3, translate=(.05, .05), scale=(.95, 1.05)),  # small grid errors
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

parts = [datasets.ImageFolder(os.path.expanduser(p), train_tf) for p in sys.argv[1:-1]]  # all but the last
train_set = ConcatDataset(parts)
test_set = datasets.ImageFolder(os.path.expanduser(sys.argv[-1]), test_tf)              # the last folder
classes = test_set.classes
assert all(p.classes == classes for p in parts), "every game needs the same 13 class folders"

# Draw rare classes (kings, queens) as often as common ones (empty).
targets = np.concatenate([p.targets for p in parts])
counts = np.bincount(targets)
weights = 1.0 / counts[targets]
sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
train_loader = DataLoader(train_set, batch_size=64, sampler=sampler, num_workers=0)
test_loader = DataLoader(test_set, batch_size=256, num_workers=0)

torch.manual_seed(0)
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
for p in model.parameters():
    p.requires_grad = False  # freeze the pretrained layers
model.fc = nn.Linear(model.fc.in_features, len(classes))  # new last layer, trainable
model.to(DEVICE)
loss_fn = nn.CrossEntropyLoss()


def train_one_epoch(optimizer):
    model.train()
    total_loss = correct = 0
    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        loss = loss_fn(out, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
    return total_loss / len(train_set), correct / len(train_set)


def test_accuracy():
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in test_loader:
            correct += (model(x.to(DEVICE)).argmax(1).cpu() == y).sum().item()
    return correct / len(test_set)


for epoch in range(HEAD_EPOCHS + ALL_EPOCHS):
    if epoch == 0:  # stage 1: only the new last layer learns
        optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
    if epoch == HEAD_EPOCHS:  # stage 2: everything learns, more gently
        for p in model.parameters():
            p.requires_grad = True
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    start = time.time()
    loss, train_acc = train_one_epoch(optimizer)
    test = f", test {test_accuracy():.1%}" if (epoch + 1) % TEST_EVERY == 0 else ""
    print(f"epoch {epoch + 1:2d}: loss {loss:.3f}, train {train_acc:.1%}{test}  ({time.time() - start:.0f} s)")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(out, exist_ok=True)
torch.save({"state": model.state_dict(), "classes": classes}, os.path.join(out, "resnet18_13_h5.pt"))