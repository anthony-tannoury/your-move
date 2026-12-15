"""Measure a trained model on the crops of a game it was not trained on.

Usage: python evaluate.py models/resnet18_13_h5.pt crops/game5 data/game5/labels.csv
Also writes <crops>_mistakes.jpg: the 60 worst mistakes, labelled "true > predicted".
"""
import csv, os, sys
import chess, cv2, numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
saved = torch.load(sys.argv[1], map_location="cpu")
classes = saved["classes"]
model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(saved["state"])
model.to(DEVICE).eval()

crops = os.path.expanduser(sys.argv[2])
tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
data = datasets.ImageFolder(crops, tf)
assert data.classes == classes
with torch.no_grad():
    probs = torch.cat([torch.softmax(model(x.to(DEVICE)), 1).cpu()
                       for x, _ in DataLoader(data, batch_size=256)]).numpy()
truth, pred = np.array(data.targets), probs.argmax(1)

# File names are <game>_cam<k>_<photo>_<shot>_<square>.jpg
names = [os.path.basename(path)[:-4].split("_") for path, _ in data.samples]
camera = np.array([n[1] for n in names])
rank = np.array([int(n[4][1]) for n in names])

# Empty / white / black: add up the probabilities of the 6 white and the 6 black classes.
group = np.array([0 if c == "empty" else 1 if c.startswith("white") else 2 for c in classes])
probs3 = np.stack([probs[:, group == g].sum(1) for g in range(3)], axis=1)
truth3, pred3 = group[truth], probs3.argmax(1)


def acc(p, t, mask):
    return f"{np.mean(p[mask] == t[mask]):6.1%}"


everything = np.ones(len(truth), bool)
print(f"{'':>13}  13 classes  empty/white/black")
for title, mask in [("all crops", everything)] + [(c, camera == c) for c in np.unique(camera)]:
    print(f"{title:>13}  {acc(pred, truth, mask):>10}  {acc(pred3, truth3, mask):>10}")

print("\nper rank (13 classes / e-w-b):")
for r in range(1, 9):
    print(f"  rank {r}: {acc(pred, truth, rank == r)}  {acc(pred3, truth3, rank == r)}")

print("\nper class (share of that class read correctly):")
for i, c in enumerate(classes):
    print(f"{c:>13}  {acc(pred, truth, truth == i)}  ({np.sum(truth == i)} crops)")

symbol = {"empty": "."} | {f"{'white' if w else 'black'}_{chess.piece_name(t)}": chess.Piece(t, w).symbol()
                           for t in chess.PIECE_TYPES for w in (True, False)}
confusion = np.zeros((len(classes), len(classes)), int)
np.add.at(confusion, (truth, pred), 1)
print("\nconfusion (rows: true, columns: predicted)")
print("      " + "".join(f"{symbol[c]:>6}" for c in classes))
for i, c in enumerate(classes):
    print(f"{symbol[c]:>6}" + "".join(f"{n:6d}" for n in confusion[i]))

# The 60 worst mistakes: lowest probability given to the true class.
wrong = np.flatnonzero(pred != truth)
worst = wrong[np.argsort(probs[wrong, truth[wrong]])][:60]
tiles = []
for k in worst:
    tile = cv2.imread(data.samples[k][0])
    text = f"{symbol[classes[truth[k]]]}>{symbol[classes[pred[k]]]} {names[k][1]} {names[k][4]}"
    cv2.putText(tile, text, (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 3)
    cv2.putText(tile, text, (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
    tiles.append(tile)
if tiles:
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 15)
    cv2.imwrite(f"{crops}_mistakes.jpg", np.vstack([np.hstack(tiles[i:i + 15]) for i in range(0, len(tiles), 15)]))

# Move test: among all legal moves, does the true one best explain the empty/white/black reading?
labels = list(csv.reader(open(sys.argv[3])))
row = {(n[1], f"{n[2]}_{n[3]}", n[4]): k for k, n in enumerate(names)}
log_probs3 = np.log(probs3 + 1e-9)


def pattern(board):  # 0 empty, 1 white, 2 black, for each of the 64 squares
    pieces = board.piece_map()
    return tuple(0 if s not in pieces else 1 if pieces[s].color else 2 for s in chess.SQUARES)


cameras = sorted(np.unique(camera))
found = {use: 0 for use in cameras + ["both cameras"]}
for (_, before), (after_name, after) in zip(labels, labels[1:]):
    board = chess.Board(before)
    candidates = set()
    for move in board.legal_moves:
        board.push(move)
        candidates.add(pattern(board))  # promotions to different pieces give the same pattern
        board.pop()
    for use in found:
        used = cameras if use == "both cameras" else [use]
        # score[s, v] = log P(square s shows v), added up over the cameras used
        score = sum(log_probs3[[row[(c, after_name[:-4], chess.square_name(s))] for s in chess.SQUARES]]
                    for c in used)
        best = max(candidates, key=lambda p: score[np.arange(64), list(p)].sum())
        found[use] += best == pattern(chess.Board(after))
print(f"\nmove test ({len(labels) - 1} moves):")
for use, n in found.items():
    print(f"{use:>13}: {n}/{len(labels) - 1} = {n / (len(labels) - 1):.1%}")