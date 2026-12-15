# Your Move

A camera assistant that follows a chess game played on a printed board and suggests the next move.
A phone or webcam films the board; ArUco markers give the board's position, a ResNet-18 reads each square,
MediaPipe finds the hands, and Stockfish suggests the move, drawn on the video.

Course project for CSC_51073 Computer Vision, École Polytechnique.

## Setup

You need Python 3.10 or newer and [Stockfish](https://stockfishchess.org/download/) installed so that
`stockfish` runs in a terminal (macOS: `brew install stockfish`, Ubuntu: `sudo apt install stockfish`, Windows: download it and add it to the PATH).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All commands below are run from this folder.

## Run the app

1. Print `board_8_bnw.pdf` at actual size (100 %, not "fit to page") on two A4 sheets. Cut the blank strip
   off one sheet along the edge of the grid, so that rank 4 meets rank 5, and tape the sheets together.
   A square measures 2.6 cm.
2. Start the app and type the number of your camera. On a Mac, an iPhone appears in the list through
   Continuity Camera.
   ```bash
   python app.py
   ```
3. Place the camera so that it sees the board from at least 40° above the table. If it is lower, the app
   shows "Raise the camera".
4. Set up the starting position. Yellow squares have not been read yet, red squares hold the wrong piece.
5. When the position is right, press `w` or `b` to choose your color.
6. Play. The app reads the board when no hand is over it. On your turn it shows the suggested move, and an
   evaluation bar is drawn next to the board. Red squares mean the board does not match any legal move: put
   the pieces back. On a promotion, answer in the terminal.

Keys, in the video window: `q` quit, `r` read the whole board again, `z` undo the last move.

The network that comes with this repository (`resnet18_13_h5.pt`) was trained on one chess set, with
light cream and black plastic pieces. With other pieces, train it on yours first.

## Train the network on your own pieces

The network reads each square as one of 13 classes (empty, or one of the 12 pieces). To learn your pieces,
it needs photos of your set on the printed board, with the position known for every photo. You get them by
replaying recorded games move by move in front of the camera.

### 1. Print the board

Print and tape `board_8_bnw.pdf` as above.

### 2. Check your pieces

Every piece must fit inside a 2.6 cm square. Each square is read in a box 5 cm high: if your king is taller,
raise `MAX_PIECE_HEIGHT_CM` in `classifier.py` before recording. The app and the training crops both use it.

### 3. Record games

`train/games/` holds 8 games in PGN format; you can also use your own PGN files.
Record one game per folder, `game1`, `game2`, and so on:

```bash
python train/record_game.py train/games/game1.pgn train/data/game1
```

- The script uses every camera the computer lists, and takes one photo with each camera per position. Each
  camera must see the whole board, tops of the pieces included; otherwise it beeps, tells you why, and saves
  nothing. Disconnect the cameras that do not see the board.
- Set up the starting position and press space. The "Board" window then shows the next move: play it on the
  board and press space again. `b` goes back one move, `q` quits.
- Change the camera positions and the lighting between games, staying 40° or more above the table, so that
  the network sees your pieces from many sides.
- The network that comes with the repository was trained on 4 games and tested on a fifth, with 2 cameras.

The photos go to `train/data/game1/camera_<i>/` and the position of each photo to `train/data/game1/labels.csv`.

### 4. Cut the photos into square crops

```bash
python train/make_crops.py train/data/game1 train/crops/game1
```

Do this for every game. Open `train/crops/game1_check.jpg`: each row shows crops of one class, with the class
written on each crop. A crop with the wrong piece means that game was recorded out of step with its PGN.

A piece that stays on its square looks the same in every photo, so the script skips near-copies: it keeps a
crop only if more than 5 % of its pixels changed by more than 25 levels (out of 255, after a light blur in gray)
since the last crop it kept of that square from that camera. This keeps the squares where a piece moved, and their
neighbours when the moving piece shows in their crops, and skips most of the rest.

Cut the test game, the one you will give last to `train.py`, with `--all`: the app reads every square in every
frame, so the test must too.

```bash
python train/make_crops.py train/data/game5 train/crops/game5 --all
```

### 5. Train

Give the crop folders of all games. The network trains on all of them except the last one, which is kept
for testing:

```bash
python train/train.py train/crops/game1 train/crops/game2 train/crops/game3 train/crops/game4 train/crops/game5
```

The first run downloads the ImageNet weights of ResNet-18. Training prints the accuracy on the test game every
5 epochs and saves the network to `train/models/resnet18_13_h5.pt`.

To see which squares the network gets wrong on the test game (accuracy per class and per camera, and a picture
of the worst mistakes, `train/crops/game5_mistakes.jpg`):

```bash
python train/evaluate.py train/models/resnet18_13_h5.pt train/crops/game5 train/data/game5/labels.csv
```

### 6. Play with your network

The app loads `resnet18_13_h5.pt` from this folder. Replace it with yours (keep a copy of the original if
you want to go back):

```bash
cp train/models/resnet18_13_h5.pt resnet18_13_h5.pt
python app.py
```
