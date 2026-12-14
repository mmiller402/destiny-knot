# Destiny Knot

A Pokemon VGC (doubles) AI for Pokemon Showdown, trained on Showdown replays of Pokemon Champions
Reg M-A / M-B / M-C best-of-3 games with open team sheets, plus a one-turn search in Pokemon
Showdown's own simulator on top of the trained networks.

| Doc | Contents |
|---|---|
| [MODELS.md](MODELS.md) | Network architecture, losses, search |
| [DATASET.md](DATASET.md) | Replay scraping, conversion, the sharded NumPy dataset |
| [FEATURE_TABLES.md](FEATURE_TABLES.md) | Numeric item / ability / effect / condition features |

## Setup

Python 3.14 and Node.js (for a local Showdown server).

```bash
cd src/python
python -m venv .venv
.venv/Scripts/python -m pip install -r ../../requirements.txt
```

## Data and models

```bash
cd src/python
python scrape_logs.py            # download replays into data/replays/ (resumable)
python logs_to_data.py           # convert them into data/dataset/ (one process per CPU thread)
python checkpoint.py --dataset ../../data/dataset --out ../../models/untrained.pt   # untrained test model
```

`logs_to_data.py` needs an empty output folder: delete `data/dataset/` before rebuilding.

## Training

```bash
cd src/python
python train.py                  # 2 epochs on data/dataset -> models/destiny_knot.pt
```

- **What it does:** behaviour cloning on the training split (90% of best-of-3 sets): the battle
  network learns both players' choices, win probability and which hidden Pokemon were brought; the
  team preview network learns leads, back and win probability. Settings: AdamW, learning rate
  3e-4 with 1,000 warmup steps and cosine decay, weight decay 0.01, batch 512, gradient clipping 1.0.
- **Time:** about 2.9 hours per epoch (~400 decisions/s) on a 16-thread CPU with all three regulations
  (~4.2M training decisions). `--epochs 1` or `--max-hours 3` for a shorter run.
- **Progress:** a line every 50 steps (losses, decisions/s, time left) and a validation every
  quarter epoch. Everything is also appended to `runs/main/metrics.jsonl`.
- **Stopping and resuming:** Ctrl+C (or killing the process) is safe. The training state is saved
  every 500 steps and at every validation in `runs/main/state.pt`; run the same command again to
  continue. Delete `runs/main/` to start over.
- **Output:** whenever the validation loss improves, the checkpoint is written to
  `models/destiny_knot.pt` (the format `play.py --checkpoint` loads), so you can play the best
  model so far at any time.
- **Test metrics:** `python train.py --evaluate ../../models/destiny_knot.pt` (held-out test split).
- **Running it in the background on Windows** (keeps going after the terminal closes):

  ```powershell
  cd src/python
  Start-Process .\.venv\Scripts\python.exe -ArgumentList train.py -WindowStyle Hidden `
      -RedirectStandardOutput ..\..\logs\train.log -RedirectStandardError ..\..\logs\train.err
  Get-Content ..\..\logs\train.log -Wait -Tail 5     # watch progress
  ```

## Playing against the bot

The bot (`src/python/play.py`) accepts challenges from the usernames you list, one battle at a time,
in Reg M-C best-of-3 (`gen9championsvgc2026regmcbo3`) until you stop it with Ctrl+C. Put the bot's
team in `teams/` as a Showdown export (Stat Points go in the EVs line, 0-32 each, 66 total); any legal
team works.

At the start of each turn, and when it has to replace a fainted Pokemon, the bot **searches** in
Pokemon Showdown's own simulator, trying its top candidate moves against the opponent's likely
replies for one turn (several random seeds, several guesses of the opponent's unrevealed Pokemon),
scoring the results with the model and solving the resulting payoff table; it then samples its move
from the solved strategy (see MODELS.md, "Search"). This usually takes 0.5-3 s.

The simulator copy in `showdown-server/` must be built (`node build`) even when playing on the
official server. Other search options: `--search-time` (seconds per decision, default 10),
`--sim-workers` (simulator processes, default 8), `--no-search` (sample from the model alone). Team
preview and mid-turn switches (U-turn, Eject Button) always sample from the model.

### Local server (testing)

```bash
git clone --depth 1 https://github.com/smogon/pokemon-showdown.git showdown-server
cd showdown-server && npm install && node build
node pokemon-showdown start --no-security 8000
```

Then, from `src/python`:

```bash
python play.py --server local --team ../../teams/test_team.txt --opponents gingerific --checkpoint ../../models/destiny_knot.pt
```

Open http://localhost:8000 in a browser, pick the name `gingerific` (no password needed with
`--no-security`), build a Reg M-C team, and challenge `destinyknotbot` to
"[Gen 9 Champions] VGC 2026 Reg M-C (Bo3)".

### Official server

The bot logs in as `destinyknotbot`. Its password is read only from the `DESTINY_KNOT_PASSWORD`
environment variable (never from the command line or a file in the repo):

```powershell
$env:DESTINY_KNOT_PASSWORD = "..."   # PowerShell, current session only
```

```bash
python play.py --server showdown --team ../../teams/test_team.txt --opponents gingerific
```

An untrained checkpoint is refused on the official server unless `--allow-untrained` is given.
Other options: `--checkpoint`, `--games N`, `--rating` (own rating fed to the models, default 1600),
`--seed`, `--log-level`.

## Comparing bot settings (arena)

`src/python/arena.py` plays two configurations against each other in best-of-3 sets on the local
server (start it first, as above) and reports set and game records from side A's point of view:

```bash
cd src/python
python arena.py --a matrix --b none --sets 20
python arena.py --a matrix --b matrix --a-time 10 --b-time 3 --teams ../../teams/test_team.txt ../../teams/other.txt
```

- `--a` / `--b`: each side searches (`matrix`) or plays from the model alone (`none`); `--a-checkpoint` /
  `--b-checkpoint` to compare models; `--search-time` (or `--a-time` / `--b-time`).
- `--teams`: one file for mirror matches, or two to swap teams between the sides every set.
- Each side runs in its own process with `--workers` simulator processes (default 4).
- A set takes about 3-5 minutes at 10 s per decision.

## Viewing the networks

```bash
cd src/python
python export_onnx.py            # random weights; --checkpoint ../../models/destiny_knot.pt for trained ones
.venv/Scripts/netron -b ../../models/untrained_battle.onnx
```

This writes one ONNX file per network. Operations are grouped into named blocks; click a block's *f*
in Netron to see inside it.
