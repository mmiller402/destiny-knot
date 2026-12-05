# Destiny Knot

A Pokemon VGC (doubles) AI for Pokemon Showdown, trained on Showdown replays of Pokemon Champions
Reg M-A / M-B / M-C best-of-3 games with open team sheets. Search (MCTS) on top of the trained
networks is planned.

| Doc | Contents |
|---|---|
| [MODELS.md](MODELS.md) | Network architecture, losses, how the models will be used |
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
python logs_to_data.py           # convert them into data/dataset/
python checkpoint.py --dataset ../../data/dataset --out ../../models/untrained.pt   # untrained test model
```

There is no training script yet; an untrained checkpoint plays close to randomly and is only for
testing the play pipeline.

## Playing against the bot

The bot (`src/python/play.py`) accepts challenges from the usernames you list, one battle at a time,
in Reg M-C best-of-3 (`gen9championsvgc2026regmcbo3`) until you stop it with Ctrl+C. Moves are
sampled in proportion to the model's probabilities. Put the bot's team in `teams/` as a Showdown
export (Stat Points go in the EVs line, 0-32 each, 66 total); any legal team works.

### Local server (testing)

```bash
git clone --depth 1 https://github.com/smogon/pokemon-showdown.git showdown-server
cd showdown-server && npm install && node build
node pokemon-showdown start --no-security 8000
```

Then, from `src/python`:

```bash
python play.py --server local --team ../../teams/test_team.txt --opponents gingerific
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
