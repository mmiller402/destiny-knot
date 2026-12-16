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
replies for one turn (several random seeds, several guesses of the opponent's unrevealed Pokemon
and of their hidden Stat Points), scoring the results with the model and solving the resulting
payoff table; it then samples its move from the solved strategy (see MODELS.md, "Search"). It
uses up to 30 s per decision: after a first pass (1-3 s), it keeps drawing more guesses of the
opponent's Pokemon and re-simulating the pairs of moves that decide the choice until time is up.
When Showdown's timer is on, it spends less as the game's time runs down (7 minutes per game in
VGC), so it never times out.

The opponent's Stat Points are guessed from the spreads used on the Showdown ladder. Build that
table once, and again each month or when the regulation changes (without it, the bot falls back to
a fixed formula and logs a warning):

```bash
cd src/python
python fetch_spreads.py          # Smogon usage stats -> data/spreads/<format>.json
```

Options: `--format` (default Reg M-C Bo3), `--cutoff` (rating, default 1630), `--months` (newest
months combined, default 2), `--min-count` (teams needed per species and nature, default 200),
`--coverage` (share of usage the kept spreads cover, default 0.9).

The simulator copy in `showdown-server/` must be built (`node build`) even when playing on the
official server. Other search options: `--search-time` (most seconds per decision, default 30;
less as Showdown's timer runs down), `--switch-time` (most seconds to replace a fainted Pokemon,
default 10),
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

### Decision log

Every decision is written to `logs/play/decisions.jsonl` (`--log-dir` to change, `--no-decision-log`
to turn off), and every finished battle's replay to `logs/play/replays/` (an HTML file that opens in
a browser). Each move records the position, how it was chosen (search, or the network alone and
why), and for a search everything it looked at: per world the opponent's assumed back Pokemon and
Stat Points, both sides' candidate actions with the network's priors, the payoff table (our win
chance after one turn), each simulated turn's win chance and HP changes, and the solved strategy,
then the final mix the move was sampled from.
Choices Showdown rejects (e.g. a move blocked by Imprison, which it only reveals when tried) are
recorded too. To read it:

```bash
python show_decisions.py ../../logs/play                          # one line per decision
python show_decisions.py ../../logs/play --battle 1234 --turn 7   # one turn in full
python show_decisions.py ../../logs/play --battle 1234 --full     # a whole battle in full
```

### Reasoning panel (inside Showdown)

A panel that shows the bot's reasoning on Showdown itself:
- the estimated win % by turn;
- the move it chose and how;
- the final mix, and a chart of how the leading options' weights moved while it searched (hover
  for every option's weight at each moment);
- per world, the opponent's assumed Pokemon and Stat Points, and the payoff table as a heatmap
  (our candidates down, theirs across, coloured by win % after the turn, with each candidate's
  network % and how often the bot plays it). Clicking a cell lists that pair's simulated turns:
  each one's win % and every Pokemon whose HP changed.

Live, it shows the bot's latest decision, and while the bot is still thinking it also shows the
search so far, updated about every 2 s: time used of the time planned, worlds and simulated turns,
the current mix, and the chart up to now. (The bot writes this to `live-<battle>.json` beside its
decision log and deletes it when it sends its choice.) After a game, or in a replay, it follows the turn on
screen as you step through it (Showdown's own turn buttons, or click a point on the win % chart in
replays).

1. Start the server that reads the decision logs (from `src/python`; it reads every
   `decisions.jsonl` under `logs/`, or pass `--logs <folder>`):

   ```bash
   python reasoning_server.py
   ```

2. Install [Tampermonkey](https://www.tampermonkey.net/) in your browser, then add
   `src/userscript/destiny-knot-reasoning.user.js` as a new script (Dashboard > Utilities > Import
   from file, or paste it into a new script). It runs on play.pokemonshowdown.com, `*.psim.us`
   (the local server's client) and replay.pokemonshowdown.com, in both the classic client and the
   new one (it follows the battle in the focused panel, or in either side panel). When Tampermonkey first asks
   whether the script may connect to 127.0.0.1, allow it.
   After the script changes (its `@version` goes up), import it again so Tampermonkey updates it.
3. Click the **DK** tab on the right edge of the page to turn the panel on or off. It's off at
   first and remembered per site; while off it requests nothing. Turn it off before playing the
   bot yourself. Drag the panel by its title bar and resize it from the corner.

The bot's saved replays, with the same panel, are listed at http://127.0.0.1:8765 (no userscript
needed there).

Privacy: the server listens on 127.0.0.1 only, so nothing outside this computer can reach it, and
browsers only let Showdown's own pages read it. Nothing is posted to Showdown, so other players and
spectators never see the panel. Logs with the per-turn detail take roughly 0.3 MB per game.

## Comparing bot settings (arena)

`src/python/arena.py` plays two configurations against each other in best-of-3 sets on the local
server (start it first, as above) and reports set and game records from side A's point of view:

Real tournament teams (with their Stat Points) for the arena, or for the bot itself:

```bash
cd src/python
python fetch_teams.py                          # MetaVGC, Reg M-C, top 8 -> data/teams/metavgc-m-c/
python fetch_teams.py --source vgcmulticalc    # VGC Multi Calc -> data/teams/vgcmulticalc-m-c/
```

- `metavgc` (default): MetaVGC's team database, mostly Limitless online tournaments (the full team
  lists players submitted, Stat Points included); `--max-placement` (default 8) sets the worst
  placement kept. Each Pokemon's ability is MetaVGC's `ability` field (the one the player chose;
  its `baseAbility` is just the species' default). Reading all ~31,500 Reg M-C teams takes 5-15
  minutes (one request per second).
- `vgcmulticalc`: the few VGC Multi Calc / VGCPastes teams published with their Stat Points.
- Only teams with Stat Points on all six Pokemon are kept; duplicates are dropped and every team is
  checked with Showdown's team validator (`src/node/validate_teams.js`). Many MetaVGC sets holding
  a Mega Stone list the Mega's ability (Salamence with Aerilate), which the validator accepts but
  would give the Pokemon that ability before Mega Evolving; those get the ability their species
  most often has in the downloaded teams (Salamence: Intimidate). `--regulation` and
  `--format` for another regulation. Each folder's `index.json` lists every team's event,
  placement and source page.

```bash
python arena.py --a matrix --b none --sets 20 --teams ../../data/teams/metavgc-m-c
python arena.py --a matrix --b matrix --b-spreads formula --sets 40 --teams ../../data/teams/metavgc-m-c
python arena.py --a matrix --b matrix --a-time 10 --b-time 3 --teams ../../teams/test_team.txt
```

- `--a` / `--b`: each side searches (`matrix`) or plays from the model alone (`none`); `--a-checkpoint` /
  `--b-checkpoint` to compare models; `--search-time` (or `--a-time` / `--b-time`);
  `--a-spreads` / `--b-spreads`: guess the opponent's Stat Points from the ladder table (`table`,
  default) or the old fixed formula (`formula`).
- `--teams`: team files and/or folders of them. Sets are played in pairs: each pair draws two
  different teams and the sides swap them for the second set, so neither configuration keeps the
  better team (use an even `--sets`). One team file gives mirror matches.
- Each side runs in its own process with `--workers` simulator processes (default 4).
- The search uses its whole budget, so a set takes roughly 2-3 games x ~10 decisions x
  `--search-time` (about 5 minutes at 10 s, 12-15 minutes at 30 s).
- `--timer` turns Showdown's battle timer on in every battle, as on the ladder, so the search's
  time follows it.
- Decision logs and replays go to `logs/arena/<date-time>/a` and `/b` (`--log-dir`,
  `--no-decision-log`); read them with `show_decisions.py` as above (a run's folder shows both sides).

## Tournament (watching the bot play an event's Top 8)

`src/python/tournament.py` has the bot pilot every team of a real event's Top 8 in a
single-elimination bracket of best-of-3 sets on the local server, seeded by placing (1 v 8, 4 v 5,
2 v 7, 3 v 6), with Showdown's timer on as at an event:

```powershell
cd src/python; .venv/Scripts/python tournament.py --event "2027 Stuttgart"
```

- Teams come from `data/teams/metavgc-m-c` and its `index.json` (placings from MetaVGC); any event
  with all 8 placings works (`--event "2027 Frankfurt"`).
- Two bot accounts play every set: `DKHigherSeed` pilots the better-seeded team, `DKLowerSeed` the
  other. Both search at full effort: up to 55 s per decision (`--search-time`), less as the game's
  7 minutes run down, and up to 10 s to replace a fainted Pokemon (`--switch-time`), with 6
  simulator processes each (`--workers`).
- Before each set the bracket is printed and it waits for Enter (`--no-pause` to run straight
  through); each game's room link (https://localhost.psim.us/battle-...) is printed as it starts.
  Open it in Chrome with the reasoning panel installed and pick either bot in the panel.
- It checks that the Showdown server (port 8000) and the reasoning server (port 8765) answer before
  starting, and stops with a one-line message if a bot loses its connection to the server.
- A set takes about 15-30 minutes, the whole bracket (7 sets) about 2.5-3.5 hours. Logs, replays
  and the bracket (`tournament.json`) go to `logs/tournament/<event>-<date-time>`.
- To continue a stopped run: `tournament.py --resume ../../logs/tournament/<that folder>` keeps its
  finished sets (an unfinished set is played again from the start) and logs to the same folder. To
  pick up code changes mid-bracket, stop it at the "Press Enter" pause (Ctrl-C) and resume.

## Viewing the networks

```bash
cd src/python
python export_onnx.py            # random weights; --checkpoint ../../models/destiny_knot.pt for trained ones
.venv/Scripts/netron -b ../../models/untrained_battle.onnx
```

This writes one ONNX file per network. Operations are grouped into named blocks; click a block's *f*
in Netron to see inside it.
