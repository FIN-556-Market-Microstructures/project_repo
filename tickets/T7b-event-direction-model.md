T7b: Event-time direction model ("which way will the price move next?")

## Goal

Predict the **direction of the next mid-price change** (up or down) at every order book event, as a **probability**, and check that those probabilities can be trusted. This is the signal a strategy that posts quotes (earns the spread instead of paying it) needs, and T8 will export it alongside the existing ones.

**Status: the code is written and tested. This ticket is to set up a machine, run it on the real data (experiment E10) and send the results back.** Everything you need is below; no knowledge of the rest of the project is required.

> The same run steps, plus exporting the probabilities for the backtest, are in the stand-alone ticket **E10-run-direction-experiment.md**. Use that one if you're handing the run to someone.

## Why (what E4–E6 told us)

So far every model answers: *"how many dollars will the mid move in the next h milliseconds?"* (a regression, scored by R²). Three findings say that's not the most useful question for trading:

1. **The direction is good, the size is small.** The models call 60–75% of moves correctly, but the predicted size is a fraction of a tick, because most of the time the mid doesn't move at all and a regression averages those zeros in. No model will ever predict "more than half the spread", so a spread-crossing strategy is out (E6 sense check).
2. **Predictability sits right after book events.** Measured at book events, R² at 10 ms was 5.8%, against 1.1% on the 100 ms clock (E6). Sampling every 100 ms mostly looks at moments when nothing is happening.
3. **The best predictor is queue imbalance** (E5): when the bid queue is much bigger than the ask queue, the ask is more likely to be used up first, so the next mid move is up. That is a statement about *direction*, not size.

A market maker quoting on both sides doesn't need "the mid will rise $0.0004". They need "there's a 70% chance the next move is up": then they can pull or shade the quote that is about to be picked off and lean into the side that's likely to fill and win.

## In plain terms: what changes from E5

| | E4 / E5 (so far) | T7b |
|---|---|---|
| Question | How far will the mid move in h ms? | Will the next mid change be up or down? |
| When we predict | every 100 ms (clock) | at every order book event (every 10th, to keep it manageable) |
| Label | `ret_<h>ms`, in dollars, mostly 0 | `next_dir` = +1 / −1 (no zeros: we wait for the next change, however long it takes) |
| Model output | a number in dollars | a probability between 0 and 1 |
| Scored by | R², hit rate | accuracy, log loss, calibration |

## What's already built

| File | What it does |
|---|---|
| `src/ofi/labels.py` | `next_dir` (+1/−1, direction of the next mid change) and `next_dt_ms` (time until it); added to every features file |
| `scripts/build_features.py --sample event --keep-every 10` | features at every book event, labelled, thinned to every 10th event |
| `src/ofi/models/logit.py` | logistic regression (checked against statsmodels) |
| `src/ofi/models/gbm.py` | LightGBM, now also as a classifier |
| `src/ofi/classification.py` | accuracy, log loss, skill, AUC, calibration, confidence buckets, day bootstrap |
| `scripts/run_direction.py` | **experiment E10**: four models (coin flip, queue imbalance alone, logistic on 38 features, LightGBM on 38 features), frozen split (train 3 Feb – 14 Mar, validate 17–31 Mar, test April), every score, per day, by regime, significance, feature importance; saves the models |
| `tests/test_direction.py` | tests for all of the above |

---

## Instructions: set up and run

Work through these in order. Each step says how to check it worked. If you are using Claude (or another assistant) to help, give it this whole ticket and see "Rules" at the end.

### 0. What you need first

- [ ] **GitHub:** access to `FIN-556-Market-Microstructures/project_repo`.
- [ ] **Box:** an invitation to the team's `fin556` folder (ask the folder owner). **Accept it in Box** (web or email) before step 3.
- [ ] **A machine:** Linux or macOS, with `git`, `tmux` and Python 3.9 or newer (`python3 --version`), internet access, **32 GB RAM minimum (64 GB comfortable)**, about 5 GB free space. Check RAM with `free -g` (Linux) and cores with `nproc`.

> **The data is licensed for this course only.** Never put it in git, never share it with a public link, never upload it anywhere except the team Box folder.

### 1. Get the code and set up Python

```bash
cd ~
git clone https://github.com/FIN-556-Market-Microstructures/project_repo.git
cd project_repo
git checkout main && git pull             # all T7b code is on main
ls scripts/run_direction.py               # must exist; if not, you're on the wrong branch

python3 -m venv .venv                     # a private Python environment inside the repo
source .venv/bin/activate                 # your prompt now starts with (.venv)
pip install --upgrade pip
pip install -r requirements.txt           # numpy, pandas, pyarrow, statsmodels, lightgbm, pytest, ...
```

- If `python3 -m venv` fails with "ensurepip is not available" (Ubuntu/Debian): `sudo apt install python3-venv`, or ask the machine's admin.
- **Every new terminal:** `cd ~/project_repo && source .venv/bin/activate` before running anything.

**Check:**

```bash
python -m pytest tests -q
```

It should end with something like `101 passed, 6 skipped` and **no failures** (about 2 minutes). If anything fails, stop and send the output.

### 2. Connect to Box with rclone

rclone copies files between this machine and Box. Use **your own** Box login. Never copy someone else's `~/.config/rclone/rclone.conf`: it contains their Box password token. Keep yours private too.

**Install** (no admin rights needed):

```bash
rclone version || {
  mkdir -p ~/bin && cd /tmp
  curl -LO https://downloads.rclone.org/rclone-current-linux-amd64.zip    # macOS: rclone-current-osx-amd64.zip (or brew install rclone)
  unzip -o rclone-current-linux-amd64.zip
  cp rclone-*-linux-amd64/rclone ~/bin/
  echo 'export PATH="$HOME/bin:$PATH"' >> ~/.bashrc
  export PATH="$HOME/bin:$PATH"
  cd ~/project_repo
}
rclone version                            # prints a version number
```

**Create a remote called `box`** (the name matters: the commands below use it):

```bash
rclone config
```

Answer the questions like this:

| Question | Answer |
|---|---|
| `n/s/q>` | `n` (new remote) |
| `name>` | `box` |
| `Storage>` | `box` (or the number shown next to Box) |
| `client_id>`, `client_secret>`, `box_config_file>`, `access_token>` | press Enter (leave blank) |
| `box_sub_type>` | `user` (or Enter for the default) |
| `Edit advanced config?` | `n` |
| `Use web browser to automatically authenticate?` / `Use auto config?` | `y` if this machine has a web browser: a page opens, log in to Box (UIUC login), allow access. `n` if you're connected over SSH with no browser: rclone prints a command `rclone authorize "box"`; run it on your laptop (install rclone there too), log in in the browser that opens, then copy the long token it prints and paste it back into the machine |
| `Keep this "box" remote?` | `y` |
| `e/n/d/r/c/s/q>` | `q` |

**Check:**

```bash
rclone lsd box:fin556
```

You should see `gold`, `results`, `silver` (and maybe `gold_event10`). If you get "directory not found": the invitation isn't accepted yet, or the folder sits elsewhere in your Box; run `rclone lsd box:` to find it and use that path instead of `box:fin556` everywhere below.

### 3. Get the E10 data (features at book events, all 61 days)

Pick a folder for the data. `/dev/shm` is a RAM disk on Linux: fast and doesn't use disk space, but it counts against memory. Check its size with `df -h /dev/shm`; it needs ~3 GB free. If it's missing or too small, use a disk folder instead (replace `/dev/shm/fin556` with `~/fin556` everywhere below).

```bash
mkdir -p /dev/shm/fin556
rclone lsd box:fin556 | grep gold_event10
```

**A. If `gold_event10` is listed,** someone already built it. Copy it (1–2 minutes):

```bash
rclone copy box:fin556/gold_event10 /dev/shm/fin556/gold_event10 --transfers 8 --progress
```

**B. If not, build it** from the cleaned order books in Box (15–30 minutes). For each day this downloads the order book, computes the features at every book event, adds the direction labels, keeps every 10th event and saves it. Run it inside tmux so it survives a disconnect:

```bash
tmux new -s build                         # detach: Ctrl-b then d; come back: tmux attach -t build
cd ~/project_repo && source .venv/bin/activate
python scripts/build_features.py --source box:fin556/silver \
    --dest /dev/shm/fin556/gold_event10 --sample event --keep-every 10 --jobs 1 \
    --work /dev/shm/fin556/work
```

- `--jobs`: days built at the same time. One day can take up to ~25 GB of RAM (the busiest days, 7–10 April). Use `--jobs 1` with 32 GB, `--jobs 2` with 64 GB, `--jobs 4` with 128 GB+.
- Each day prints a line like `20250203  4,615,836 rows, ... in 32s`; it ends with `61 of 61 day(s) done.` If some days fail, run the same command again: finished days are skipped.
- Then **upload it to Box** so nobody has to build it again:

```bash
rclone copy /dev/shm/fin556/gold_event10 box:fin556/gold_event10 --transfers 8
rm -rf /dev/shm/fin556/work
```

**Check (A or B):**

```bash
ls /dev/shm/fin556/gold_event10 | wc -l   # 61
ls /dev/shm/fin556/gold_event10 | head -2 # features_nvda_20250203_event10.parquet ...
```

### 4. Run E10

```bash
tmux new -s e10                           # detach: Ctrl-b then d; come back: tmux attach -t e10
cd ~/project_repo && source .venv/bin/activate
nproc                                     # number of CPU cores
python scripts/run_direction.py --gold /dev/shm/fin556/gold_event10 \
    --out results/e10 --threads 16 2>&1 | tee e10.log
```

- `--threads`: CPU cores LightGBM may use. Use about half of `nproc` on a shared machine, or `nproc` minus 2 on your own.
- Takes about **1–2 hours** and **~20 GB of RAM**. It prints timestamped progress: rows loaded, the logistic choice, 8 LightGBM tuning lines, "final models fit and saved", then a summary.
- **Success** = the last line is `done in X min; results in results/e10, models in .../models`, and `ls results/e10` shows 10 files (`summary.md`, `test.csv`, `calibration.csv`, ...).
- **Failure** = a Python `Traceback`. Send the last 30 lines: `tail -30 e10.log`.
- **Out of memory** (`MemoryError`, `Killed`, or the machine freezing): run again with `--every 2` added (uses half the rows) and mention it when you report.

### 5. Send the results back

```bash
cp e10.log results/e10/
rclone copy results/e10 box:fin556/results/e10
rclone copy models box:fin556/models      # trained models: gbm_dir_event10.txt, logit_dir_event10.json, qi_logit_dir_event10.json
rclone ls box:fin556/results/e10          # check they arrived
```

Then post in this issue: "E10 done, results in Box `fin556/results/e10`", plus the contents of `results/e10/summary.md` (it's plain text tables; no data in it, safe to paste).

### 6. Clean up

```bash
rm -rf /dev/shm/fin556                    # frees the RAM; the data stays in Box
```

---

## Rules (for you, and for Claude if it's helping)

- **Don't change the code** to make something work. If a test or the run fails, stop and report the error; the fix goes in a pull request reviewed by the team. Re-running a command, changing `--jobs`, `--threads`, `--every` or folder paths is fine.
- **Never commit or push data, results, models or logs** (`*.parquet`, `results/`, `models/`, `*.log`). They go to Box only. `git status` should show nothing new to commit after the run.
- **Never print, paste or share `~/.config/rclone/rclone.conf`** or any token.
- **Only use the team Box folder** for uploads; no public share links, no other cloud services.
- Don't delete anything in Box.

## Done when

- [ ] Tests pass on the machine
- [ ] `gold_event10` (61 files) in Box `fin556/gold_event10`
- [ ] E10 run complete; `results/e10` (10 files + `e10.log`) in Box `fin556/results/e10`
- [ ] Models in Box `fin556/models`
- [ ] `summary.md` pasted in this issue
- [ ] Then (project lead): E10 written up on the site, and T8 gets a `p_up_<model>` column
