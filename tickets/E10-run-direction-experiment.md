E10: Run the event-time direction experiment and export its probabilities

## Goal

Run experiment **E10** on the real NVDA data, send the results back, then add its probabilities to the signal files the backtest reads.

E10 asks: **at each order book event, what is the probability that the next mid-price change is up?** Four models are compared, from no skill to most skill:

1. coin flip (always the training share of up moves)
2. logistic regression on queue imbalance alone
3. logistic regression on all 38 features
4. LightGBM on all 38 features

Each model is trained on 3 Feb – 14 Mar, its settings are chosen on 17–31 Mar, it is refit on both, and it is scored once on April.

**Status: all the code is written, tested and on `main`.** This ticket is only about running it. You don't need to know the rest of the project, and you don't need to change any code. Ticket T7b explains why the model exists. This ticket is the step-by-step run.

| Part | What | Time | RAM |
|---|---|---|---|
| 1 | Set up the machine (Python, Box) | 20–30 min | — |
| 2 | Get the event features (`gold_event10`) | 2 min copy, or 15–30 min build | up to 25 GB per day built |
| 3 | Run E10 and upload the results and models | 1–2 h | ~20 GB |
| 4 | Export the probabilities for the backtest | 30–45 min | as part 2 |

---

## Before you start

- [ ] **GitHub:** access to `FIN-556-Market-Microstructures/project_repo` (ask the project lead).
- [ ] **Box:** an invitation to the team's `fin556` folder (ask the folder owner). **Accept it** in Box (web or email) before step 2.
- [ ] **A machine:**
    - Linux or macOS, with internet access
    - `git`, `tmux`, `curl`, `unzip`, and Python 3.9 or newer (check with `python3 --version`)
    - **32 GB of RAM at least, 64 GB to be comfortable** (`free -g` on Linux)
    - about 5 GB of free space
    - `nproc` shows how many CPU cores it has

> **The data is licensed for this course only.** Never put it in git, never share it with a public link, and never upload it anywhere except the team Box folder.

If an assistant such as Claude is helping you, give it this whole ticket, and point it to the "Rules" section at the end.

---

## Part 1: Set up the machine

### 1.1 Get the code

```bash
cd ~
git clone https://github.com/FIN-556-Market-Microstructures/project_repo.git
cd project_repo
git checkout main && git pull
ls scripts/run_direction.py scripts/export_signals.py   # both must exist
```

If you already cloned the repo earlier: `cd ~/project_repo && git checkout main && git pull`.

### 1.2 Python environment

```bash
python3 -m venv .venv            # a private Python environment inside the repo
source .venv/bin/activate        # your prompt now starts with (.venv)
pip install --upgrade pip
pip install -r requirements.txt  # numpy, pandas, pyarrow, statsmodels, lightgbm, pytest, ...
```

- On Ubuntu/Debian, if `python3 -m venv` fails with "ensurepip is not available": `sudo apt install python3-venv`, or ask the machine's admin.
- If `pip install` fails on `lightgbm` on macOS: `brew install libomp`, then run the install again.
- **In every new terminal**, run `cd ~/project_repo && source .venv/bin/activate` before anything else.

**Check:**

```bash
python -m pytest tests -q
```

It takes about 2–3 minutes. It should end with `101 passed, 6 skipped` (or close to that) and **no failures**. If anything fails, stop and send the output.

### 1.3 Install rclone

rclone copies files between this machine and Box. It needs no admin rights:

```bash
rclone version || {
  mkdir -p ~/bin && cd /tmp
  curl -LO https://downloads.rclone.org/rclone-current-linux-amd64.zip
  unzip -o rclone-current-linux-amd64.zip
  cp rclone-*-linux-amd64/rclone ~/bin/
  echo 'export PATH="$HOME/bin:$PATH"' >> ~/.bashrc
  export PATH="$HOME/bin:$PATH"
  cd ~/project_repo
}
rclone version                   # prints a version number
```

On macOS, use `brew install rclone`, or download `rclone-current-osx-amd64.zip` (`osx-arm64` on Apple silicon) and copy the binary the same way.

### 1.4 Connect rclone to Box (your own login)

Use **your own** Box account. **Never copy someone else's `~/.config/rclone/rclone.conf`**: it holds their Box access token. Keep yours private too.

```bash
rclone config
```

The remote **must be called `box`**, because every command below uses that name. Answer the prompts like this:

| Prompt | Answer |
|---|---|
| `n/s/q>` | `n` (new remote) |
| `name>` | `box` |
| `Storage>` | `box` (or the number shown next to Box) |
| `client_id>`, `client_secret>`, `box_config_file>`, `access_token>` | press Enter (leave blank) |
| `box_sub_type>` | `user` (or Enter for the default) |
| `Edit advanced config?` | `n` |
| `Use web browser to automatically authenticate?` / `Use auto config?` | see below |
| `Keep this "box" remote?` | `y` |
| `e/n/d/r/c/s/q>` | `q` (quit) |

**Answering the web browser prompt:**

- **The machine has a browser** (your own laptop): answer `y`. A page opens; log in to Box (UIUC login) and click "Grant access".
- **You're connected over SSH, with no browser** (a VM or server): answer `n`.
    1. rclone prints a command like `rclone authorize "box"`.
    2. On **your laptop**, install rclone (same steps as 1.3, or from rclone.org on Windows) and run that command there.
    3. A browser opens; log in to Box and grant access.
    4. The laptop terminal prints a long token between `--->` and `<---End paste`. Copy all of it and paste it into the VM's prompt (`config_token>`).

**Check:**

```bash
rclone lsd box:fin556
```

You should see at least `gold`, `models`, `results`, `signals` and `silver`, and maybe `gold_event10`.

- "directory not found": the invitation isn't accepted yet, or the folder is somewhere else in your Box. Run `rclone lsd box:` to find it, and use that path instead of `box:fin556` everywhere below.
- A token or "unauthorized" error: run `rclone config reconnect box:` and log in again.

### 1.5 A place for the data

`/dev/shm` is a RAM disk on Linux: fast, uses no disk space, but counts against memory.

```bash
df -h /dev/shm                   # needs ~5 GB free
mkdir -p /dev/shm/fin556
```

If `/dev/shm` doesn't exist (macOS) or is too small, use a disk folder instead: run `mkdir -p ~/fin556` and replace `/dev/shm/fin556` with `~/fin556` in every command below.

---

## Part 2: Get the event features (`gold_event10`)

These are the 38 features at every 10th order book event, for all 61 days, labelled with the direction of the next mid change. First check whether someone already built them:

```bash
rclone lsd box:fin556 | grep gold_event10
```

### A. If `gold_event10` is listed: copy it (1–2 minutes)

```bash
rclone copy box:fin556/gold_event10 /dev/shm/fin556/gold_event10 --transfers 8 --progress
```

### B. If not: build it (15–30 minutes)

For each day, this downloads the cleaned order book from Box, computes the features at every book event, adds the labels, keeps every 10th event and saves the file. Run it inside **tmux**, so it keeps running if your connection drops:

```bash
tmux new -s build                # detach: Ctrl-b then d   |   come back: tmux attach -t build
cd ~/project_repo && source .venv/bin/activate
python scripts/build_features.py --source box:fin556/silver \
    --dest /dev/shm/fin556/gold_event10 --sample event --keep-every 10 --jobs 1 \
    --work /dev/shm/fin556/work
```

- **`--jobs`** is the number of days built at once. The busiest days (7–10 April) need up to ~25 GB each, so use `--jobs 1` with 32 GB of RAM, `--jobs 2` with 64 GB and `--jobs 4` with 128 GB or more.
- Each day prints a line like `20250203  4,615,836 rows, ... in 32s`. The run ends with `61 of 61 day(s) done.`
- If some days fail, run the same command again: finished days are skipped.

When it's done, **upload it** so nobody has to build it again, and delete the scratch folder:

```bash
rclone copy /dev/shm/fin556/gold_event10 box:fin556/gold_event10 --transfers 8
rm -rf /dev/shm/fin556/work
```

### Check (A or B)

```bash
ls /dev/shm/fin556/gold_event10 | wc -l    # 61
ls /dev/shm/fin556/gold_event10 | head -2  # features_nvda_20250203_event10.parquet ...
```

---

## Part 3: Run E10

### 3.1 Run

```bash
tmux new -s e10                  # detach: Ctrl-b then d   |   come back: tmux attach -t e10
cd ~/project_repo && source .venv/bin/activate
nproc                            # number of CPU cores
python scripts/run_direction.py --gold /dev/shm/fin556/gold_event10 \
    --out results/e10 --threads 16 2>&1 | tee e10.log
```

- **`--threads`** is the number of cores LightGBM may use. On a shared machine, use about half of `nproc`; on your own, `nproc` minus 2.
- It takes **1–2 hours** and about **20 GB of RAM**. It prints timestamped progress:
    1. rows loaded
    2. the logistic regression's choice of strength
    3. eight LightGBM tuning lines
    4. "final models fit and saved"
    5. a summary
- **Success:** the last line is `done in X min; results in results/e10, models in .../models`, and `ls results/e10` shows 10 files (`summary.md`, `test.csv`, `calibration.csv`, ...). `ls models` shows `gbm_dir_event10.txt`, `logit_dir_event10.json` and `qi_logit_dir_event10.json`.
- **Failure:** a Python `Traceback`. Send the last 30 lines (`tail -30 e10.log`).
- **Out of memory** (`MemoryError`, `Killed`, or the machine freezing): run it again with `--every 2` added (half the rows), and mention that when you report.

### 3.2 Upload the results and models

```bash
cp e10.log results/e10/
rclone copy results/e10 box:fin556/results/e10
rclone copy models box:fin556/models --include "*_dir_event10.*"
rclone ls box:fin556/results/e10                        # 11 files
rclone ls box:fin556/models --include "*_dir_event10.*" # 3 files
```

Then post in this issue: "E10 done, results in Box `fin556/results/e10`", followed by the contents of `results/e10/summary.md`. It is plain-text tables of scores with no data in it, so it is safe to paste.

---

## Part 4: Add the probabilities to the signal files

The backtest reads predictions from `box:fin556/signals`: one file per April day with the 100 ms predictions. This part adds a second file per day with the E10 probabilities (`p_up_qi_logit`, `p_up_logit`, `p_up_gbm`) at every 10th book event. It also rewrites the 100 ms files, which come out the same as before. The check in 4.3 confirms that.

### 4.1 Get the trained models

You need the 100 ms models from Box next to the 3 E10 models you just made:

```bash
rclone copy box:fin556/models models --exclude "train_only/**"
ls models/linear_*ms.json models/gbm_*ms.txt models/*_dir_event10.* | wc -l   # 15
```

**Stop if you get fewer than 15** (6 linear, 6 LightGBM, 3 E10) and report which files are missing. Without them, the script would quietly fit replacement models, and the signals wouldn't match the ones the backtest already used.

### 4.2 Rebuild the April 100 ms features and get the reference copy

The export reads April's 100 ms features, which have to be rebuilt to include the event timestamps. It also compares them against the copy in Box, to make sure nothing else changed.

```bash
cd ~/project_repo && source .venv/bin/activate          # inside tmux, as before
python scripts/build_features.py --source box:fin556/silver \
    --dest /dev/shm/fin556/gold_t8 --from 20250401 --to 20250430 --jobs 1 \
    --work /dev/shm/fin556/work
ls /dev/shm/fin556/gold_t8 | wc -l                       # 21

rclone copy box:fin556/gold /dev/shm/fin556/gold --include "*_202504*" --transfers 8
ls /dev/shm/fin556/gold | wc -l                          # 21
```

Each day still reads the full order book, so the 7–10 April days can be heavy. Use the same `--jobs` as in Part 2 (`--jobs 1` with 32 GB of RAM). If a day fails, run the same command again; finished days are skipped.

### 4.3 Export

```bash
python scripts/export_signals.py --gold /dev/shm/fin556/gold_t8 \
    --train-gold /dev/shm/fin556/gold \
    --event-gold /dev/shm/fin556/gold_event10 \
    --out /dev/shm/fin556/signals 2>&1 | tee export.log
```

**Check the log:**

- `features match /dev/shm/fin556/gold for 21 day(s)`
- `event models: p_up_qi_logit, p_up_logit, p_up_gbm`
- 21 day lines, each naming two files (`..._signals.parquet, ..._event10_signals.parquet`)
- it ends with `done: 21 day(s), 15 model columns`

**Check against the earlier export.** The R² numbers must be identical:

```bash
cat /dev/shm/fin556/signals/check.csv
rclone cat box:fin556/signals/check.csv
ls /dev/shm/fin556/signals | wc -l                       # 44: 21 + 21 files, models.json, check.csv
```

If the log ends in an `error:`, or the two `check.csv` files differ, **stop, don't upload**, and send `tail -30 export.log`.

### 4.4 Upload

Only after both checks pass:

```bash
cp export.log /dev/shm/fin556/signals/
rclone copy /dev/shm/fin556/signals box:fin556/signals --transfers 8
rclone ls box:fin556/signals | grep -c event10_signals   # 21
```

Post in this issue: "E10 signals exported", followed by the last 5 lines of `export.log`.

### 4.5 Clean up

```bash
rm -rf /dev/shm/fin556          # frees the RAM; everything you need is in Box
```

Leave `results/` and `models/` in the repo folder. They are ignored by git, so they won't be committed.

---

## Rules (for you, and for Claude if it's helping)

- **Don't change the code** to make something work. If a test or a run fails, stop and report the error; fixes go in a pull request reviewed by the team.
    - Allowed: re-running a command, and changing `--jobs`, `--threads`, `--every` or folder paths.
- **Never commit or push data, results, models or logs** (`*.parquet`, `results/`, `models/`, `*.log`). They go to Box only. After the run, `git status` should show nothing new to commit.
- **Never print, paste or share `~/.config/rclone/rclone.conf`** or any token.
- **Only upload to the team Box folder.** No public share links, no other cloud services.
- **Don't delete or move anything in Box.** The only things you overwrite are the `fin556/signals` files in step 4.4, and only after the checks in 4.3 pass.

## Done when

- [ ] Tests pass on the machine
- [ ] `gold_event10` (61 files) is in Box `fin556/gold_event10`
- [ ] `results/e10` (10 files and `e10.log`) is in Box `fin556/results/e10`, and `summary.md` is pasted in this issue
- [ ] The 3 E10 models are in Box `fin556/models`
- [ ] `fin556/signals` in Box has 21 `*_event10_signals.parquet` files, and `check.csv` is unchanged
- [ ] Then (project lead): E10 written up on the site; E7 can add an event-time quoting test
