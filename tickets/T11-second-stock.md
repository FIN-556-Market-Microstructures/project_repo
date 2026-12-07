T11: The whole study for a second stock (INTC)

## Goal

Rerun every experiment (E3 … E12) for a second Nasdaq stock, **INTC (Intel)**, and compare it with NVDA, to see which findings are general and which are NVDA's. This addresses the study's main limitation: one stock, one test month.

**Status: the pipeline is built and tested (`scripts/run_stock.py`, `scripts/compare_stocks.py`). This ticket is only about running it.** You don't need to know the rest of the project and you don't need to change any code. Background and design: [docs/second-stock.md](../docs/second-stock.md).

| Part | What | Time | RAM |
|---|---|---|---|
| 1 | Set up (code, Python, Box, parser) | 20–30 min, or 2 min if already set up | — |
| 2 | Checks and the plan | 5 min | — |
| 3 | One-day trial, and send the checks back | 15–30 min | up to ~25 GB |
| 4 | The full run (15 stages, resumable) | several hours, unattended | ~30 GB at the peak |
| 5 | Comparison table and write-up | 30 min | — |

---

## Why INTC

NVDA (about $100–140 in Feb–Apr 2025) often has a spread wider than one tick, and the price moves a lot inside the book. INTC (about $19–27 then, very heavily traded) is a **large-tick stock**: the spread is almost always one cent and the queues are long.

- Queue imbalance is known to predict best in large-tick stocks, so this is the fairest second chance for our signals.
- It tests the main conclusion ("speed beats prediction"; plain quoting loses to adverse selection) where prices rarely move. Fills are rarer there, but so is being picked off. Either outcome is a result.
- It's Nasdaq-listed and liquid, so it is in the captures, and the $0.01 tick holds. It has fewer events than NVDA, so the run is lighter.

The prices above are approximate: **the trial (Part 3) confirms the 1-tick regime before the long run.** If it doesn't hold, or the ticker is missing, stop and report. The fallback is a replication stock (AAPL or AMD).

---

## Before you start

- [ ] **The course VM** (`fin556btvmcli`), with your own login. The raw captures (`/db_pcaps/xnas_pcaps`) are only there.
- [ ] **GitHub:** access to `FIN-556-Market-Microstructures/project_repo`.
- [ ] **Box:** an invitation to the team's `fin556` folder, **accepted**.
- [ ] About **30 GB of free RAM** while the run is going (`free -g`, "available" column). The VM's **disk is full**: everything runs in RAM (`/dev/shm`) by design.

> **The data is licensed for this course only.** Never put it in git, never share it with a public link, and never upload it anywhere except the team Box folder.

If an assistant such as Claude is helping you, give it this whole ticket and point it to the "Rules" section at the end.

Commands below assume the repo is in `~/project_repo`. If yours is elsewhere (e.g. `~/Documents/project_repo`), use that path instead.

---

## Part 1: Set up (skip any step already done)

### 1.1 Code and Python

```bash
cd ~
[ -d project_repo ] || git clone https://github.com/FIN-556-Market-Microstructures/project_repo.git
cd ~/project_repo
git checkout main && git pull
ls scripts/run_stock.py scripts/compare_stocks.py      # both must exist

[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate                              # prompt starts with (.venv)
pip install -r requirements.txt
python -m pytest tests -q                              # must end with no failures
```

**In every new terminal (and inside tmux):** `cd ~/project_repo && source .venv/bin/activate && export PATH="$HOME/bin:$PATH"`

### 1.2 rclone and Box (your own login)

If `rclone lsd box:fin556` already works, skip this.

Otherwise, follow **Part 1.3 and 1.4 of the [E10 ticket](E10-run-direction-experiment.md)**. Install rclone into `~/bin` (no admin rights needed), then run `rclone config` with your **own** Box account. The remote must be called `box`. On the VM there is no browser, so answer `n` to the browser question and use `rclone authorize "box"` on your laptop.

**Never copy anyone's `~/.config/rclone/rclone.conf`**: it holds their Box token.

If `rclone` is "not found" after a reconnect, run `export PATH="$HOME/bin:$PATH"` (and add that line to `~/.bashrc`).

### 1.3 The C++ parser

The silver stage decodes the raw captures with the C++ parser, which is 16× faster than the Python one:

```bash
cd ~/project_repo
ls -l ./itch_parser || make itch_parser
```

If `make` can't find zstd: `make itch_parser ZSTD_DIR=$HOME/zstd-1.5.6` (wherever zstd was unpacked). Running `./itch_parser` with no arguments prints its usage.

---

## Part 2: Checks and the plan

```bash
cd ~/project_repo && source .venv/bin/activate && export PATH="$HOME/bin:$PATH"
free -g                          # "available" should be ~30 GB or more
df -h /dev/shm                   # the RAM folder the run works in
du -sh /dev/shm/* 2>/dev/null    # what's already there; never touch other users' folders
rclone lsd box:fin556            # Box reachable
ls /db_pcaps/xnas_pcaps | head   # the captures

python scripts/run_stock.py INTC --plan --pcaps /db_pcaps/xnas_pcaps --parser-bin ./itch_parser
```

`--plan` prints all 15 stages with their inputs, commands and uploads. **Nothing runs.** It should say `INTC: 61 day(s)` and `remote box:fin556/intc`.

---

## Part 3: One-day trial

This builds one day (3 Feb 2025): silver data, the quality table and the 100 ms features. It goes to a **separate** Box folder (`box:fin556/intc_trial`) and a separate RAM folder, so it can't mix with the full run.

```bash
python scripts/run_stock.py INTC --trial --pcaps /db_pcaps/xnas_pcaps --parser-bin ./itch_parser \
    --work /dev/shm/fin556/intc_trial 2>&1 | tee ~/intc_trial.log
```

### Checks

```bash
tail -30 ~/intc_trial.log
cat /dev/shm/fin556/intc_trial/results/e3/quality.csv
python - <<'EOF'
import glob, pandas as pd
f = glob.glob("/dev/shm/fin556/intc_trial/gold/features_intc_20250203_*.parquet")
assert f, "no feature file: the trial did not finish"
d = pd.read_parquet(f[0], columns=["mid", "spread_ticks"])
print(f[0].split("/")[-1], len(d), "rows")
print("mid price: %.2f to %.2f" % (d.mid.min(), d.mid.max()))
print("share of time at a 1-tick spread: %.1f%%" % (100 * (d.spread_ticks == 1).mean()))
EOF
```

**Trial passes when:**

- [ ] The log ends without `error in stage …`, and the last stage is `gold: done`.
- [ ] `quality.csv` has one row for 20250203 with **millions of messages** (not 0 and not `no_data`), `unknown_orders` = 0 and `crossed_snapshots` = 0.
- [ ] The mid price is in the expected range (roughly $19–27).
- [ ] The **1-tick share is high** (for a large-tick stock we expect well over 80%; NVDA is much lower).

**Post the output of these checks** in the team channel (or this ticket) before Part 4. If the message count is 0, the ticker isn't in the captures: stop and report.

When it passes, free the RAM. These are your own trial files; everything is also in Box:

```bash
rm -rf /dev/shm/fin556/intc_trial
```

---

## Part 4: The full run

Run it inside **tmux**, so it keeps going if your connection drops:

```bash
tmux new -s intc                 # detach: Ctrl-b then d   |   come back: tmux attach -t intc
cd ~/project_repo && source .venv/bin/activate && export PATH="$HOME/bin:$PATH"
python scripts/run_stock.py INTC --pcaps /db_pcaps/xnas_pcaps --parser-bin ./itch_parser 2>&1 | tee -a ~/intc.log
```

Each stage downloads only what it needs from Box, runs, uploads its outputs to `box:fin556/intc/`, and writes a done marker (`_done/<stage>`). The longest stage is **silver** (decoding 61 days of captures). The whole run takes several hours.

### Checking progress (from any terminal)

```bash
tail -5 ~/intc.log
rclone lsf box:fin556/intc/_done     # finished stages; 15 when complete
free -g                              # RAM
```

### If it stops

Error, disconnect, reboot, out of RAM: **run the same command again.** Finished stages are skipped, and a stage that failed is retried. A reboot empties `/dev/shm`, but every finished stage is already in Box.

| Problem | What to do |
|---|---|
| Out of RAM, or the VM is crowded | Add `--build-jobs 1` (one day at a time in the build stages) and/or `--threads 16 --jobs 4`, then rerun |
| `rclone: not found` | `export PATH="$HOME/bin:$PATH"`, then rerun |
| Box token error | `rclone config reconnect box:`, then rerun |
| A stage fails again after a rerun | Stop. Post `tail -30 /dev/shm/fin556/intc/logs/<stage>.log` (or the same file in `box:fin556/intc/logs/`) |
| Need to rerun just one stage | `--stages e10` (add `--force` if it's already marked done) |

When all 15 stages are done, the script removes `/dev/shm/fin556/intc` itself (`--keep-work` keeps it).

---

## Part 5: Comparison and write-up (laptop or VM)

```bash
rclone copy box:fin556/intc/results results/intc --exclude "*.parquet"
python scripts/compare_stocks.py --stock NVDA=results --stock INTC=results/intc --out results/comparison.md
```

`results/comparison.md` puts the headline numbers side by side: the market (1-tick share, time to the next move), prediction (R², hit rate, LightGBM vs linear), direction accuracy, taking liquidity, posting, and quoting (net, break-even rebate, the signal's value, no-delay case).

Write it up in plain words: which NVDA conclusions hold for INTC, and which don't. Add it to the Results page as a "Second stock" section (and to the final report if there's time), and update the limitations on the summary page.

`results/` is not committed (it's in `.gitignore`). Commit only the docs.

---

## Rules (for you, and for Claude if it's helping)

- **Don't change the code** to make something work. If a stage fails twice, stop and report the error with `tail -30` of the stage log. Fixes go in a pull request reviewed by the team. Changing `--jobs`, `--threads`, `--build-jobs` or `--work` (to another `/dev/shm` folder) is fine.
- **No data, results or models in git.** Data stays on the VM's RAM folder and in the team Box folder only.
- **Your own Box login.** Never share or print `rclone.conf`.
- **Don't delete or overwrite anything in Box**, and never touch NVDA's folders (`box:fin556/silver`, `gold`, `results`, …). This run writes only to `box:fin556/intc` and `box:fin556/intc_trial`.
- **Don't touch other users' folders** in `/dev/shm`.
- **Don't move the work folder to disk**: the VM's disk is full.
- April is the test month and is run **once**. Settings are chosen on March by the scripts, as for NVDA. Don't rerun April to try other settings.

## Done when

- [ ] Trial passes, and its checks are posted (message count, quality, price range, 1-tick share)
- [ ] All 15 stages done (`rclone lsf box:fin556/intc/_done` lists 15)
- [ ] `results/comparison.md` produced and shared
- [ ] "Second stock" section on the Results page; summary page limitations updated
