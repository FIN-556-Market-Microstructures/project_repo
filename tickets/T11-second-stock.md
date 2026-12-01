T11: The whole study for a second stock

## Goal

Rerun every experiment (E3 … E12) for a second Nasdaq stock and compare it with NVDA, to see which findings are general and which are NVDA's. This addresses the study's main limitation: one stock, one test month.

**Status: the pipeline is built and tested (`scripts/run_stock.py`, `scripts/compare_stocks.py`); nothing has been run yet.** Full guide: [docs/second-stock.md](../docs/second-stock.md).

## Choosing the stock (decide first)

| Option | Why | What it tests |
|---|---|---|
| **A large-tick stock** (low price, very liquid, spread almost always 1 tick) | The literature finds queue imbalance most predictive there | Are forecasts better? Is quoting less bad? |
| **A similar large-cap tech stock** | A replication | Do NVDA's numbers carry over? |
| **A less liquid stock** | Wider spreads, fewer events | The other end of the range |

Check the candidate's 2025 price (must be ≥ $1: every script assumes a $0.01 tick) and typical spread first.

## Steps (course VM)

```bash
cd ~/Documents/project_repo && git pull && source .venv/bin/activate
export PATH="$HOME/bin:$PATH"
free -g                     # ~30 GB free at the peak with the defaults
rclone lsd box:fin556       # Box reachable

python scripts/run_stock.py TICKER --plan  --pcaps /db_pcaps/xnas_pcaps --parser-bin ./itch_parser
python scripts/run_stock.py TICKER --trial --pcaps /db_pcaps/xnas_pcaps --parser-bin ./itch_parser
tmux new -s stock
python scripts/run_stock.py TICKER --pcaps /db_pcaps/xnas_pcaps --parser-bin ./itch_parser 2>&1 | tee stock.log
```

- **The trial** builds one day (3 Feb) into `box:fin556/<ticker>_trial`. Check the quality output: no unknown orders, no crossed books. If the ticker isn't in the captures, the parser output is empty: stop and pick another.
- **The full run** takes hours: the silver build is the longest stage. If it stops (error, disconnect, reboot), run the **same command** again; finished stages are skipped.
- **Everything goes to `box:fin556/<ticker>/`:** data, models, results, logs, and done markers. Nothing touches NVDA's folders.

## Then (laptop or VM)

```bash
rclone copy box:fin556/<ticker>/results results/<ticker> --exclude "*.parquet"
python scripts/compare_stocks.py --stock NVDA=results --stock TICKER=results/<ticker> --out results/comparison.md
```

Write up as a new section on the Results page ("Second stock"), with the comparison table and which conclusions hold.

## Rules

- Same as every run ticket: don't change code to make something work (report the error with `tail -30` of the stage log in `/dev/shm/fin556/<ticker>/logs/`); no data, results or models in git; own Box login; never share `rclone.conf`; don't delete anything in Box.
- April is run once per stock. Settings are chosen on March by the scripts, as for NVDA.
- The VM's disk is full: everything runs in `/dev/shm` by design; don't change `--work` to a disk folder.

## Done when

- [ ] Stock chosen, and the reason written down
- [ ] Trial passes (quality clean)
- [ ] All 15 stages done (`rclone lsf box:fin556/<ticker>/_done` lists 15)
- [ ] Comparison table and a "Second stock" section on the Results page; summary page limitations updated
