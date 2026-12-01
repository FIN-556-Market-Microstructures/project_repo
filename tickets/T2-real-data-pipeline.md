T2: Real NVDA data pipeline for the study days

## Goal

Produce clean `messages`, `trades` and `book` Parquet files for NVDA for a set of full trading days, parsed from the session open so every order is known. These are the study data for every model.

## Steps

1. **Inventory.** List which dates exist in `/db_pcaps/xnas_pcaps/` and that each has every 10-minute file from 09:00 to 21:00 UTC (04:00–16:00 ET). Write the list to the experiment page.
2. **Pick study days.** Aim for **15–20 consecutive trading days** of complete data, e.g. Feb 2025. Fewer is fine if data is missing. Avoid half days.
3. **Parse each day from the session open.** Run `parser/itch_parser.py` (or the faster C++ `make itch_parser`) on all files for the day, `--tickers NVDA`.
   - Python takes ~2.7 min per file, so ~3 h per full day. Run **several days in parallel**: each day is independent, and the VM has 125 GB RAM at ~8 GB per parser.
   - Script: `scripts/parse_days.sh` (one log per day).
4. **Convert:** `python -m streamer.convert data/bronze/<day> --outdir data/silver --prefix nvda_<YYYYMMDD> --trades`
5. **Rebuild the book** (T1): `data/silver/nvda_<YYYYMMDD>_book.parquet`.
6. **Quality report per day** (`scripts/data_quality.py`):
   - messages per type, sequence gaps
   - unknown-order count (should be ~0), crossed-book count
   - % executes/cancels/deletes with missing side (should be ~0)
   - capture − exchange latency p1/median/p99 (~167 µs expected)
   - trades per day, share with unknown aggressor (hidden trades)
7. Log it all as **experiment E3: Real data quality** on the project site.

## Done when

- [ ] Study days chosen and listed, with reasons for any excluded days
- [ ] `messages`, `trades`, `book` Parquet files exist for every study day
- [ ] Quality report: unknown orders and missing sides ≈ 0, no unexplained crossed books
- [ ] E3 written up on the site
