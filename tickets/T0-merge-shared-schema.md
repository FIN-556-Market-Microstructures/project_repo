T0: Merge the shared schema (Ticket 2 branch)

## Goal

Get `ticket2-shared-schema` merged so every later ticket builds on agreed columns: `messages`, `book`, `trades`, with time in `ts_ns`, prices in dollars and sizes in shares.

## Steps

- [ ] Push `ticket2-shared-schema` and open the PR
- [ ] Get a 👍 from the team on `docs/schema.md`, in particular the three decisions listed in the PR (aggressor-side rules, optional columns, book holds levels only)
- [ ] Apply any requested changes to both `docs/schema.md` and `src/streamer/schema.py`
- [ ] Merge; `git pull` on the VM

## Done when

- [ ] `docs/schema.md` is on `main` and live on the project site
- [ ] `python -m pytest` passes on `main`
