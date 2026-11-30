# Private data (Baltic Sea, Curonian Lagoon)

The inputs of the Baltic models (`data/baltic`, `baltic_2026_11`, `baltic_spatial`, `baltic_ev`,
`baltic-fine`, `baltic_rv`) and the Curonian Lagoon material are **not public**. They live in a
private repository and reach a checkout as a git submodule at `data/private`. The old paths
(`data/baltic` and so on) are symlinks into it, so code and configs keep their paths.

## With access

```bash
git submodule update --init data/private
```

Then `python -c "from osmose.private_data import baltic_data_available as a; print(a())"` prints
`True`, the Baltic models appear in Model Selection, and the whole suite runs.

## Without access

Everything else works: the EEC (reference example), Bay of Biscay, Benguela and minimal models,
every engine and the calibration tools. The Baltic models are left out of Model Selection, and the
test modules listed in `tests/_private_data_modules.txt` are not collected (`pytest` prints how
many in its header).

## For maintainers

- `OSMOSE_REQUIRE_BALTIC_DATA=1 pytest` fails at start-up if the data are absent, so a run that
  must cover the Baltic tests cannot pass by silently dropping them. CI's main test jobs set it.
- CI's `no-private-data` job deletes the data and runs the suite. A new test that needs the
  data must be added to `tests/_private_data_modules.txt`, or that job fails.
- Production (laguna.ku.lt) gets the data through `deploy.sh`, which updates the submodule as
  `shiny` with a read-only deploy key.
