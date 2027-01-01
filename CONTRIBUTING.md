# Contributing to Ratchet

Read the [Code of Conduct](CODE_OF_CONDUCT.md) first.

## Report a bug

Open an issue with the bug report form: https://github.com/ratchet-design/ratchet/issues/new/choose

Include:

- the text of **⋯**, **Report a problem** on a part's page, or the Ratchet version and your OS
- the part's `log.jsonl`
- for a source install, the output of `pixi run check`

Do not post confidential part files. Ratchet gives unverified screening estimates ([Limits and disclaimer](README.md#limits-and-disclaimer)).

## Ask a question

Use GitHub Issues with the question form: https://github.com/ratchet-design/ratchet/issues

## Report a security problem

Do not open a public issue. Use GitHub's private vulnerability reporting: the Security tab of the repository, or https://github.com/ratchet-design/ratchet/security/advisories/new

## Propose a change

- For anything larger than a small fix, open an issue first and describe the change.
- Keep one change per pull request.
- Fill in the pull request template.
- Update the docs when behaviour changes.
- A new analysis or load type needs a case with a known answer in `tests/reference/`, with its source (a case folder like the others there), its row in the README and its limits in [docs/analyses.md](docs/analyses.md).

## Development setup

[Install from source](README.md#from-source). The folders are in the [README](README.md#for-developers), the files and exit codes in [docs/reference.md](docs/reference.md#files).

The Ratchet Solver is in `fastsolve/`, the Ratchet Mesher in `fastmesh/`. Each has its own pixi environment with a compiler. After a change there, run `pixi run native` in the top folder again: it builds both and puts them where the app finds them.

## Tests

    pixi run check     # imports (prints "imports ok")
    pixi run test      # every test file (run_tests.py)
    pixi run bench     # benchmarks (tests/test_bench.py)
    pixi run python tests/run_reference.py   # textbook cases (tests/reference/; one case, a group or all)

`pixi run test` ends with `N passed, M failed out of K test files`. Run it before you open a pull request.

`pixi run bench` is long (about an hour), so `run_tests.py` skips it unless you pass `--bench`. Besides the cases of [BENCH.md](BENCH.md) it tests the optimizers: `plate-size-01` (safety factor 1.5 or more, within 3 % of the lightest thickness that holds) and `topo-cantilever-01` (volume fraction within 1 % of 0.5).

The tests that open the page in a browser need Playwright, which is not in the pixi environment. Without it they are listed as "not run". Add it to your copy, then run only these tests:

    pixi run python -m ensurepip
    pixi run python -m pip install playwright
    pixi run python -m playwright install chromium     # on Linux add --with-deps
    pixi run test --browser

`pixi run test mcp jobs` runs only the test files with one of these words in the name. `pixi run test --jobs 4` runs four at a time, the longest files case by case; take about half as many as the PC has cores.

`pixi run test --part 1/3` runs a third of the tests. GitHub runs the parts at the same time.

After a change in the solver or the mesher, build it and run its tests from the top folder:

    pixi run --manifest-path fastsolve/pixi.toml build
    pixi run python -m pytest fastsolve/tests
    pixi run --manifest-path fastmesh/pixi.toml build
    pixi run python -m pytest fastmesh/tests

Single test files also run on their own, for example `python tests/test_fatigue.py`. `test_viz.py` reads `VIZ_FIXTURE`, a folder with a finished cantilever run. `test_engine.py` and `test_connections.py` skip the slow case `conn-bearing-01` unless `RATCHET_TEST_SLOW=1`.

## License

Ratchet is GPL-3.0-or-later, with the solver and the mesher. By contributing, you agree that your contribution is licensed under GPL-3.0-or-later. You keep the copyright of what you write; there is no other agreement to sign.

Send only work that is yours or whose licence fits GPL-3.0-or-later. Name its source, and add it to [THIRD-PARTY.md](THIRD-PARTY.md).
