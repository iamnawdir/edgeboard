# Edgeboard

A football and basketball board that prices SportyBet's options, shows how likely each one is and how often it has landed lately, and keeps an honest record of its picks.

## Run it on your computer

```bash
pip install -r requirements.txt
python3 -m edge.run --days 3
python3 -m http.server 8080 -d site
```

Then open http://localhost:8080. The first run downloads NBA data and takes about a minute.

## Put it online for free

GitHub runs the update every three hours and hosts the page. Free hosting needs a public repository.

```bash
git init -b main && git add -A && git commit -m "Edgeboard"
gh repo create edgeboard --public --source . --push
gh api -X POST "repos/{owner}/edgeboard/pages" -f build_type=workflow
gh workflow run update.yml
```

Your address will be `https://<your GitHub name>.github.io/edgeboard/`.

## Send a slip to SportyBet

**Get SportyBet code** on the slip gives you a booking code. Open it on SportyBet, where you are logged in, type your stake and confirm. Edgeboard never sees your login and never places a bet.

A code for the best option in each game is made by the scheduled update. All other codes for your own combinations need the small relay in `relay/worker.js`, because SportyBet does not accept requests from other websites' pages:

1. Create a free Cloudflare account, then a Worker named `edgeboard-relay`.
2. Replace its code with `relay/worker.js` and deploy.
3. Put its address in `site/config.js` and push.

The relay only answers the addresses in its `ALLOW` list.

## How a price is made

1. Fixtures, kick-off times and DraftKings prices come from ESPN; EuroLeague fixtures from its official feed. Times are compared with SportyBet's.
2. DraftKings' full-game price, with its margin removed, sets the expected score. Without one, SportyBet's own main lines do.
3. Football uses a Dixon-Coles score grid split by half. Basketball simulates each quarter. Every option is read from the same grid or simulation, so options from one game combine correctly.
4. Halves, quarters, corners, cards and player options are 25% our estimate and 75% SportyBet's own probability, because our estimates alone lost money in testing.
5. **Value** means SportyBet pays at least 2% above a fair price backed by DraftKings. **Lean** means well tested but with no proven edge.
6. Each game SportyBet has priced shows up to three options (`PER_GAME` in `edge/run.py`), best first. They come from different markets, and pairs that are nearly the same bet or can hardly both win are left out.
6. Picks are frozen when first shown and settled from final scores. Each run refits the ratings and models with the newest results.

Change the odds window, the value threshold and the weight at the top of `edge/run.py` (`LO`, `HI`, `MIN_EDGE`, `MODEL_W`).

## Tests and backtests

```bash
python3 -m pytest -q
python3 backtest/euro_eval.py
```

The football and NBA backtests in `backtest/` also need the raw history files (not included, about 50 MB); their results are in `data/*.json` and on the Evidence page.

## Limits

- Not priced: race to X points, last point, first free throw, longest run, lead by X, goal times, football player options, penalties and own goals.
- EuroLeague has no free outside price, so it never shows value.
- SportyBet may change or block its price list, or not allow automated reading under its terms. Without it the board still shows fair odds to compare by hand.
- Only stake what you can afford to lose. 18+.
