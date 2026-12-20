.PHONY: install test lint labels forecasts prices baseline features train predict grade nextday validate lock experiments evals probe multimodel dashboard all

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests app

labels:      ## NOAA station history (1991-today)
	python -m snowcast.ingest.ghcn

forecasts:   ## Open-Meteo archived forecasts, lead 1-7 days
	python -m snowcast.ingest.openmeteo

prices:      ## Kalshi snapshot, appended to price history
	python -m snowcast.ingest.kalshi

baseline:    ## Historical Dec 25 snow rate per station
	python -m snowcast.baseline

features:    ## Build the training table and print a data summary
	python -m snowcast.features

train:       ## Backtest, fit, and promote champion / fallback / challenger if they earn it
	python -m snowcast.train

predict:     ## Score today's forecast and append it to the prediction log
	python -m snowcast.predict

grade:       ## After Dec 25: grade forecasts vs NOAA and write the scorecard
	python -m snowcast.grade

nextday:     ## Grade the daily next-day forecasts vs NOAA; writes nextday_scorecard.md
	python -m snowcast.nextday

validate:    ## Sanity-check the prediction and Kalshi files
	python -m snowcast.validate

lock:        ## Dec 24 only: freeze the final forecasts (refuses on any other day)
	python -m snowcast.lock

evals:       ## Overfitting checks (shuffle tests, train/test gap, learning curve); writes docs/EVALS.md
	python -m snowcast.evals

experiments: ## Reliability diagram + model variants on the same backtest
	python -m snowcast.experiments

probe:       ## Which Open-Meteo models offer snowfall, and since when?
	python -m snowcast.probe_models

multimodel:  ## Archived snowfall forecasts from 4 more weather models
	python -m snowcast.ingest.multimodel

dashboard:   ## Run the dashboard locally, reading the files on disk
	SNOWCAST_SOURCE=local streamlit run app/streamlit_app.py

all: labels forecasts multimodel baseline features train
