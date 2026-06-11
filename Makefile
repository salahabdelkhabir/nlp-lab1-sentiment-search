.PHONY: install test train api docker lint clean

install:
	pip install -r requirements.txt
	python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True); nltk.download('stopwords', quiet=True); nltk.download('wordnet', quiet=True)"

test:
	python -m pytest tests/ -v --tb=short

train:
	dvc repro

api:
	uvicorn src.api:app --reload

docker:
	docker compose up --build

lint:
	python -m flake8 src/ tests/ || true

clean:
	rm -rf .pytest_cache __pycache__ */__pycache__ */*/__pycache__
	rm -rf models/*/latest/*
	rm -rf data/processed/*
