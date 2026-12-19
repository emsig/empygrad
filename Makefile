help:
	@echo "Commands:"
	@echo ""
	@echo "  install        install in editable mode"
	@echo "  dev-install    install in editable mode with dev requirements"
	@echo "  pytest         run the test suite and report coverage"
	@echo "  flake8         style check with flake8"
	@echo "  vulture        check for unused code with vulture"
	@echo "  clean          clean up all generated files"
	@echo ""

install:
	python -m pip install -e .

dev-install:
	python -m pip install -e .[all]

.ONESHELL:
.SHELLFLAGS := -ec
pytest:
	rm -rf .coverage htmlcov/ .pytest_cache/
	pytest --cov=empygrad
	coverage html

flake8:
	flake8 empygrad/ tests/

vulture:
	vulture empygrad/ tests/ --min-confidence 80

clean:
	python -m pip uninstall empygrad -y
	rm -rf build/ dist/ .eggs/ empygrad.egg-info/ empygrad/version.py  # build
	rm -rf */__pycache__/ */*/__pycache__/      # python cache
	rm -rf .coverage .coverage.* coverage.lcov htmlcov/ .pytest_cache/  # tests and coverage
