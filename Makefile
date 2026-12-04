.PHONY: demo preprocess train-vqvae train-baseline build-preferences train-dpo evaluate test test-research check-evidence paper

demo:
	python scripts/run_demo.py

preprocess:
	python scripts/preprocess.py --config configs/data.yaml

train-vqvae:
	python scripts/train_vqvae.py --config configs/vqvae.yaml

train-baseline:
	python scripts/train_baseline.py --config configs/baseline.yaml

build-preferences:
	python scripts/build_preferences.py --encoded outputs/vqvae/encoded_tokens.npz --dataset outputs/data/volume_bars.npz --checkpoint outputs/baseline/best_baseline.pt --output outputs/preferences/preferences.pkl

train-dpo:
	python scripts/train_dpo.py --preferences outputs/preferences/preferences.pkl --reference-checkpoint outputs/baseline/best_baseline.pt --output-dir outputs/dpo

evaluate:
	python scripts/evaluate_all.py --backtest-config configs/backtest.yaml

test:
	python -m unittest discover -s tests -v

test-research:
	python -m unittest discover -s research/kdd2027/tests -v
	python -m unittest discover -s research/kdd2027/empirical_tests -v
	python -m unittest discover -s research/kdd2027/minimal_mechanism -p 'test_evaluation.py' -v
	python -m unittest discover -s research/kdd2027/minimal_mechanism -p 'test_mechanism.py' -v
	python -m unittest discover -s research/kdd2027/prospective_20261103 -p 'test_*.py' -v

check-evidence:
	python scripts/verify_completed_evidence.py

paper:
	cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
