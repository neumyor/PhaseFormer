# Runs PhaseFormer on all seven datasets and prints the collected results.
# Run from the repository root: bash scripts/long_term_forecast/PhaseFormer/run_all.sh

for data in ETTh1 ETTh2 ETTm1 ETTm2 Electricity Traffic Weather; do
  bash scripts/long_term_forecast/PhaseFormer/$data.sh
done

python run_phaseformer.py --summary
