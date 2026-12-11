# Runs PhaseFormer+ on all nine datasets and prints the averaged results.
# Run from the repository root: bash scripts/long_term_forecast/PhaseFormerPlus/run_all.sh

for data in ETTh1 ETTh2 ETTm1 ETTm2 Electricity Traffic Weather Solar MDense; do
  bash scripts/long_term_forecast/PhaseFormerPlus/$data.sh
done

python run_phaseformer_plus.py --summary
