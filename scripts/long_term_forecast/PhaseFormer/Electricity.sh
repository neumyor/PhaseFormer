# PhaseFormer on Electricity: input length 720, horizons 96/192/336/720.
# Run from the repository root: bash scripts/long_term_forecast/PhaseFormer/Electricity.sh

python -u run_phaseformer.py \
  --data Electricity --seq_len 720 --pred_len 96 --seed 2021 \
  --period_len 24 --d_model 8 --e_layers 2 --num_routers 8 --n_heads 1 \
  --encoder_hidden 32 --predictor_hidden 64 --dropout 0.1 \
  --learning_rate 0.002 --huber_delta 1.0 --batch_size 16 --train_epochs 30 --patience 8

python -u run_phaseformer.py \
  --data Electricity --seq_len 720 --pred_len 192 --seed 2021 \
  --period_len 24 --d_model 128 --e_layers 1 --num_routers 4 --n_heads 4 \
  --encoder_hidden 16 --predictor_hidden 32 --dropout 0.1 \
  --learning_rate 0.001 --huber_delta 1.0 --batch_size 16 --train_epochs 30 --patience 8

python -u run_phaseformer.py \
  --data Electricity --seq_len 720 --pred_len 336 --seed 2021 \
  --period_len 24 --d_model 8 --e_layers 2 --num_routers 8 --n_heads 1 \
  --encoder_hidden 32 --predictor_hidden 64 --dropout 0.1 \
  --learning_rate 0.001 --huber_delta 1.0 --batch_size 16 --train_epochs 30 --patience 8

python -u run_phaseformer.py \
  --data Electricity --seq_len 720 --pred_len 720 --seed 2021 \
  --period_len 24 --d_model 128 --e_layers 1 --num_routers 4 --n_heads 4 \
  --encoder_hidden 16 --predictor_hidden 32 --dropout 0.1 \
  --learning_rate 0.001 --huber_delta 1.0 --batch_size 16 --train_epochs 30 --patience 8
