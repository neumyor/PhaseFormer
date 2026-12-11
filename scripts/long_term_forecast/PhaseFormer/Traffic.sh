# PhaseFormer on Traffic: input length 720, horizons 96/192/336/720.
# Run from the repository root: bash scripts/long_term_forecast/PhaseFormer/Traffic.sh

python -u run_phaseformer.py \
  --data Traffic --seq_len 720 --pred_len 96 --seed 2021 \
  --period_len 24 --d_model 32 --e_layers 2 --num_routers 1 --n_heads 8 \
  --encoder_hidden 64 --predictor_hidden 128 --dropout 0.1 \
  --learning_rate 0.001 --huber_delta 1.0 --batch_size 16 --train_epochs 30 --patience 8

python -u run_phaseformer.py \
  --data Traffic --seq_len 720 --pred_len 192 --seed 2021 \
  --period_len 24 --d_model 128 --e_layers 1 --num_routers 4 --n_heads 4 \
  --encoder_hidden 16 --predictor_hidden 32 --dropout 0.1 \
  --learning_rate 0.001 --huber_delta 1.0 --batch_size 16 --train_epochs 30 --patience 8

python -u run_phaseformer.py \
  --data Traffic --seq_len 720 --pred_len 336 --seed 2021 \
  --period_len 24 --d_model 128 --e_layers 1 --num_routers 4 --n_heads 4 \
  --encoder_hidden 16 --predictor_hidden 32 --dropout 0.1 \
  --learning_rate 0.001 --huber_delta 1.0 --batch_size 16 --train_epochs 30 --patience 8

python -u run_phaseformer.py \
  --data Traffic --seq_len 720 --pred_len 720 --seed 2021 \
  --period_len 24 --d_model 128 --e_layers 1 --num_routers 4 --n_heads 4 \
  --encoder_hidden 16 --predictor_hidden 32 --dropout 0.1 \
  --learning_rate 0.001 --huber_delta 1.0 --batch_size 16 --train_epochs 30 --patience 8
