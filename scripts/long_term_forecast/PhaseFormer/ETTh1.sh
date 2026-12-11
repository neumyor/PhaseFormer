# PhaseFormer on ETTh1: input length 720, horizons 96/192/336/720.
# Run from the repository root: bash scripts/long_term_forecast/PhaseFormer/ETTh1.sh

python -u run_phaseformer.py \
  --data ETTh1 --seq_len 720 --pred_len 96 --seed 2021 \
  --period_len 24 --d_model 4 --e_layers 3 --num_routers 8 --n_heads 1 \
  --encoder_hidden 16 --predictor_hidden 32 --dropout 0.1 \
  --learning_rate 0.001 --huber_delta 1.0 --batch_size 256 --train_epochs 30 --patience 8

python -u run_phaseformer.py \
  --data ETTh1 --seq_len 720 --pred_len 192 --seed 2021 \
  --period_len 24 --d_model 4 --e_layers 3 --num_routers 8 --n_heads 1 \
  --encoder_hidden 16 --predictor_hidden 32 --dropout 0.1 \
  --learning_rate 0.001 --huber_delta 1.0 --batch_size 256 --train_epochs 30 --patience 8

python -u run_phaseformer.py \
  --data ETTh1 --seq_len 720 --pred_len 336 --seed 2021 \
  --period_len 24 --d_model 4 --e_layers 3 --num_routers 8 --n_heads 1 \
  --encoder_hidden 16 --predictor_hidden 32 --dropout 0.1 \
  --learning_rate 0.001 --huber_delta 1.0 --batch_size 256 --train_epochs 30 --patience 8

python -u run_phaseformer.py \
  --data ETTh1 --seq_len 720 --pred_len 720 --seed 2026 \
  --period_len 24 --d_model 32 --e_layers 3 --num_routers 16 --n_heads 2 \
  --encoder_hidden 128 --predictor_hidden 256 --dropout 0.0 \
  --learning_rate 0.00015 --huber_delta 0.3 --batch_size 256 --train_epochs 70 --patience 14 --no_epoch_test
