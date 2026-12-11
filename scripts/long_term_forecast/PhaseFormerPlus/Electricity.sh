# PhaseFormer+ on Electricity: input length 720, horizons 96/192/336/720, three seeds.
# Run from the repository root: bash scripts/long_term_forecast/PhaseFormerPlus/Electricity.sh

for seed in 2021 2022 2023; do

  python -u run_phaseformer_plus.py \
    --data Electricity --seq_len 720 --pred_len 96 --seed $seed \
    --period_len 24 --d_model 16 --e_layers 1 --num_routers 4 --n_heads 4 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.0 \
    --trend_basis legendre --trend_rank 3 --gate_init 0.73 \
    --learning_rate 0.001 --lr_mult_backbone 7.36 --lr_mult_gate 136.0 --lr_mult_trend 0.12 \
    --loss huber --huber_delta 1.0 --batch_size 64 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data Electricity --seq_len 720 --pred_len 192 --seed $seed \
    --period_len 24 --d_model 16 --e_layers 2 --num_routers 6 --n_heads 4 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.0 \
    --trend_basis legendre --trend_rank 3 --gate_init 0.41 \
    --learning_rate 0.001 --lr_mult_backbone 5.38 --lr_mult_gate 0.31 --lr_mult_trend 2.85 \
    --loss huber --huber_delta 1.0 --batch_size 64 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data Electricity --seq_len 720 --pred_len 336 --seed $seed \
    --period_len 24 --d_model 16 --e_layers 1 --num_routers 4 --n_heads 4 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.0 \
    --trend_basis legendre --trend_rank 3 --gate_init 0.41 \
    --learning_rate 0.001 --lr_mult_backbone 5.38 --lr_mult_gate 0.31 --lr_mult_trend 2.85 \
    --loss huber --huber_delta 1.0 --batch_size 64 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data Electricity --seq_len 720 --pred_len 720 --seed $seed \
    --period_len 24 --d_model 128 --e_layers 1 --num_routers 4 --n_heads 4 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.0 \
    --trend_basis legendre --trend_rank 3 --gate_init 0.2 \
    --learning_rate 0.001 --lr_mult_backbone 1.0 --lr_mult_gate 1.54 --lr_mult_trend 2.5 \
    --loss huber --huber_delta 0.5 --batch_size 64 --train_epochs 30 --patience 8

done
