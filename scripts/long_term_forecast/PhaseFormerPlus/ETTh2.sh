# PhaseFormer+ on ETTh2: input length 720, horizons 96/192/336/720, three seeds.
# Run from the repository root: bash scripts/long_term_forecast/PhaseFormerPlus/ETTh2.sh

for seed in 2021 2022 2023; do

  python -u run_phaseformer_plus.py \
    --data ETTh2 --seq_len 720 --pred_len 96 --seed $seed \
    --period_len 24 --d_model 6 --e_layers 1 --num_routers 8 --n_heads 1 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.1 --revin_affine \
    --trend_basis learned --trend_rank 2 --gate_init 0.00023 \
    --learning_rate 0.001 --lr_mult_backbone 1.31 --lr_mult_gate 2.34 --lr_mult_trend 0.95 \
    --loss huber --huber_delta 0.15 --batch_size 256 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data ETTh2 --seq_len 720 --pred_len 192 --seed $seed \
    --period_len 24 --d_model 8 --e_layers 1 --num_routers 6 --n_heads 1 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.2 --revin_affine \
    --trend_basis learned --trend_rank 1 --gate_init 0.012 \
    --learning_rate 0.001 --lr_mult_backbone 1.92 --lr_mult_gate 3.12 --lr_mult_trend 0.25 \
    --loss huber --huber_delta 0.15 --batch_size 256 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data ETTh2 --seq_len 720 --pred_len 336 --seed $seed \
    --period_len 24 --d_model 8 --e_layers 1 --num_routers 4 --n_heads 4 \
    --dropout 0.0 --pos_dropout 0.2 --predictor_dropout 0.0 \
    --trend_basis legendre --trend_rank 8 --gate_init 0.66 --shared_gate \
    --learning_rate 0.0003 --lr_mult_backbone 0.77 --lr_mult_gate 102.1 --lr_mult_trend 4.78 \
    --loss mse --huber_delta 0.15 --batch_size 128 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data ETTh2 --seq_len 720 --pred_len 720 --seed $seed \
    --period_len 24 --d_model 8 --e_layers 1 --num_routers 6 --n_heads 2 \
    --dropout 0.0 --pos_dropout 0.2 --predictor_dropout 0.0 \
    --trend_basis learned --trend_rank 6 --gate_init 0.94 \
    --learning_rate 0.001 --lr_mult_backbone 0.98 --lr_mult_gate 156.8 --lr_mult_trend 32.93 \
    --loss huber --huber_delta 0.15 --batch_size 512 --train_epochs 30 --patience 8

done
