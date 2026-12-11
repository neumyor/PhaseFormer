# PhaseFormer+ on ETTm2: input length 720, horizons 96/192/336/720, three seeds.
# Run from the repository root: bash scripts/long_term_forecast/PhaseFormerPlus/ETTm2.sh

for seed in 2021 2022 2023; do

  python -u run_phaseformer_plus.py \
    --data ETTm2 --seq_len 720 --pred_len 96 --seed $seed \
    --period_len 48 --d_model 8 --e_layers 1 --num_routers 2 --n_heads 2 \
    --dropout 0.0 --pos_dropout 0.1 --predictor_dropout 0.0 --revin_affine \
    --trend_basis learned --trend_rank 4 --gate_init 0.0021 --shared_gate \
    --learning_rate 0.0003 --lr_mult_backbone 6.44 --lr_mult_gate 0.13 --lr_mult_trend 10.17 \
    --loss huber --huber_delta 0.3 --batch_size 256 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data ETTm2 --seq_len 720 --pred_len 192 --seed $seed \
    --period_len 48 --d_model 8 --e_layers 1 --num_routers 2 --n_heads 1 \
    --dropout 0.0 --pos_dropout 0.1 --predictor_dropout 0.1 --revin_affine \
    --trend_basis learned --trend_rank 3 --gate_init 0.18 \
    --learning_rate 0.001 --lr_mult_backbone 1.73 --lr_mult_gate 2.36 --lr_mult_trend 0.51 \
    --loss huber --huber_delta 0.15 --batch_size 256 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data ETTm2 --seq_len 720 --pred_len 336 --seed $seed \
    --period_len 24 --d_model 8 --e_layers 1 --num_routers 12 --n_heads 2 \
    --dropout 0.2 --pos_dropout 0.0 --predictor_dropout 0.0 \
    --trend_basis legendre --trend_rank 6 --gate_init 0.17 \
    --learning_rate 0.001 --lr_mult_backbone 0.31 --lr_mult_gate 0.7 --lr_mult_trend 0.43 \
    --loss huber --huber_delta 0.15 --batch_size 256 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data ETTm2 --seq_len 720 --pred_len 720 --seed $seed \
    --period_len 16 --d_model 8 --e_layers 1 --num_routers 2 --n_heads 1 \
    --dropout 0.3 --pos_dropout 0.0 --predictor_dropout 0.1 --revin_affine \
    --trend_basis learned --trend_rank 6 --gate_init 0.0048 --shared_gate \
    --learning_rate 0.001 --lr_mult_backbone 4.33 --lr_mult_gate 24.05 --lr_mult_trend 160.1 \
    --loss huber --huber_delta 0.3 --batch_size 256 --train_epochs 30 --patience 8

done
