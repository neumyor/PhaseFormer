# PhaseFormer+ on MDense: input length 720, horizons 96/192/336/720, three seeds.
# Run from the repository root: bash scripts/long_term_forecast/PhaseFormerPlus/MDense.sh

for seed in 2021 2022 2023; do

  python -u run_phaseformer_plus.py \
    --data MDense --seq_len 720 --pred_len 96 --seed $seed \
    --period_len 12 --d_model 64 --e_layers 2 --num_routers 4 --n_heads 4 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.1 --no_pos_embed \
    --trend_basis learned --trend_rank 4 --gate_init 0.014 \
    --learning_rate 0.001 --lr_mult_backbone 1.09 --lr_mult_gate 285.9 --lr_mult_trend 160.8 \
    --loss huber --huber_delta 0.3 --batch_size 64 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data MDense --seq_len 720 --pred_len 192 --seed $seed \
    --period_len 24 --d_model 128 --e_layers 1 --num_routers 6 --n_heads 8 \
    --dropout 0.05 --pos_dropout 0.1 --predictor_dropout 0.1 \
    --trend_basis legendre --trend_rank 3 --gate_init 0.0001 --shared_gate \
    --learning_rate 0.001 --lr_mult_backbone 0.2 --lr_mult_gate 0.19 --lr_mult_trend 0.75 \
    --loss huber --huber_delta 0.15 --batch_size 64 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data MDense --seq_len 720 --pred_len 336 --seed $seed \
    --period_len 24 --d_model 128 --e_layers 1 --num_routers 2 --n_heads 4 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.0 --revin_affine \
    --trend_basis legendre --trend_rank 3 --gate_init 0.9976 \
    --learning_rate 0.001 --lr_mult_backbone 0.37 --lr_mult_gate 0.94 --lr_mult_trend 8.06 \
    --loss huber --huber_delta 0.3 --batch_size 64 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data MDense --seq_len 720 --pred_len 720 --seed $seed \
    --period_len 24 --d_model 128 --e_layers 1 --num_routers 1 --n_heads 4 \
    --dropout 0.1 --pos_dropout 0.1 --predictor_dropout 0.0 \
    --trend_basis learned --trend_rank 3 --gate_init 0.998 \
    --learning_rate 0.001 --lr_mult_backbone 2.54 --lr_mult_gate 0.7 --lr_mult_trend 0.46 \
    --loss huber --huber_delta 0.3 --batch_size 64 --train_epochs 30 --patience 8

done
