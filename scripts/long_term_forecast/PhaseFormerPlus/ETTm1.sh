# PhaseFormer+ on ETTm1: input length 720, horizons 96/192/336/720, three seeds.
# Run from the repository root: bash scripts/long_term_forecast/PhaseFormerPlus/ETTm1.sh

for seed in 2021 2022 2023; do

  python -u run_phaseformer_plus.py \
    --data ETTm1 --seq_len 720 --pred_len 96 --seed $seed \
    --period_len 48 --d_model 8 --e_layers 3 --num_routers 32 --n_heads 1 \
    --dropout 0.05 --pos_dropout 0.0 --predictor_dropout 0.2 \
    --trend_basis legendre --trend_rank 3 --gate_init 0.0014 --shared_gate \
    --learning_rate 0.001 --lr_mult_backbone 6.64 --lr_mult_gate 0.27 --lr_mult_trend 894.2 \
    --loss huber --huber_delta 0.15 --batch_size 256 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data ETTm1 --seq_len 720 --pred_len 192 --seed $seed \
    --period_len 48 --d_model 8 --e_layers 2 --num_routers 2 --n_heads 1 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.1 \
    --trend_basis learned --trend_rank 3 --gate_init 0.95 \
    --learning_rate 0.001 --lr_mult_backbone 10.0 --lr_mult_gate 1000.0 --lr_mult_trend 926.8 \
    --loss huber --huber_delta 0.15 --batch_size 256 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data ETTm1 --seq_len 720 --pred_len 336 --seed $seed \
    --period_len 24 --d_model 8 --e_layers 1 --num_routers 4 --n_heads 1 \
    --dropout 0.05 --pos_dropout 0.0 --predictor_dropout 0.0 \
    --trend_basis learned --trend_rank 3 --gate_init 0.1 \
    --learning_rate 0.001 --lr_mult_backbone 1.05 --lr_mult_gate 1.0 --lr_mult_trend 1.0 \
    --loss huber --huber_delta 0.3 --batch_size 256 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data ETTm1 --seq_len 720 --pred_len 720 --seed $seed \
    --period_len 48 --d_model 8 --e_layers 2 --num_routers 4 --n_heads 4 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.2 \
    --trend_basis learned --trend_rank 1 --gate_init 0.5 \
    --learning_rate 0.001 --lr_mult_backbone 0.68 --lr_mult_gate 0.57 --lr_mult_trend 12.6 \
    --loss huber --huber_delta 0.15 --batch_size 256 --train_epochs 30 --patience 8

done
