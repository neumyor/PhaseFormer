# PhaseFormer+ on ETTh1: input length 720, horizons 96/192/336/720, three seeds.
# Run from the repository root: bash scripts/long_term_forecast/PhaseFormerPlus/ETTh1.sh

for seed in 2021 2022 2023; do

  python -u run_phaseformer_plus.py \
    --data ETTh1 --seq_len 720 --pred_len 96 --seed $seed \
    --period_len 24 --d_model 6 --e_layers 3 --num_routers 8 --n_heads 1 \
    --dropout 0.2 --pos_dropout 0.0 --predictor_dropout 0.2 \
    --trend_basis legendre --trend_rank 4 --gate_init 0.96 --shared_gate \
    --learning_rate 0.001 --lr_mult_backbone 7.73 --lr_mult_gate 149.1 --lr_mult_trend 10.35 \
    --loss huber --huber_delta 0.15 --batch_size 256 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data ETTh1 --seq_len 720 --pred_len 192 --seed $seed \
    --period_len 24 --d_model 4 --e_layers 3 --num_routers 6 --n_heads 1 \
    --dropout 0.05 --pos_dropout 0.0 --predictor_dropout 0.2 \
    --trend_basis legendre --trend_rank 2 --gate_init 0.14 \
    --learning_rate 0.001 --lr_mult_backbone 10.0 --lr_mult_gate 0.48 --lr_mult_trend 20.3 \
    --loss huber --huber_delta 0.15 --batch_size 256 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data ETTh1 --seq_len 720 --pred_len 336 --seed $seed \
    --period_len 24 --d_model 8 --e_layers 1 --num_routers 2 --n_heads 1 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.2 \
    --trend_basis legendre --trend_rank 2 --gate_init 0.5 --shared_gate \
    --learning_rate 0.001 --lr_mult_backbone 3.32 --lr_mult_gate 0.1 --lr_mult_trend 2.0 \
    --loss huber --huber_delta 0.15 --batch_size 256 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data ETTh1 --seq_len 720 --pred_len 720 --seed $seed \
    --period_len 24 --d_model 64 --e_layers 3 --num_routers 16 --n_heads 4 \
    --dropout 0.0 --pos_dropout 0.0 --predictor_dropout 0.0 \
    --trend_basis legendre --trend_rank 3 --gate_init 0.0001 --shared_gate \
    --learning_rate 0.001 --lr_mult_backbone 0.1 --lr_mult_gate 0.03 --lr_mult_trend 0.03 \
    --loss huber --huber_delta 0.3 --batch_size 256 --train_epochs 30 --patience 14

done
