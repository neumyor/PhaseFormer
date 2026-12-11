# PhaseFormer+ on Weather: input length 720, horizons 96/192/336/720, three seeds.
# Run from the repository root: bash scripts/long_term_forecast/PhaseFormerPlus/Weather.sh

for seed in 2021 2022 2023; do

  python -u run_phaseformer_plus.py \
    --data Weather --seq_len 720 --pred_len 96 --seed $seed \
    --period_len 8 --d_model 8 --e_layers 3 --num_routers 4 --n_heads 1 \
    --dropout 0.05 --pos_dropout 0.0 --predictor_dropout 0.0 \
    --trend_basis legendre --trend_rank 3 --gate_init 0.999 \
    --learning_rate 0.0003 --lr_mult_backbone 4.6 --lr_mult_gate 130.7 --lr_mult_trend 105.4 \
    --loss huber --huber_delta 0.15 --batch_size 64 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data Weather --seq_len 720 --pred_len 192 --seed $seed \
    --period_len 8 --d_model 8 --e_layers 2 --num_routers 2 --n_heads 8 \
    --dropout 0.0 --pos_dropout 0.0 --predictor_dropout 0.0 \
    --trend_basis legendre --trend_rank 3 --gate_init 0.9957 \
    --learning_rate 0.001 --lr_mult_backbone 2.38 --lr_mult_gate 144.8 --lr_mult_trend 6.4 \
    --loss huber --huber_delta 0.15 --batch_size 64 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data Weather --seq_len 720 --pred_len 336 --seed $seed \
    --period_len 16 --d_model 8 --e_layers 2 --num_routers 8 --n_heads 1 \
    --dropout 0.05 --pos_dropout 0.0 --predictor_dropout 0.0 \
    --trend_basis legendre --trend_rank 3 --gate_init 0.0001 \
    --learning_rate 0.001 --lr_mult_backbone 2.54 --lr_mult_gate 253.3 --lr_mult_trend 0.36 \
    --loss huber --huber_delta 0.3 --batch_size 64 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data Weather --seq_len 720 --pred_len 720 --seed $seed \
    --period_len 36 --d_model 8 --e_layers 1 --num_routers 2 --n_heads 2 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.0 \
    --trend_basis learned --trend_rank 3 --gate_init 0.27 \
    --learning_rate 0.001 --lr_mult_backbone 0.33 --lr_mult_gate 9.94 --lr_mult_trend 0.0042 \
    --loss huber --huber_delta 0.15 --batch_size 64 --train_epochs 30 --patience 8

done
