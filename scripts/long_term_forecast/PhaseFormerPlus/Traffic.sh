# PhaseFormer+ on Traffic: input length 720, horizons 96/192/336/720, three seeds.
# Run from the repository root: bash scripts/long_term_forecast/PhaseFormerPlus/Traffic.sh

for seed in 2021 2022 2023; do

  python -u run_phaseformer_plus.py \
    --data Traffic --seq_len 720 --pred_len 96 --seed $seed \
    --period_len 24 --d_model 32 --e_layers 1 --num_routers 1 --n_heads 8 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.0 --no_pos_embed \
    --trend_basis legendre --trend_rank 3 --gate_init 0.87 --shared_gate \
    --learning_rate 0.001 --lr_mult_backbone 2.06 --lr_mult_gate 0.03 --lr_mult_trend 0.037 \
    --loss huber --huber_delta 1.0 --batch_size 8 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data Traffic --seq_len 720 --pred_len 192 --seed $seed \
    --period_len 12 --d_model 128 --e_layers 1 --num_routers 4 --n_heads 4 \
    --dropout 0.2 --pos_dropout 0.0 --predictor_dropout 0.0 --revin_affine \
    --trend_basis learned --trend_rank 3 --gate_init 0.0001 --shared_gate \
    --learning_rate 0.001 --lr_mult_backbone 0.3 --lr_mult_gate 0.032 --lr_mult_trend 1.56 \
    --loss huber --huber_delta 1.0 --batch_size 8 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data Traffic --seq_len 720 --pred_len 336 --seed $seed \
    --period_len 24 --d_model 128 --e_layers 1 --num_routers 2 --n_heads 4 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.0 \
    --trend_basis legendre --trend_rank 3 --gate_init 0.9957 --shared_gate \
    --learning_rate 0.001 --lr_mult_backbone 0.37 --lr_mult_gate 4.35 --lr_mult_trend 8.06 \
    --loss huber --huber_delta 1.0 --batch_size 8 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data Traffic --seq_len 720 --pred_len 720 --seed $seed \
    --period_len 12 --d_model 128 --e_layers 1 --num_routers 4 --n_heads 4 \
    --dropout 0.3 --pos_dropout 0.0 --predictor_dropout 0.0 \
    --trend_basis legendre --trend_rank 3 --gate_init 0.9931 --shared_gate \
    --learning_rate 0.001 --lr_mult_backbone 0.6 --lr_mult_gate 0.97 --lr_mult_trend 1.87 \
    --loss huber --huber_delta 1.0 --batch_size 8 --train_epochs 30 --patience 8

done
