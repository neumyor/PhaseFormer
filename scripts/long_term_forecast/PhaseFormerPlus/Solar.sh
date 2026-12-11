# PhaseFormer+ on Solar: input length 720, horizons 96/192/336/720, three seeds.
# Run from the repository root: bash scripts/long_term_forecast/PhaseFormerPlus/Solar.sh

for seed in 2021 2022 2023; do

  python -u run_phaseformer_plus.py \
    --data Solar --seq_len 720 --pred_len 96 --seed $seed \
    --period_len 48 --d_model 24 --e_layers 1 --num_routers 1 --n_heads 4 \
    --dropout 0.05 --pos_dropout 0.0 --predictor_dropout 0.0 --no_pos_embed --revin_affine \
    --trend_basis learned --trend_rank 3 --gate_init 0.2 \
    --learning_rate 0.001 --lr_mult_backbone 0.19 --lr_mult_gate 0.034 --lr_mult_trend 0.03 \
    --loss huber --huber_delta 1.0 --batch_size 16 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data Solar --seq_len 720 --pred_len 192 --seed $seed \
    --period_len 48 --d_model 128 --e_layers 1 --num_routers 4 --n_heads 8 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.0 --revin_affine \
    --trend_basis legendre --trend_rank 3 --gate_init 0.0001 --shared_gate \
    --learning_rate 0.001 --lr_mult_backbone 0.1 --lr_mult_gate 0.1 --lr_mult_trend 1.0 \
    --loss huber --huber_delta 1.0 --batch_size 16 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data Solar --seq_len 720 --pred_len 336 --seed $seed \
    --period_len 48 --d_model 128 --e_layers 1 --num_routers 4 --n_heads 4 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.1 \
    --trend_basis learned --trend_rank 3 --gate_init 0.0001 --shared_gate \
    --learning_rate 0.001 --lr_mult_backbone 0.15 --lr_mult_gate 0.1 --lr_mult_trend 1.0 \
    --loss huber --huber_delta 1.0 --batch_size 16 --train_epochs 30 --patience 8

  python -u run_phaseformer_plus.py \
    --data Solar --seq_len 720 --pred_len 720 --seed $seed \
    --period_len 48 --d_model 128 --e_layers 1 --num_routers 4 --n_heads 4 \
    --dropout 0.1 --pos_dropout 0.0 --predictor_dropout 0.0 \
    --trend_basis learned --trend_rank 3 --gate_init 0.0011 \
    --learning_rate 0.001 --lr_mult_backbone 0.15 --lr_mult_gate 0.1 --lr_mult_trend 1.0 \
    --loss huber --huber_delta 1.0 --batch_size 16 --train_epochs 30 --patience 8

done
