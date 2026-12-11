DEFAULTS = dict(
    period_len=24,
    latent_dim=8,
    phase_num_routers=4,
    layers=1,
    phase_attn_heads=4,
    trend_basis='legendre',
    trend_rank=3,
    shared_gate=False,
    phase_attn_dropout=0.1,
    phase_use_pos_embed=True,
    phase_pos_dropout=0.0,
    predictor_dropout=0.0,
    revin_affine=False,
    learning_rate=0.001,
    loss='huber',
    huber_delta=0.15,
    train_epochs=30,
    patience=8,
)


DATASETS = {
    'ETTh1': dict(phase_num_routers=8, layers=3, phase_attn_heads=1, trend_rank=2, shared_gate=True, predictor_dropout=0.2, batch_size=256),
    'ETTh2': dict(phase_num_routers=6, phase_attn_heads=1, trend_basis='learned', trend_rank=2, batch_size=256),
    'ETTm1': dict(period_len=48, layers=2, phase_attn_heads=1, trend_basis='learned', predictor_dropout=0.2, batch_size=256),
    'ETTm2': dict(period_len=48, phase_num_routers=2, phase_attn_heads=2, trend_basis='learned', trend_rank=6, phase_attn_dropout=0.0, revin_affine=True, batch_size=256),
    'Electricity': dict(latent_dim=16, batch_size=64, huber_delta=1.0),
    'Traffic': dict(latent_dim=128, shared_gate=True, batch_size=8, huber_delta=1.0),
    'Weather': dict(period_len=8, phase_num_routers=2, layers=2, phase_attn_heads=1, phase_attn_dropout=0.05, batch_size=64),
    'Solar': dict(period_len=48, latent_dim=128, trend_basis='learned', batch_size=16, huber_delta=1.0),
    'MDense': dict(latent_dim=128, batch_size=64, huber_delta=0.3),
}


HORIZONS = {
    ('ETTh1', 96): dict(latent_dim=6, trend_rank=4, phase_attn_dropout=0.2),
    ('ETTh1', 192): dict(latent_dim=4, phase_num_routers=6, shared_gate=False, phase_attn_dropout=0.05),
    ('ETTh1', 336): dict(phase_num_routers=2, layers=1),
    ('ETTh1', 720): dict(latent_dim=64, phase_num_routers=16, phase_attn_heads=4, trend_rank=3, phase_attn_dropout=0.0, predictor_dropout=0.0, huber_delta=0.3, patience=14),

    ('ETTh2', 96): dict(latent_dim=6, phase_num_routers=8, predictor_dropout=0.1, revin_affine=True),
    ('ETTh2', 192): dict(trend_rank=1, predictor_dropout=0.2, revin_affine=True),
    ('ETTh2', 336): dict(phase_num_routers=4, phase_attn_heads=4, trend_basis='legendre', trend_rank=8, shared_gate=True, phase_attn_dropout=0.0, phase_pos_dropout=0.2, batch_size=128, learning_rate=0.0003, loss='mse'),
    ('ETTh2', 720): dict(phase_attn_heads=2, trend_rank=6, phase_attn_dropout=0.0, phase_pos_dropout=0.2, batch_size=512),

    ('ETTm1', 96): dict(phase_num_routers=32, layers=3, trend_basis='legendre', shared_gate=True, phase_attn_dropout=0.05),
    ('ETTm1', 192): dict(phase_num_routers=2, predictor_dropout=0.1),
    ('ETTm1', 336): dict(period_len=24, layers=1, phase_attn_dropout=0.05, predictor_dropout=0.0, huber_delta=0.3),
    ('ETTm1', 720): dict(phase_attn_heads=4, trend_rank=1),

    ('ETTm2', 96): dict(trend_rank=4, shared_gate=True, phase_pos_dropout=0.1, learning_rate=0.0003, huber_delta=0.3),
    ('ETTm2', 192): dict(phase_attn_heads=1, trend_rank=3, phase_pos_dropout=0.1, predictor_dropout=0.1),
    ('ETTm2', 336): dict(period_len=24, phase_num_routers=12, trend_basis='legendre', phase_attn_dropout=0.2, revin_affine=False),
    ('ETTm2', 720): dict(period_len=16, phase_attn_heads=1, shared_gate=True, phase_attn_dropout=0.3, predictor_dropout=0.1, huber_delta=0.3),

    ('Electricity', 96): dict(),
    ('Electricity', 192): dict(phase_num_routers=6, layers=2),
    ('Electricity', 336): dict(),
    ('Electricity', 720): dict(latent_dim=128, huber_delta=0.5),

    ('Traffic', 96): dict(latent_dim=32, phase_num_routers=1, phase_attn_heads=8, phase_use_pos_embed=False),
    ('Traffic', 192): dict(period_len=12, trend_basis='learned', phase_attn_dropout=0.2, revin_affine=True),
    ('Traffic', 336): dict(phase_num_routers=2),
    ('Traffic', 720): dict(period_len=12, phase_attn_dropout=0.3),

    ('Weather', 96): dict(phase_num_routers=4, layers=3, learning_rate=0.0003),
    ('Weather', 192): dict(phase_attn_heads=8, phase_attn_dropout=0.0),
    ('Weather', 336): dict(period_len=16, phase_num_routers=8, huber_delta=0.3),
    ('Weather', 720): dict(period_len=36, layers=1, phase_attn_heads=2, trend_basis='learned', phase_attn_dropout=0.1),

    ('Solar', 96): dict(latent_dim=24, phase_num_routers=1, phase_attn_dropout=0.05, phase_use_pos_embed=False, revin_affine=True),
    ('Solar', 192): dict(phase_attn_heads=8, trend_basis='legendre', shared_gate=True, revin_affine=True),
    ('Solar', 336): dict(shared_gate=True, predictor_dropout=0.1),
    ('Solar', 720): dict(),

    ('MDense', 96): dict(period_len=12, latent_dim=64, layers=2, trend_basis='learned', trend_rank=4, phase_use_pos_embed=False, predictor_dropout=0.1),
    ('MDense', 192): dict(phase_num_routers=6, phase_attn_heads=8, shared_gate=True, phase_attn_dropout=0.05, phase_pos_dropout=0.1, predictor_dropout=0.1, huber_delta=0.15),
    ('MDense', 336): dict(phase_num_routers=2, revin_affine=True),
    ('MDense', 720): dict(phase_num_routers=1, trend_basis='learned', phase_pos_dropout=0.1),
}


FUSION_AND_LR = {
    ('ETTh1', 96):        (0.95609, 7.731, 149.1, 10.35),
    ('ETTh1', 192):       (0.14183, 10.0, 0.4801, 20.3),
    ('ETTh1', 336):       (0.97993, 3.32, 2018.0, 5.082),
    ('ETTh1', 720):       (0.0001, 0.1, 0.03, 0.03),
    ('ETTh2', 96):        (0.00023, 1.308, 2.342, 0.9538),
    ('ETTh2', 192):       (0.01203, 1.922, 3.12, 0.2548),
    ('ETTh2', 336):       (0.65814, 0.7703, 102.1, 4.778),
    ('ETTh2', 720):       (0.93861, 0.9831, 156.8, 32.93),
    ('ETTm1', 96):        (0.00138, 6.638, 0.27, 894.2),
    ('ETTm1', 192):       (0.94569, 10.0, 1000.0, 926.8),
    ('ETTm1', 336):       (0.1, 1.054, 1.0, 1.0),
    ('ETTm1', 720):       (0.5, 0.6783, 0.5715, 12.6),
    ('ETTm2', 96):        (0.00211, 6.44, 0.1294, 10.17),
    ('ETTm2', 192):       (0.18333, 1.726, 2.357, 0.5149),
    ('ETTm2', 336):       (0.1717, 0.3091, 0.7002, 0.4273),
    ('ETTm2', 720):       (0.00482, 4.326, 24.05, 160.1),
    ('Electricity', 96):  (0.73154, 7.356, 136.0, 0.1175),
    ('Electricity', 192): (0.41407, 5.376, 0.3131, 2.851),
    ('Electricity', 336): (0.41407, 5.376, 0.3131, 2.851),
    ('Electricity', 720): (0.2, 1.0, 1.543, 2.5),
    ('Traffic', 96):      (0.86673, 2.062, 0.03, 0.0369),
    ('Traffic', 192):     (0.0001, 0.3, 0.03188, 1.56),
    ('Traffic', 336):     (0.99575, 0.3687, 4.345, 8.063),
    ('Traffic', 720):     (0.9931, 0.6044, 0.9746, 1.868),
    ('Weather', 96):      (0.999, 4.598, 130.7, 105.4),
    ('Weather', 192):     (0.99566, 2.384, 144.8, 6.403),
    ('Weather', 336):     (0.0001, 2.538, 253.3, 0.3576),
    ('Weather', 720):     (0.27415, 0.3337, 9.942, 0.004166),
    ('Solar', 96):        (0.1951, 0.1866, 0.0341, 0.03),
    ('Solar', 192):       (0.0001, 0.1, 0.1, 1.0),
    ('Solar', 336):       (0.0001, 0.15, 0.1, 1.0),
    ('Solar', 720):       (0.0011, 0.15, 0.1, 1.0),
    ('MDense', 96):       (0.01447, 1.09, 285.9, 160.8),
    ('MDense', 192):      (0.0001, 0.1968, 0.1949, 0.7457),
    ('MDense', 336):      (0.99762, 0.3687, 0.9367, 8.063),
    ('MDense', 720):      (0.99797, 2.544, 0.7049, 0.4636),
}


def get_config(dataset, horizon):
    gate_init, backbone, gate, trend = FUSION_AND_LR[(dataset, horizon)]
    return {**DEFAULTS, **DATASETS[dataset], **HORIZONS[(dataset, horizon)], "gate_init": gate_init,
            "lr_mult": {"backbone": backbone, "gate": gate, "trend": trend}}
