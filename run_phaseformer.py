import argparse
import csv
import os
from datetime import datetime

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.loggers import CSVLogger

import config.base_config as config_module
from src.dataset.data_factory import data_provider
from src.dataset.data_info import DATASET_INFO
from src.models.PhaseFormer import PhaseFormer

LOG_ROOT = "./log/training_results"
SUMMARY_CSV = os.path.join(LOG_ROOT, "PhaseFormer", "summary.csv")
SUMMARY_FIELDS = ("dataset", "seq_len", "pred_len", "seed", "test_mse", "test_mae", "log_dir")


class EpochTestCallback(Callback):
    """Reports the test error after every training epoch. Model selection uses the validation loss only."""

    def __init__(self, test_loader):
        super().__init__()
        self.test_loader = test_loader

    def on_train_epoch_end(self, trainer, pl_module):
        was_training = pl_module.training
        pl_module.eval()
        try:
            total_mae = total_mse = 0.0
            num_batches = 0
            with torch.no_grad():
                for batch_idx, batch in enumerate(self.test_loader):
                    device = next(pl_module.parameters()).device
                    if isinstance(batch, (list, tuple)):
                        batch = [b.to(device) if torch.is_tensor(b) else b for b in batch]
                    elif torch.is_tensor(batch):
                        batch = batch.to(device)
                    metrics = pl_module.test_step(batch, batch_idx)
                    if isinstance(metrics, dict):
                        total_mae += float(metrics.get("mae", metrics.get("test_mae", 0.0)))
                        total_mse += float(metrics.get("mse", metrics.get("test_mse", 0.0)))
                    num_batches += 1
            if num_batches > 0:
                mae, mse = total_mae / num_batches, total_mse / num_batches
                print(f"Epoch {trainer.current_epoch + 1} test: MAE={mae:.6f}, MSE={mse:.6f}")
                if trainer.logger:
                    trainer.logger.log_metrics({"epoch_test_mae": mae, "epoch_test_mse": mse},
                                               step=trainer.current_epoch)
        except Exception as e:
            print(f"Epoch test failed: {e}")
        finally:
            if was_training:
                pl_module.train()


class PhaseFormerConfig:
    def __init__(self, args, exp_args):
        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.enc_in = exp_args.model_args.num_variants
        self.period_len = args.period_len

        # required by DefaultPLModule
        self.target_var_index = -1
        self.training_args = exp_args.training_args
        self.dataset_args = exp_args.dataset_args

        self.latent_dim = args.d_model
        self.phase_encoder_hidden = args.encoder_hidden
        self.predictor_hidden = args.predictor_hidden
        self.phase_layers = args.e_layers
        self.phase_attn_heads = args.n_heads
        self.phase_attn_dropout = args.dropout
        self.phase_attn_use_relpos = True
        self.phase_attn_window = None
        self.phase_attention_dim = None
        self.phase_num_routers = args.num_routers
        self.phase_use_pos_embed = args.pos_embed
        self.phase_pos_dropout = 0.0

        self.use_revin = True
        self.revin_affine = False
        self.revin_eps = 1e-5

        self.use_huber_loss = True
        self.huber_delta = args.huber_delta

    def get(self, key, default=None):
        return getattr(self, key, default)


def build_exp_args(args):
    exp_args = config_module.config
    info = DATASET_INFO[args.data]

    exp_args.model_args.model = "PhaseFormer"
    exp_args.model_args.input_len = args.seq_len
    exp_args.dataset_args.var_needed = exp_args.model_args.num_variants = int(info["num_variants"])

    training = exp_args.training_args
    training.itr = 1
    training.ema = False
    training.lr_schedule_config.type = "type3"
    training.loss_func = "mse"
    training.use_huber_loss = True
    training.huber_delta = args.huber_delta
    training.learning_rate = args.learning_rate
    training.train_epochs = args.train_epochs
    training.patience = args.patience
    training.batch_size = args.batch_size

    dataset = exp_args.dataset_args
    dataset.percent = 100
    dataset.data = info["data"]
    dataset.root_path = info["root_path"]
    dataset.data_path = info["data_path"]
    dataset.batch_size = args.batch_size
    dataset.seq_len = args.seq_len
    dataset.pred_len = args.pred_len
    dataset.noisy_ratio = 0.0
    return exp_args


def test_metric(test_results, name):
    if not test_results:
        return None
    results = dict(test_results[0])
    if f"test_{name}" in results:
        return float(results[f"test_{name}"])
    for k, v in results.items():
        if isinstance(k, str) and name in k.lower():
            return float(v)
    return None


def run(args):
    torch.set_float32_matmul_precision("medium")
    exp_args = build_exp_args(args)
    pl.seed_everything(args.seed, workers=True)
    model_config = PhaseFormerConfig(args, exp_args)

    _, train_loader = data_provider(exp_args.dataset_args, "train")
    _, val_loader = data_provider(exp_args.dataset_args, "val")
    _, test_loader = data_provider(exp_args.dataset_args, "test")
    model = PhaseFormer(model_config)

    version = (f"{args.data}-{args.seq_len}-{args.pred_len}-PhaseFormer-p{args.period_len}"
               f"-layers{args.e_layers}-lat{args.d_model}-hid{args.predictor_hidden}-revinTrue"
               f"-routers{args.num_routers}-losshuber-d{args.huber_delta}-seed{args.seed}")
    if os.path.exists(os.path.join(LOG_ROOT, "PhaseFormer", version)):
        version = f"{version}_new_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    logger = CSVLogger(save_dir=LOG_ROOT, name="PhaseFormer", version=version)

    callbacks = [pl.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience)]
    if args.epoch_test:
        callbacks.append(EpochTestCallback(test_loader))

    trainer = pl.Trainer(max_epochs=args.train_epochs, logger=logger, enable_checkpointing=True,
                         callbacks=callbacks, devices=[0], enable_progress_bar=True,
                         log_every_n_steps=1, deterministic=True)
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    test_results = trainer.test(model, dataloaders=test_loader)

    row = {"dataset": args.data, "seq_len": args.seq_len, "pred_len": args.pred_len, "seed": args.seed,
           "test_mse": test_metric(test_results, "mse"), "test_mae": test_metric(test_results, "mae"),
           "log_dir": logger.log_dir}
    os.makedirs(os.path.dirname(SUMMARY_CSV), exist_ok=True)
    new_file = not os.path.exists(SUMMARY_CSV)
    with open(SUMMARY_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    print(f"{args.data} {args.seq_len}->{args.pred_len} seed {args.seed}: "
          f"MSE={row['test_mse']}, MAE={row['test_mae']}")
    return row


def summarize():
    if not os.path.exists(SUMMARY_CSV):
        print(f"No results found at {SUMMARY_CSV}")
        return
    with open(SUMMARY_CSV) as f:
        rows = list(csv.DictReader(f))
    print(f"{'dataset':<12}{'L':>5}{'H':>5}{'seed':>6}{'MSE':>10}{'MAE':>10}")
    for r in rows:
        mse = f"{float(r['test_mse']):.4f}" if r["test_mse"] else "-"
        mae = f"{float(r['test_mae']):.4f}" if r["test_mae"] else "-"
        print(f"{r['dataset']:<12}{r['seq_len']:>5}{r['pred_len']:>5}{r['seed']:>6}{mse:>10}{mae:>10}")


def build_parser():
    parser = argparse.ArgumentParser(description="PhaseFormer long-term forecasting")
    # data
    parser.add_argument("--data", choices=sorted(DATASET_INFO), help="dataset name")
    parser.add_argument("--seq_len", type=int, default=720, help="input length")
    parser.add_argument("--pred_len", type=int, help="forecast horizon")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--summary", action="store_true", help="print the collected results and exit")
    # model
    parser.add_argument("--period_len", type=int, default=24, help="phase length")
    parser.add_argument("--d_model", type=int, default=8, help="latent width")
    parser.add_argument("--e_layers", type=int, default=1, help="routing layers")
    parser.add_argument("--num_routers", type=int, default=8, help="number of routers")
    parser.add_argument("--n_heads", type=int, default=1, help="attention heads")
    parser.add_argument("--encoder_hidden", type=int, default=32, help="hidden width of the phase encoder")
    parser.add_argument("--predictor_hidden", type=int, default=64, help="hidden width of the predictor")
    parser.add_argument("--dropout", type=float, default=0.1, help="attention dropout")
    parser.add_argument("--no_pos_embed", dest="pos_embed", action="store_false",
                        help="disable phase position embedding")
    # optimization
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--huber_delta", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--train_epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--no_epoch_test", dest="epoch_test", action="store_false",
                        help="do not report the test error after every epoch")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.summary:
        summarize()
        return
    if args.data is None or args.pred_len is None:
        parser.error("--data and --pred_len are required unless --summary is given")
    run(args)


if __name__ == "__main__":
    main()
