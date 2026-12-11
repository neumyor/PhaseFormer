import argparse
import json
import os
import warnings
from pathlib import Path
from statistics import mean

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch import nn
from torch.utils.data import DataLoader

from config.phaseformer_plus import get_config
from src.dataset.data_factory import data_dict
from src.dataset.data_info import DATASET_INFO
from src.models.PhaseFormerPlus import PhaseFormerPlus

SEQ_LEN = 720
SEEDS = (2021, 2022, 2023)
ORDER = ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Electricity", "Traffic", "Weather", "Solar", "MDense")
HORIZONS = (96, 192, 336, 720)
warnings.filterwarnings("ignore", ".*does not have many workers.*")


def make_loader(dataset, split, horizon, batch_size):
    info = DATASET_INFO[dataset]
    data = data_dict[info["data"]](
        root_path=info["root_path"], data_path=info["data_path"], flag=split, size=[SEQ_LEN, 0, horizon],
        features="M", target="OT", timeenc=1, freq="h", percent=100, var_needed=info["num_variants"])
    train = split == "train"
    return DataLoader(data, batch_size=batch_size, shuffle=train, drop_last=train, num_workers=0)


class PhaseFormerPlusConfig:
    def __init__(self, dataset, horizon, best_config):
        self.seq_len = SEQ_LEN
        self.pred_len = horizon
        self.enc_in = DATASET_INFO[dataset]["num_variants"]
        self.period_len = best_config["period_len"]
        self.latent_dim = best_config["latent_dim"]
        self.phase_layers = best_config["layers"]
        self.phase_num_routers = best_config["phase_num_routers"]
        self.phase_attn_heads = best_config["phase_attn_heads"]
        self.phase_attn_dropout = best_config["phase_attn_dropout"]
        self.phase_use_pos_embed = best_config["phase_use_pos_embed"]
        self.phase_pos_dropout = best_config["phase_pos_dropout"]
        self.predictor_dropout = best_config["predictor_dropout"]
        self.revin_affine = best_config["revin_affine"]
        self.trend_basis = best_config["trend_basis"]
        self.trend_rank = best_config["trend_rank"]
        self.shared_gate = best_config["shared_gate"]
        self.gate_init = best_config["gate_init"]


class Forecaster(pl.LightningModule):
    def __init__(self, model, best_config):
        super().__init__()
        self.model = model
        self.best_config = best_config
        loss = best_config["loss"]
        self.criterion = nn.HuberLoss(delta=best_config["huber_delta"]) if loss == "huber" else nn.MSELoss()

    def forward(self, x):
        return self.model(x)

    def step(self, batch):
        x, y = batch[0].float(), batch[1].float()
        return self.criterion(self(x), y)

    def training_step(self, batch, batch_idx):
        loss = self.step(batch)
        self.log("train_loss", loss, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        self.log("val_loss", self.step(batch), on_epoch=True)

    def configure_optimizers(self):
        groups = {"backbone": [], "gate": [], "trend": []}
        for name, p in self.model.named_parameters():
            if name.startswith(("level_gate", "shape_gate")):
                groups["gate"].append(p)
            elif name.startswith("trend_"):
                groups["trend"].append(p)
            else:
                groups["backbone"].append(p)
        lr, mult = self.best_config["learning_rate"], self.best_config["lr_mult"]
        return torch.optim.Adam([{"params": v, "lr": lr * mult[k]} for k, v in groups.items() if v])


@torch.no_grad()
def evaluate(module, loader, device):
    module.eval()
    se = ae = n = 0.0
    for batch in loader:
        x, y = batch[0].float().to(device), batch[1].float().to(device)
        err = module(x) - y
        se += err.square().sum().item()
        ae += err.abs().sum().item()
        n += err.numel()
    return se / n, ae / n


def run(dataset, horizon, seed, out):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("medium")
    best_config = get_config(dataset, horizon)
    pl.seed_everything(seed, workers=True)
    model = PhaseFormerPlus(PhaseFormerPlusConfig(dataset, horizon, best_config))
    loaders = {s: make_loader(dataset, s, horizon, best_config["batch_size"]) for s in ("train", "val", "test")}
    module = Forecaster(model, best_config)
    checkpoint = ModelCheckpoint(dirpath=out, filename="best", monitor="val_loss", mode="min", save_top_k=1)
    trainer = pl.Trainer(max_epochs=best_config["train_epochs"], logger=False, enable_checkpointing=True,
                         callbacks=[EarlyStopping(monitor="val_loss", patience=best_config["patience"]), checkpoint],
                         accelerator="auto", devices=1, enable_progress_bar=False, enable_model_summary=False,
                         deterministic=True)
    pl.seed_everything(seed, workers=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    module.to(device).train()
    trainer.fit(module, train_dataloaders=loaders["train"], val_dataloaders=loaders["val"])
    state = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)["state_dict"]
    module.load_state_dict(state)
    module.to(device)
    val_mse, val_mae = evaluate(module, loaders["val"], device)
    test_mse, test_mae = evaluate(module, loaders["test"], device)
    result = {"dataset": dataset, "horizon": horizon, "seed": seed, "epochs": trainer.current_epoch,
              "val_mse": val_mse, "val_mae": val_mae, "test_mse": test_mse, "test_mae": test_mae}
    (Path(out) / "result.json").write_text(json.dumps(result, indent=1))
    return result


def summarize(root):
    runs = {}
    for path in Path(root).glob("*/*/result.json"):
        r = json.loads(path.read_text())
        runs.setdefault((r["dataset"], r["horizon"]), []).append(r)
    print(f"{'dataset':<12}{'H':>5}{'seeds':>7}{'MSE':>9}{'MAE':>9}")
    for dataset in ORDER:
        rows = []
        for horizon in HORIZONS:
            rs = runs.get((dataset, horizon))
            if rs:
                rows.append((mean(r["test_mse"] for r in rs), mean(r["test_mae"] for r in rs)))
                print(f"{dataset:<12}{horizon:>5}{len(rs):>7}{rows[-1][0]:>9.4f}{rows[-1][1]:>9.4f}")
        if len(rows) == len(HORIZONS):
            print(f"{dataset:<12}{'avg':>5}{'':>7}{mean(r[0] for r in rows):>9.3f}{mean(r[1] for r in rows):>9.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset")
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--out", default="./log/phaseformer_plus")
    args = parser.parse_args()
    if args.summary:
        summarize(args.out)
        return
    if args.all:
        jobs = [(d, h, s) for d in ORDER for h in HORIZONS for s in SEEDS]
    else:
        seeds = [args.seed] if args.seed else SEEDS
        jobs = [(args.dataset, args.horizon, s) for s in seeds]
    for dataset, horizon, seed in jobs:
        out = Path(args.out) / f"{dataset}_{horizon}" / str(seed)
        out.mkdir(parents=True, exist_ok=True)
        print(json.dumps(run(dataset, horizon, seed, str(out))), flush=True)
    summarize(args.out)


if __name__ == "__main__":
    main()
