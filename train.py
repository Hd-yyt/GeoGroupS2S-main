import argparse
import os
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch import loggers as pl_loggers
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, StochasticWeightAveraging
import torch
import yaml

from geogroups2s import training

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
torch.set_float32_matmul_precision('high')
pl.seed_everything(42)


def resolve_resume_checkpoint(log_dir: Path, explicit_ckpt=None):
    if explicit_ckpt:
        return explicit_ckpt

    checkpoint_roots = sorted(log_dir.glob('lightning_logs/version_*/checkpoints'))
    candidates = []
    for checkpoint_root in checkpoint_roots:
        candidates.extend(checkpoint_root.glob('*.ckpt'))

    if not candidates:
        return None

    latest = max(candidates, key=lambda path: path.stat().st_mtime)
    return str(latest)


def main(args):
    with open(args.config_filepath, 'r', encoding='utf-8') as config_filepath:
        hyperparams = yaml.load(config_filepath, Loader=yaml.FullLoader)

    model_args = hyperparams['model_args']
    data_args = hyperparams['data_args']
    trainer_args = hyperparams.get('trainer_args', {})
    seed = model_args.get('seed', 42)
    pl.seed_everything(seed)
    baseline = training.S2SBenchmarkModel(model_args=model_args, data_args=data_args)

    accelerator = trainer_args.get('accelerator', 'gpu' if torch.cuda.is_available() else 'cpu')
    devices = trainer_args.get('devices', 1)
    precision = trainer_args.get('precision', '16-mixed' if accelerator == 'gpu' else '32')
    log_dir = Path('logs') / model_args['model_name']
    tb_logger = pl_loggers.TensorBoardLogger(save_dir=log_dir)
    checkpoint_callback = ModelCheckpoint(monitor='val_loss', mode='min', save_top_k=1, save_last=True)
    callbacks = [checkpoint_callback]
    if trainer_args.get('early_stop', False):
        callbacks.append(
            EarlyStopping(
                monitor=trainer_args.get('early_stop_monitor', 'val_loss'),
                mode=trainer_args.get('early_stop_mode', 'min'),
                patience=trainer_args.get('early_stop_patience', 4),
                min_delta=trainer_args.get('early_stop_min_delta', 0.0),
                check_finite=trainer_args.get('early_stop_check_finite', True),
                verbose=True,
            )
        )
    if trainer_args.get('use_swa', False):
        callbacks.append(
            StochasticWeightAveraging(
                swa_lrs=trainer_args.get('swa_lrs', model_args['learning_rate'] / 4),
                swa_epoch_start=trainer_args.get('swa_epoch_start', 0.75),
                annealing_epochs=trainer_args.get('swa_annealing_epochs', 3),
            )
        )
    resume_ckpt = resolve_resume_checkpoint(log_dir, args.resume_from_checkpoint)

    trainer = pl.Trainer(
        devices=devices,
        accelerator=accelerator,
        max_epochs=model_args['epochs'],
        logger=tb_logger,
        callbacks=callbacks,
        precision=precision,
        gradient_clip_val=trainer_args.get('gradient_clip_val', 0.5),
        log_every_n_steps=trainer_args.get('log_every_n_steps', 1),
        num_sanity_val_steps=trainer_args.get('num_sanity_val_steps', 0),
        benchmark=trainer_args.get('benchmark', True),
        check_val_every_n_epoch=trainer_args.get('check_val_every_n_epoch', 2),
    )

    if args.test_only:
        test_ckpt = args.test_checkpoint or resume_ckpt or 'best'
        trainer.test(baseline, ckpt_path=test_ckpt)
        return

    trainer.fit(baseline, ckpt_path=resume_ckpt)
    best_ckpt = checkpoint_callback.best_model_path
    if best_ckpt:
        trainer.test(baseline, ckpt_path=best_ckpt)
    elif resume_ckpt:
        trainer.test(baseline, ckpt_path=resume_ckpt)
    else:
        trainer.test(baseline)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config_filepath',
        default='configs/geogroups2s_slowclimate.yaml',
        help='Path to a GeoGroupS2S YAML configuration.',
    )
    parser.add_argument('--resume_from_checkpoint', default=None, help='Optional checkpoint path. If omitted, the latest checkpoint under logs/<model_name>/lightning_logs is used when available.')
    parser.add_argument('--test_only', action='store_true', help='Skip training and run test only.')
    parser.add_argument('--test_checkpoint', default=None, help='Checkpoint path to evaluate in test-only mode.')
    args = parser.parse_args()
    main(args)
