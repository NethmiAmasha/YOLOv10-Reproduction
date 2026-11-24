"""Train YOLOv10-N (notebook modules) — usage: python train_v10.py [--smoke] [--resume]"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("WANDB_MODE", "disabled")

import yolov10_repro
yolov10_repro.register()
from ultralytics.models.yolov10.train import YOLOv10DetectionTrainer

RUNS = "/home/nithira/nethmi/aberdeen/runs"
NAME = "yolov10n_5k_500ep_3090"

p = argparse.ArgumentParser()
p.add_argument("--smoke", action="store_true", help="1 epoch on 20%% of the data (pipeline/timing test)")
p.add_argument("--resume", action="store_true", help="resume the full run from last.pt")
a = p.parse_args()

overrides = dict(
    model=f"{HERE}/yolov10n_custom.yaml", data=f"{HERE}/coco_5k.yaml",
    epochs=500, patience=500, batch=64, nbs=64, imgsz=640, device=0, workers=8,
    optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.9, weight_decay=0.0005,
    warmup_epochs=3, warmup_momentum=0.8, warmup_bias_lr=0.0, close_mosaic=10,
    amp=True, cache=False, seed=0, deterministic=True,
    save=True, save_period=25, plots=True,
    project=RUNS, name=NAME, exist_ok=True,
)
if a.smoke:
    overrides.update(epochs=1, fraction=0.2, save_period=-1, plots=False, name=NAME + "_smoke")
if a.resume:
    overrides = dict(resume=f"{RUNS}/{NAME}/weights/last.pt")

trainer = YOLOv10DetectionTrainer(overrides=overrides)
for event in trainer.callbacks:  # drop optional integrations (Ray Tune / W&B)
    trainer.callbacks[event] = [cb for cb in trainer.callbacks[event]
                                if getattr(cb, "__module__", "") not in ("ultralytics.utils.callbacks.raytune",
                                                                          "ultralytics.utils.callbacks.wb")]
trainer.train()
