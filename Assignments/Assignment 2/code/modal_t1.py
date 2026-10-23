"""T1 ViT-L training on Modal H100s.

modal run modal_t1.py::setup          # one-off: download UPAR data into the volume
modal run --detach modal_t1.py::launch  # spawn the training runs
"""
from __future__ import annotations

import os
import subprocess

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
app = modal.App("upar-t1")
vol = modal.Volume.from_name("upar-t1", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "rsync")
    .pip_install("torch==2.4.1", "torchvision==0.19.1", "timm==1.0.9", "gdown==5.2.0", "tqdm",
                 "numpy<2", "pillow", "pandas", "scipy", "scikit-learn")
)
for f in ("t1_train.py", "par_model.py", "par_metrics.py", "par_infer.py"):
    image = image.add_local_file(os.path.join(HERE, f), f"/root/code/{f}")

RUNS = {
    "lC": "--arch clip-l14 --timm vit_large_patch14_clip_quickgelu_224.openai --trainval",
    "lD": "--arch clip-l14-gelu --timm vit_large_patch14_clip_224.laion2b --trainval",
    "vC": "--arch clip-l14 --timm vit_large_patch14_clip_quickgelu_224.openai",
}
COMMON = "--epochs 4 --bs 64 --lr 4e-5 --layer_decay 0.85 --workers 8 --max_hours 1.6"


@app.function(image=image, volumes={"/vol": vol}, timeout=3600, cpu=8)
def setup() -> None:
    sh = ("cd /vol && rm -rf upar12 && git clone -q --depth 1 https://github.com/speckean/UPAR-Challenge-2027 upar12"
          " && cd upar12 && python download_datasets.py --data-dir /vol/data 2>&1 | tr '\\r' '\\n'"
          " | grep -vE 'it/s|s/it|%' | tail -15; du -sh /vol/data/*")
    subprocess.run(sh, shell=True, check=False)
    vol.commit()


@app.function(image=image, volumes={"/vol": vol}, gpu="H100", timeout=7200, cpu=12, memory=65536)
def train(name: str) -> None:
    subprocess.run("rsync -a /vol/data/ /root/data/", shell=True, check=True)
    out = f"/vol/out/{name}"
    cmd = (f"cd /root/code && python t1_train.py --data /root/data --ann /vol/upar12/data/annotations "
           f"--out {out} {RUNS[name]} {COMMON} 2>&1 | tee /vol/{name}.log")
    p = subprocess.Popen(cmd, shell=True)
    while p.poll() is None:
        try:
            p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            vol.commit()
    vol.commit()


@app.local_entrypoint()
def launch(names: str = "lC,lD,vC") -> None:
    calls = [train.spawn(n) for n in names.split(",")]
    print("spawned", [c.object_id for c in calls])
