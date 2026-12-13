"""Run experiment/train.py on Modal. One container = one (task, method) arm with several seeds on one GPU.

  modal run modal_app.py::bench                       # speed + reward-component check, ~3 min per arm
  modal run --detach modal_app.py::main --tasks Walker2d-v4 --arms simbav2,rcrl
  modal volume get rcrl-repro / results_raw           # fetch logs
"""
import subprocess, modal

COMMIT = "86899c277cdc697b2b02d827243de1ea93f20a1d"
image = (
    modal.Image.from_registry("python:3.11-slim-bookworm").apt_install("git", "libgl1", "libegl1")
    .pip_install("jax[cuda12_pip]==0.4.25", "flax==0.8.4", "optax==0.2.2", "numpy==1.24.1", "scipy==1.11.4", "mujoco==3.1.6",
                 "tensorflow-probability==0.24.0", "orbax-checkpoint==0.5.18", "chex==0.1.86", "gymnasium==1.0.0",
                 "imageio==2.33.1", "termcolor==2.4.0", "omegaconf==2.3.0",
                 find_links="https://storage.googleapis.com/jax-releases/jax_cuda_releases.html")
    .run_commands(f"git clone https://github.com/DAVIAN-Robotics/SimbaV2 /simbav2 && cd /simbav2 && git checkout {COMMIT}")
    .add_local_dir("experiment", "/experiment")
)
app = modal.App("rcrl-repro", image=image)
vol = modal.Volume.from_name("rcrl-repro", create_if_missing=True)
# arm -> extra flags. Baseline batch 256 = official SimbaV2 config; RCRL batch 512 = the paper's Table 6.
ARMS = {
    "simbav2": ["--method", "simbav2", "--batch", "256"],
    "simbav2_b512": ["--method", "simbav2", "--batch", "512"],
    "rcrl": ["--method", "rcrl", "--batch", "512"],
    "rcrl_b256": ["--method", "rcrl", "--batch", "256"],
    "rcrl_loguniform": ["--method", "rcrl", "--batch", "512", "--perturb", "loguniform"],
}


def _train(task, arm, seeds, extra=()):
    out = f"/vol/{task}/{arm}/seeds{seeds[0]}-{seeds[-1]}" + ("-bench" if extra else "")
    subprocess.run(["mkdir", "-p", out], check=True)
    cmd = ["python", "-u", "/experiment/train.py", "--env", task, *ARMS[arm], "--seeds", *map(str, seeds), "--out", out, *extra]
    with open(out + "/run.log", "a") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for i, line in enumerate(p.stdout):
            print(f"[{task}/{arm}]", line[:600], end=""); f.write(line); f.flush()
            if '"kind": "train"' in line:
                vol.commit()
    vol.commit()
    if p.wait():
        raise RuntimeError(f"{task}/{arm} failed, see {out}/run.log")


@app.function(gpu="A10G", cpu=2, memory=16384, timeout=10 * 3600, volumes={"/vol": vol}, max_containers=4)
def train(task, arm, seeds, extra=()):
    _train(task, arm, seeds, extra)


@app.local_entrypoint()
def bench(gpu: str = "A10G", task: str = "Walker2d-v4", arms: str = "simbav2,rcrl", steps: int = 9000):
    f = train.with_options(gpu=gpu)
    list(f.starmap([(task, a, list(range(0, 10000, 1000)), ("--bench", str(steps))) for a in arms.split(",")]))


@app.local_entrypoint()
def main(tasks: str = "Walker2d-v4", arms: str = "simbav2,rcrl", gpu: str = "A10G", seeds: int = 10, chunk: int = 10):
    s = [1000 * i for i in range(seeds)]
    jobs = [(t, a, s[i:i + chunk]) for t in tasks.split(",") for a in arms.split(",") for i in range(0, seeds, chunk)]
    list(train.with_options(gpu=gpu).starmap(jobs, return_exceptions=True))
