# Training code

Run the commands below from this directory. For the main Atari and DeepMind Control experiments, use a Python 3.11 environment with the appropriate PyTorch build for your hardware. The installation fetches rlpyt and dmc2gym from GitHub.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m sslrl.cli --help
```

For Atari, install your licensed game ROMs where the atari-py backend can find them. For DeepMind Control, configure a MuJoCo rendering backend supported by your machine. Experiments on a headless GPU machine can use `MUJOCO_GL=egl`.

If your rlpyt installation omits the UL modules used by ATC, clone the [rlpyt source](https://github.com/astooke/rlpyt) and install that checkout with `python -m pip install -e /path/to/rlpyt`.

## Run an experiment

For the Atari 100k comparison, set `training.total_steps` to 100000 as the suite launcher does. The standalone Rainbow template defaults to 50 million steps. Choose a YAML file from `configs/` and pass its path to the training command. For example, these run Rainbow on Atari and SAC with random network distillation on DeepMind Control.

```sh
python -m sslrl.cli --config configs/rainbow.yaml
python -m sslrl.cli --config configs/rnd_sac.yaml
```

| Experiment | Example configuration |
| --- | --- |
| Atari with random network distillation | `configs/rnd_rainbow.yaml` |
| Procgen held-out-level study | `configs/procgen_study_rainbow.yaml` |
| Atari replay-frequency sweep | `configs/rr_rainbow_ssl_next_state_rf1.yaml` |

For Procgen, the study used a separate Python 3.10 environment with procgen 0.10.7 and gym3 0.3.3. The training, validation and test levels are defined in `sslrl/environments/procgen_env.py`.

The Slurm scripts in `scripts/` launch batches of runs. Adapt the module setup, virtual environment, GPU request and allocation to your cluster. The replay-ratio launcher defaults to the initial ten-game sweep. Pass an explicit configuration list and game list for the expanded comparison in the paper.
