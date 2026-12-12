# Development of the URNAI package

For the development of URNAI, we used the following tools:

- [Docker][docker]
- [Micromamba][micromamba]
- [Taskfile][taskfile]

You can use the Micromamba to manage your virtual environment to run
the scripts or use the Docker image for the same purpose.

## Virtual environment

:warning: To use the virtual environment, you need to have Micromamba
installed on your machine.

Create the virtual environment:

```shell
micromamba create -n urnai_env -f environment.yml -y
```

Activate the virtual environment:

```shell
micromamba activate urnai_env
```

Now you can develop URNAI on your machine.

## Docker

:warning: To use the Docker image, you must have Docker and Taskfile
installed on your machine.

Create the URNAI image:

```shell
task build
# Or
task build-no-cache
```

Created the image, you can enter a container and run the scripts
inside the container:

```shell
# Entering the container
task shell
# Running script
python path/to/your/file.py
```

A faster way to run a script is to use the `run` command:

```shell
task run -- path/to/your/file.py
```

Now you can develop URNAI on your machine.

## Apple Silicon (macOS)

The StarCraft II Linux client only exists for x86_64, so on ARM hosts the `Taskfile.yml`
forces the `linux/amd64` image. It must run through Rosetta, not QEMU: under QEMU
`import torch` hangs, the Weights & Biases service crashes and training is about 25 times
slower.

Install Rosetta 2 and turn it on in your Docker runtime. With Colima:

```shell
softwareupdate --install-rosetta --agree-to-license
colima stop
colima start --vz-rosetta --cpu 8 --memory 16
```

Colima ignores `--vz-rosetta` without a warning when Rosetta 2 is missing. Check that it is
active; the command below must print `enabled`:

```shell
colima ssh -- head -1 /proc/sys/fs/binfmt_misc/rosetta
```

With Rosetta on an M1 Max, `task test` takes under 10 seconds and PPO on
`CollectMineralShards` runs at about 140 steps per second.

### Game window (`task run-ui`)

Install [XQuartz][xquartz], allow network clients, start it and authorize local connections:

```shell
brew install --cask xquartz
defaults write org.xquartz.X11 nolisten_tcp -bool false
open -a XQuartz
DISPLAY=:0 /opt/X11/bin/xhost +localhost
```

Then `task run-ui -- path/to/your/file.py` opens the PySC2 viewer for any environment
created with `visualize=True`.

## Training output

`task run` and `task run-ui` mount `./saves` at `/home/mambauser/saves`, where the scripts in
`experiments/solves` write models and TensorBoard logs. To run them without a Weights &
Biases account, set `WANDB_MODE=offline` before the command.

[docker]: https://www.docker.com/
[micromamba]: https://mamba.readthedocs.io/en/latest/user_guide/micromamba.html
[taskfile]: https://taskfile.dev/
[xquartz]: https://www.xquartz.org/
