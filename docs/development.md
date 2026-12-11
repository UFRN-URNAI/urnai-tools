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

The StarCraft II Linux client only exists for x86_64, so on ARM hosts every task runs the
`linux/amd64` image under emulation. The `Taskfile.yml` already handles it: it forces the
platform and sets the OpenMP variables without which `import torch` hangs under QEMU. Always
go through `task`; a bare `docker run urnai` hangs on the first `import torch`.

The Micromamba environment above is not an option on macOS: there is no native StarCraft II
build that PySC2 4.0.0 can drive.

One host requirement remains. Colima registers QEMU 7.0.0, on which `shellcheck` and
`hadolint` crash, so `task lint` fails. Register a current QEMU in the VM (repeat it after
each `colima start`):

```shell
docker run --privileged --rm tonistiigi/binfmt --uninstall qemu-x86_64
docker run --privileged --rm tonistiigi/binfmt --install amd64
```

Expect emulation speed: on an M-series laptop with 4 CPUs, `task test` takes about 40 seconds
and PPO on `CollectMineralShards` runs at about 5 steps per second. That is enough to develop
and debug; run long trainings on an x86_64 Linux machine.

`task run-ui` is not supported on macOS: its `DISPLAY` lookup assumes WSL.

[docker]: https://www.docker.com/
[micromamba]: https://mamba.readthedocs.io/en/latest/user_guide/micromamba.html
[taskfile]: https://taskfile.dev/
