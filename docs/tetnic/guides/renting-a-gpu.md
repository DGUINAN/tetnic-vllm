# Renting a GPU by the hour

A rented card lets you try a model that is too big for your own. We rented one for a few days in December 2026, and it was not quite what the listing said. This is what we would check next time.

## Is it really your card?

**Ask before you pay: "Is this GPU dedicated to me?"** Ours was shared, and the listing didn't say so. Then look for these signs:

| Look at | What it means |
|---|---|
| The engine's log says `waiting for a GPU slot` | Several customers take turns on the card. An engine wants it all the time, so this is a poor fit |
| `cat /etc/ld.so.preload` names a library you don't know | The card may be reached through the provider's software and sit in another machine. Speeds include that detour |
| `systemd-detect-virt` says `container-other` | You have a container, not a whole computer: usually no systemd and no Docker inside |

A card behind such software can give **wrong text without any error message**. If that happens, start the engine with `VLLM_DISABLE_UVA=1`. It then copies data to the card explicitly.

## Set it up

1. **Sign in with a key.** Use the password once to install your SSH key, then only the key.
2. **Open nothing to the internet.** Start the engine with `--host 127.0.0.1` and reach it through SSH: `ssh -N -L 8000:127.0.0.1:8000 you@the-machine`. After that it answers on your own computer at port 8000.
3. **Download the model on the rented machine.** From our home, uploading ran at 2.8 MB/s. The rented machine fetched 57 GB in about a minute.
4. **Leave the provider's CUDA packages alone.** Before `apt upgrade`, hold every installed package that starts with `cuda-`, `libcu`, `libnv` or `nvidia-`. Then check with `apt-get -s upgrade` that none of them would change.
5. **Build only for your card.** `TORCH_CUDA_ARCH_LIST=12.0` is right for Blackwell. Install `libdw-dev` first: without it our build failed at the very end, after about 40 minutes on 6 cores.

## Two CUDA versions on one machine

This cost us the most time. The Python packages bring their own CUDA compiler, and it was newer than the driver. The engine loaded for three minutes and then stopped with one of these:

- `cudaErrorUnsupportedPtxVersion`
- `CUDA compiler and CUDA toolkit headers are incompatible`

The compiler must not be newer than the CUDA version that `nvidia-smi` shows. After you activate your Python environment, put the machine's own version first (ours was 13.1):

```bash
export CUDA_HOME=/usr/local/cuda-13.1 PATH=/usr/local/cuda-13.1/bin:$PATH
nvcc --version
```

Then delete the folder `~/.cache/flashinfer`, so that the failed parts are built again.

## What it cost

We didn't write the price down, so we can't tell you. Do write yours down: speed per euro or dollar is what you want to compare.

## What we ran on it

[Qwen4-35B-A3B on a 96 GB Blackwell card](blackwell-96gb-qwen4.md), with the start command and the speeds.
