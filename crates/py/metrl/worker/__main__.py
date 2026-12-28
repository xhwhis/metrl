"""Allows `torchrun --standalone --nproc_per_node=N -m metrl.worker ...`."""

from metrl.worker.main import main

if __name__ == "__main__":
    main()
