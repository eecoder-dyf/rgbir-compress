"""Run the original CUDA entry points on Ascend using torch_npu."""
import argparse
import os
import random

import torch
from torch_npu.contrib import transfer_to_npu  # noqa: F401  Activates CUDA/NCCL migration.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "eval"])
    options, argv = parser.parse_known_args()
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > torch.npu.device_count():
        parser.error("Check ASCEND_RT_VISIBLE_DEVICES and the number of local workers.")
    if options.mode == "eval":
        if world_size != 1:
            parser.error("eval uses one NPU")
        import eval
        return eval.main(["--cuda", *argv])

    import train_fsdp
    port = None if "LOCAL_RANK" in os.environ else random.randint(10000, 20000)
    train_fsdp.main(rank, world_size, train_fsdp.parse_args(argv), port)


if __name__ == "__main__":
    main()
