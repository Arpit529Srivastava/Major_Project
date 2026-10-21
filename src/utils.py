"""Small shared helpers: seeding, devices, S3 sync."""
import os
import random
import shutil
import subprocess

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def s3_sync(local_dir, s3_uri):
    """Copy a run folder to S3 with the AWS CLI. Failures are reported, never fatal."""
    if not s3_uri:
        return
    if shutil.which("aws") is None:
        print("[s3] aws CLI not found, skipping upload")
        return
    target = s3_uri.rstrip("/") + "/" + os.path.basename(os.path.normpath(local_dir))
    result = subprocess.run(["aws", "s3", "sync", local_dir, target, "--only-show-errors"],
                            capture_output=True, text=True)
    if result.returncode != 0:
        print("[s3] sync failed:", result.stderr.strip())
    else:
        print("[s3] synced to", target)
