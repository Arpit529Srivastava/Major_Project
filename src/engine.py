"""One pass over a data loader, for training or evaluation."""
import time

import numpy as np
import torch

from src.models.heads import grade_probabilities, predict_grades


def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        if isinstance(v, (list, tuple)):
            out[k] = tuple(t.to(device, non_blocking=True) for t in v)
        elif torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def forward(model, batch):
    if "tile_mask" in batch:
        return model(batch["x"], batch["tile_mask"])
    return model(batch["x"])


def run_epoch(model, loader, loss_fn, device, head_kind, optimizer=None, scaler=None,
              amp=False, grad_accum=1, log_every=50):
    train = optimizer is not None
    model.train(train)
    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    use_amp = amp and device.type == "cuda"
    totals = {"loss": 0.0, "grade_loss": 0.0, "lesion_loss": 0.0}
    n_seen = 0
    keep = {"grade": [], "pred": [], "probs": [], "lesions": [], "lesion_probs": [], "has_lesions": []}
    start = time.time()
    if train:
        optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader, 1):
        batch = to_device(batch, device)
        with torch.set_grad_enabled(train), torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            out = forward(model, batch)
            loss, g_loss, l_loss = loss_fn(out, batch)
        if train:
            scaled = loss / grad_accum
            (scaler.scale(scaled) if scaler else scaled).backward()
            if step % grad_accum == 0 or step == len(loader):
                if scaler:
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        bs = batch["grade"].shape[0]
        n_seen += bs
        totals["loss"] += loss.item() * bs
        totals["grade_loss"] += g_loss.item() * bs
        totals["lesion_loss"] += l_loss.item() * bs
        with torch.no_grad():
            keep["grade"].append(batch["grade"].cpu())
            keep["pred"].append(predict_grades(out["grade_logits"], head_kind).cpu())
            keep["probs"].append(grade_probabilities(out["grade_logits"], head_kind).cpu())
            keep["lesions"].append(batch["lesions"].cpu())
            keep["lesion_probs"].append(torch.sigmoid(out["lesion_logits"].float()).cpu())
            keep["has_lesions"].append(batch["has_lesions"].cpu())
        if log_every and step % log_every == 0:
            print("    step %d/%d  loss %.4f  (%.1fs)" % (step, len(loader), totals["loss"] / n_seen,
                                                         time.time() - start), flush=True)

    result = {k: v / max(n_seen, 1) for k, v in totals.items()}
    arrays = {k: torch.cat(v).numpy() for k, v in keep.items()}
    return result, arrays
