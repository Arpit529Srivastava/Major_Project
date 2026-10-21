from src.models.baselines import MultiTaskBaseline
from src.models.dualres import DualResConvNeXt
from src.models.mil import TiledMIL


def build_model(cfg):
    m = cfg["model"]
    n_les = len(cfg["lesions"])
    if m["name"] == "tiled_mil":
        return TiledMIL(m.get("encoder", "convnext_tiny"), m["pretrained"], m["grade_head"], n_les,
                        m.get("attn_dim", 256), m.get("dropout", 0.25), m.get("grad_checkpointing", False))
    if m["name"] == "dualres_convnext":
        return DualResConvNeXt(m["pretrained"], m["grade_head"], n_les)
    return MultiTaskBaseline(m["name"], m["pretrained"], m["grade_head"], n_les)
