"""export.py MODEL.pt OUT.f32: a network of train.py's, fitted with --light both, as the bench reads it
(shaders/clouds/light_network.slang's `network_weights`): the inputs' means and scales, then every layer's weights by
rows and its biases."""

import sys

import numpy as np
import torch

saved = torch.load(sys.argv[1], map_location="cpu")
state = saved["state"]
assert saved["light"] == "both", saved["light"]
parts = [state["mean"], state["scale"]]
for index in range(saved["layers"]):
    parts += [state[f"hidden.{index}.weight"].flatten(), state[f"hidden.{index}.bias"]]
parts += [state["last.weight"].flatten(), state["last.bias"]]
values = torch.cat(parts).numpy().astype("<f4")
values.tofile(sys.argv[2])
print(f"{sys.argv[2]}: {len(values)} floats, reads {','.join(saved['sets'])}")
