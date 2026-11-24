"""Writes a network as the weights the renderer embeds, train.py's as
src/render/stencil_network.zig and sky.py's, laid out the same, as
src/render/sky_network.zig: per layer, in the order shaders/clouds/mrpnn.slang runs
them, its weights row by row, or for the blocks' first layers column by column, and
then its biases padded to a multiple of four, as the shader reads them four to a vector.

Run: pixi run -e py python python/clouds/sun_network/export.py network.json \\
         src/render/stencil_network.zig --model stencil
"""

import argparse
import json

import train

# Written column by column, as the shader adds in each input as it comes.
COLUMNS = {f"enter.{k}" for k in range(train.STENCIL_LEVELS)}
LAYERS = [name for k in range(train.STENCIL_LEVELS) for name in (f"enter.{k}", f"leave.{k}")] + ["head", "out"]
MODELS = ("stencil", "sky")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("network")
    parser.add_argument("out")
    parser.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()

    with open(args.network) as f:
        state = json.load(f)
    values = []
    for layer in LAYERS:
        weights = state[f"{layer}.weight"]
        for row in zip(*weights) if layer in COLUMNS else weights:
            assert len(row) % 4 == 0, "every row starts a vector"
            values.extend(row)
        biases = state[f"{layer}.bias"]
        values.extend(biases + [0.0] * (-len(biases) % 4))
    # One to a line, which zig fmt keeps as it is.
    rows = [f"    {v:.9g}," for v in values]
    with open(args.out, "w") as f:
        f.write(
            f"//! The weights of MRPNN's {args.model} network (shaders/clouds/mrpnn.slang),\n"
            "//! written by python/clouds/sun_network/export.py: per layer, in the order the shader\n"
            "//! runs them, its weights row by row and then its biases padded to a multiple of four.\n\n"
            "pub const weights = [_]f32{\n" + "\n".join(rows) + "\n};\n"
        )
    print(f"{len(values)} weights -> {args.out}")


if __name__ == "__main__":
    main()
