"""
uv run export_onnx.py {path_to_pkl}.pkl -o {output_onnx_path}.onnx
"""

import argparse
import pickle

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

def actor_input(tree):
    return tree["state"] if isinstance(tree, dict) else tree

def build_onnx(saved, opset=11):
    actor = saved["params"]["actor"]["params"]
    layers = sorted(actor, key=lambda name: int(name.split("_")[1]))
    mean = np.asarray(actor_input(saved["norm"]["mean"]), np.float32)
    std = np.sqrt(np.asarray(actor_input(saved["norm"]["var"]), np.float32) + 1e-8)

    inits, nodes = [], []

    def const(name, value):
        inits.append(numpy_helper.from_array(np.asarray(value, np.float32), name))
        return name

    nodes += [
        helper.make_node("Sub", ["obs", const("obs_mean", mean)], ["obs_centered"]),
        helper.make_node("Div", ["obs_centered", const("obs_std", std)], ["obs_scaled"]),
        helper.make_node("Clip", ["obs_scaled", const("neg10", -10.0), const("pos10", 10.0)],
                         ["x0"]),
    ]

    x = "x0"
    for i, name in enumerate(layers):
        w = const(f"{name}_kernel", actor[name]["kernel"])
        b = const(f"{name}_bias", actor[name]["bias"])
        nodes += [
            helper.make_node("MatMul", [x, w], [f"{name}_mm"]),
            helper.make_node("Add", [f"{name}_mm", b], [f"{name}_out"])
        ]
        x = f"{name}_out"
        if i < len(layers) - 1:
            nodes += [
                helper.make_node("Sigmoid", [x], [f"{name}_sig"]),
                helper.make_node("Mul", [x, f"{name}_sig"], [f"{name}_act"])
            ]
            x = f"{name}_act"

    nodes.append(helper.make_node(
        "Clip", [x, const("neg1", -1.0), const("pos1", 1.0)], ["continuous_actions"]
    ))

    obs_size = mean.shape[-1]
    act_size = np.asarray(actor[layers[-1]]["bias"]).shape[-1]
    graph = helper.make_graph(
        nodes, "policy",
        inputs=[helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_size])],
        outputs=[helper.make_tensor_value_info("continuous_actions", TensorProto.FLOAT,
                                               [1, act_size])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model, obs_size, act_size

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pkl", help="policy file saved by ppo.py")
    parser.add_argument("-o", "--output", default="policy.onnx")
    parser.add_argument("--no-check", action="store_true", help="skip the JAX comparison")
    args = parser.parse_args()

    with open(args.pkl, "rb") as f:
        saved = pickle.load(f)

    model, obs_size, act_size = build_onnx(saved)
    onnx.save(model, args.output)
    print(f"Wrote {args.output}: obs ({obs_size},) -> actions ({act_size},)")