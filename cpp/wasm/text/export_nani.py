"""Write the parameters of pyopenjtalk-plus's two 何 reading models (nani_enc.onnx, nani_model.onnx) as
JSON for nani_shim.py.

    python export_nani.py <pyopenjtalk>/yomi_model nani_params.json     (needs the onnx package)
"""
import json, sys, onnx
from onnx import helper
src, dst = sys.argv[1], sys.argv[2]
enc = onnx.load(src + "/nani_enc.onnx"); mod = onnx.load(src + "/nani_model.onnx")
cats = [[s.decode("utf-8") for s in helper.get_attribute_value(next(a for a in n.attribute if a.name == "cats_strings"))]
        for n in enc.graph.node if n.op_type == "OneHotEncoder"]
A = {a.name: helper.get_attribute_value(a) for a in mod.graph.node[0].attribute}
assert A["post_transform"] == b"NONE" and list(A["classlabels_int64s"]) == [0, 1], A["post_transform"]
assert set(A["nodes_modes"]) <= {b"BRANCH_LEQ", b"LEAF"}, set(A["nodes_modes"])
trees = {}
for t, n, f, v, y, no, m in zip(A["nodes_treeids"], A["nodes_nodeids"], A["nodes_featureids"], A["nodes_values"],
                                A["nodes_truenodeids"], A["nodes_falsenodeids"], A["nodes_modes"]):
    trees.setdefault(t, {})[n] = (f if m != b"LEAF" else -1, v, y, no)
leaves = {}
for t, n, c, w in zip(A["class_treeids"], A["class_nodeids"], A["class_ids"], A["class_weights"]):
    leaves.setdefault(t, {}).setdefault(n, [0.0, 0.0])[c] += w
out = []
for t in sorted(trees):
    k = max(trees[t]) + 1
    feat = [-1] * k; val = [0.0] * k; yes = [0] * k; no = [0] * k
    for n, (f, v, y, x) in trees[t].items():
        feat[n], val[n], yes[n], no[n] = f, v, y, x
    out.append([feat, val, yes, no, {str(n): w for n, w in leaves[t].items()}])
json.dump({"cats": cats, "trees": out, "ties": []}, open(dst, "w"), ensure_ascii=False)
print(len(out), "trees", [len(c) for c in cats])
