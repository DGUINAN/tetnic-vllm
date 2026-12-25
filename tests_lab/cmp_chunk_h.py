import torch, sys
a, b = torch.load(sys.argv[1]), torch.load(sys.argv[2]); ok = True
for key in a:
    for name, x, y in zip(("h", "v_new", "ht"), a[key], b[key]):
        eq = torch.equal(x, y); ok &= eq
        print(f"{key:16s} {name:5s} bitwise={eq}" + ("" if eq else f" maxdiff={(x.float()-y.float()).abs().max().item():.3e}"))
print("ALL_BITWISE", ok)
