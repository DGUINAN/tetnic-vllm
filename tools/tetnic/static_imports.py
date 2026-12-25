"""Static merge-seam check: every `from vllm.X import Y` in the tree must name something module X defines
(top level, including inside if/try blocks), re-exports, or a submodule. Prints the dangling ones.
Usage: python static_imports.py REPO_ROOT"""
import ast
import os
import sys

root = sys.argv[1]
pkg = os.path.join(root, "vllm")


def module_file(mod):
    p = os.path.join(root, *mod.split("."))
    if os.path.isdir(p):
        return os.path.join(p, "__init__.py") if os.path.exists(os.path.join(p, "__init__.py")) else None, p
    return (p + ".py" if os.path.exists(p + ".py") else None), None


cache = {}


def names_of(mod):
    if mod in cache:
        return cache[mod]
    f, d = module_file(mod)
    names, star = set(), False
    if f:
        try:
            tree = ast.parse(open(f, encoding="utf-8").read(), f)
        except SyntaxError:
            cache[mod] = (None, False)
            return cache[mod]
        def walk(body):
            nonlocal star
            for n in body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(n.name)
                elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                        for x in ast.walk(t):
                            if isinstance(x, ast.Name):
                                names.add(x.id)
                elif isinstance(n, ast.Import):
                    for a in n.names:
                        names.add((a.asname or a.name).split(".")[0])
                elif isinstance(n, ast.ImportFrom):
                    for a in n.names:
                        if a.name == "*":
                            star = True
                        else:
                            names.add(a.asname or a.name)
                elif isinstance(n, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
                    for fld in ("body", "orelse", "finalbody", "handlers"):
                        sub = getattr(n, fld, None) or []
                        for s in sub:
                            walk(s.body if isinstance(s, ast.ExceptHandler) else [s])
                elif hasattr(ast, "TryStar") and isinstance(n, ast.TryStar):
                    walk(n.body)
        walk(tree.body)
        # module-level __getattr__ = lazy names: cannot check statically
        if "__getattr__" in names:
            star = True
    if d:
        for e in os.listdir(d):
            if e.endswith(".py"):
                names.add(e[:-3])
            elif os.path.isdir(os.path.join(d, e)):
                names.add(e)
    cache[mod] = (names if (f or d) else None, star)
    return cache[mod]


dangling = {}
for dp, _, fs in os.walk(pkg):
    if "third_party" in dp or "vllm_flash_attn" in dp:
        continue
    for fn in fs:
        if not fn.endswith(".py"):
            continue
        path = os.path.join(dp, fn)
        try:
            tree = ast.parse(open(path, encoding="utf-8").read(), path)
        except SyntaxError as e:
            dangling.setdefault(f"SYNTAX {path}", []).append(str(e))
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("vllm") and n.level == 0:
                names, star = names_of(n.module)
                if names is None:
                    dangling.setdefault(n.module + " (module missing)", []).append(os.path.relpath(path, root))
                    continue
                if star:
                    continue
                for a in n.names:
                    if a.name != "*" and a.name not in names:
                        dangling.setdefault(f"{n.module}.{a.name}", []).append(os.path.relpath(path, root))

for k in sorted(dangling):
    v = dangling[k]
    print(f"{k}  <- {len(v)}: {', '.join(sorted(set(v))[:4])}")
print(f"TOTAL dangling: {len(dangling)}", file=sys.stderr)
