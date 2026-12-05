"""RPN anatomy with deliberately limited, mask-preserving equivalence proofs."""
from collections import Counter

from joint_research.features import ALLOWED_IDS, FEATURE_IDS, OP_HISTORY
from model_core.vm import StackVM
from model_core.vocab import FORMULA_VOCAB

ARITY = StackVM().arity_map
PROOF_RULES = ["ADD/MUL/MIN/MAX commutativity (no reassociation)",
               "NEG(NEG(x)) = x", "ABS(ABS(x)) = ABS(x)", "SIGN(SIGN(x)) = SIGN(x)"]


def render(node):
    name, *args = node
    args = [render(x) for x in args]
    if not args:
        return name
    if name in {"ADD", "SUB", "MUL"}:
        return f"({args[0]} {dict(ADD='+', SUB='−', MUL='×')[name]} {args[1]})"
    if name == "DIV":
        return f"({args[0]} / ({args[1]} + 1e-6))"
    if name == "NEG":
        return f"(−{args[0]})"
    return f"{name}({', '.join(args)})"


def canonical(node):
    name, *children = node
    args = [canonical(x) for x in children]
    if name in {"ADD", "MUL", "MIN", "MAX"}:
        args.sort(key=repr)
    if name == "NEG" and args[0][0] == "NEG":
        return args[0][1]
    if name in {"ABS", "SIGN"} and args[0][0] == name:
        return args[0]
    return (name, *args)


def decode(tokens):
    FORMULA_VOCAB.verify_token_ids(tokens)
    if not 1 <= len(tokens) <= 8 or any(t not in ALLOWED_IDS for t in tokens):
        raise ValueError("Expected a frozen, approved 1..8 token formula")
    stack, subtrees, features, operators = [], Counter(), Counter(), Counter()
    max_stack = 0
    for token in tokens:
        name = FORMULA_VOCAB.token_names[token]
        if token in FEATURE_IDS:
            node, depth, history, shape = (name,), 1, 0, "F"
            features[name] += 1
        else:
            n = ARITY[token]
            if len(stack) < n:
                raise ValueError("RPN stack underflow")
            args = stack[-n:]
            del stack[-n:]
            node = (name, *(x[0] for x in args))
            depth = 1 + max(x[1] for x in args)
            history = OP_HISTORY[name] + max(x[2] for x in args)
            shape = f"{name}({','.join(x[3] for x in args)})"
            operators[name] += 1
        stack.append((node, depth, history, shape))
        subtrees[render(node)] += 1
        max_stack = max(max_stack, len(stack))
    if len(stack) != 1:
        raise ValueError("RPN must leave exactly one value")
    node, depth, history, shape = stack[0]
    return {"tokens": list(tokens), "expression": render(node), "canonical": render(canonical(node)),
            "shape": shape, "length": len(tokens), "depth": depth, "max_stack": max_stack,
            "operator_lookback": history, "features": dict(features), "operators": dict(operators),
            "subexpressions": dict(subtrees), "repeated_subexpressions": sum(n - 1 for n in subtrees.values()),
            "proof_scope": "finite valid inputs; identical masks; limited rules, not a complete equivalence test"}


def frequencies(rows):
    """Rows are actual records: cache uniques and probe draws stay separate."""
    counts = {k: Counter() for k in ("features", "operators", "subexpressions", "shape")}
    syntax, equivalence = set(), set()
    for row in rows:
        for key in ("features", "operators", "subexpressions"):
            counts[key].update(row[key])
        counts["shape"][row["shape"]] += 1
        syntax.add(tuple(row["tokens"]))
        equivalence.add(row["canonical"])
    return {"records": len(rows), "syntactic_unique": len(syntax), "proved_equivalence_classes": len(equivalence),
            "syntactic_duplicate_rate": 1 - len(syntax) / len(rows) if rows else None,
            "equivalence_excess_over_syntax": len(syntax) - len(equivalence),
            **{k: dict(v.most_common()) for k, v in counts.items()}}
