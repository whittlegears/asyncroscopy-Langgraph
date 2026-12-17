"""The expressions in a workflow, such as "{shot.image}" or "{focus.defocus_m * 2}".

parse turns the text into Python's syntax tree, and solve walks that tree. Only the kinds of node in solvers are
allowed, so an expression can read values and calculate, and can do nothing else. A name is the name of a node in the
workflow, and stands for that node's outputs.
"""

import ast
import math
import operator
from typing import Any, Iterator

Names = dict[str, Any]

functions = {
    "abs": abs,
    "min": min,
    "max": max,
    "len": len,
    "round": round,
    "sum": sum,
    "int": int,
    "float": float,
    "str": str,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "log": math.log,
    "hypot": math.hypot,
    "radians": math.radians,
    "degrees": math.degrees,
    "isfinite": math.isfinite,
}
constants = {"pi": math.pi, "true": True, "false": False, "none": None}
operators = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Not: operator.not_,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}


class NotReady(KeyError):
    """The expression needs the output of a node that has not run yet."""

    def __str__(self) -> str:
        return self.args[0]


def power(a: float, b: float) -> float:
    """a to the power b, refused when the result could be huge."""
    if abs(b) > 16 or abs(a) > 1e100:
        raise ValueError("the power in this expression is too large")
    return a**b


def is_expression(value: Any) -> bool:
    """Whether value is text in braces, such as "{shot.image}"."""
    return isinstance(value, str) and len(value) > 2 and value.startswith("{") and value.endswith("}")


def parse(text: str) -> ast.expr:
    """The syntax tree of the text of an expression."""
    if len(text) > 1000:
        raise ValueError("an expression may have at most 1000 characters")
    try:
        return ast.parse(text.strip(), mode="eval").body
    except SyntaxError as problem:
        raise ValueError(f"cannot read the expression {text!r}: {problem.msg}") from problem


def lookup(value: Any, key: Any, label: str) -> Any:
    """value[key] for a node's outputs. The key "all" is only there after a second visit, so it can be not ready.
    On a list of outputs, such as node.all, a key gives that key of every item."""
    if isinstance(value, dict) and key in value:
        return value[key]
    if isinstance(value, list) and value and all(isinstance(item, dict) and key in item for item in value):
        return [item[key] for item in value]
    if value is not None and not isinstance(value, dict):
        raise ValueError(f"{label}: {type(value).__name__} has no {key!r}")
    if isinstance(value, dict) and key != "all":
        raise ValueError(f"{label}: there is no {key!r}; there is {', '.join(map(str, value)) or 'nothing'}")
    raise NotReady(f"{label} is not there yet")


def refuse(node: ast.AST) -> ValueError:
    """The error for a part of an expression that is not allowed."""
    return ValueError(f"an expression cannot use {ast.unparse(node)!r}")


def solve_constant(node: ast.Constant, names: Names) -> Any:
    """A written number, text or None."""
    if node.value is None or isinstance(node.value, (int, float, str)):
        return node.value
    raise refuse(node)


def solve_name(node: ast.Name, names: Names) -> Any:
    """The outputs of the node with this name, or a constant such as pi."""
    if node.id in names:
        return names[node.id]
    if node.id.lower() in constants:
        return constants[node.id.lower()]
    raise NotReady(f"{node.id} has no output yet")


def solve_attribute(node: ast.Attribute, names: Names) -> Any:
    """One output read with a dot, such as shot.image."""
    return lookup(solve(node.value, names), node.attr, ast.unparse(node))


def solve_subscript(node: ast.Subscript, names: Names) -> Any:
    """One item or a slice of a list, an array or a dict. A missing item is not ready yet."""
    value, label = solve(node.value, names), ast.unparse(node)
    if isinstance(node.slice, ast.Slice):
        return solve_slice(value, node.slice, label, names)
    key = solve(node.slice, names)
    if hasattr(value, "ndim") and not isinstance(key, int):
        raise ValueError(f"{label}: an array takes one whole number as index")
    if isinstance(value, dict):
        return lookup(value, key, label)
    if isinstance(key, int) and key < 0 and not is_written_number(node.slice):
        raise NotReady(f"{label} is not there yet: the index came out as {key}")
    try:
        return value[key]
    except IndexError as problem:
        raise NotReady(f"{label} is not there yet") from problem
    except TypeError as problem:
        raise ValueError(f"{label}: {problem}") from problem


def is_written_number(node: ast.AST) -> bool:
    """Whether the author wrote the number itself, such as -1 for the last item, and did not calculate it."""
    return isinstance(node.operand if isinstance(node, ast.UnaryOp) else node, ast.Constant)


def solve_slice(value: Any, part: ast.Slice, label: str, names: Names) -> Any:
    """value[first:last]. A slice cannot have a step."""
    if part.step is not None:
        raise ValueError(f"{label}: a slice cannot have a step")
    first = None if part.lower is None else solve(part.lower, names)
    last = None if part.upper is None else solve(part.upper, names)
    return value[first:last]


def solve_arithmetic(node: ast.BinOp, names: Names) -> Any:
    """The result of an arithmetic operator on two values."""
    left, right = solve(node.left, names), solve(node.right, names)
    if isinstance(node.op, ast.Pow):
        return power(left, right)
    if type(node.op) not in operators:
        raise refuse(node)
    sequences = (str, list, tuple)
    if isinstance(node.op, ast.Mult) and (isinstance(left, sequences) or isinstance(right, sequences)):
        raise ValueError("an expression can only multiply numbers")
    if isinstance(node.op, ast.Mod) and isinstance(left, str):
        raise ValueError("an expression cannot format text")
    return operators[type(node.op)](left, right)


def solve_sign(node: ast.UnaryOp, names: Names) -> Any:
    """The result of -, + or not on one value."""
    if type(node.op) not in operators:
        raise refuse(node)
    return operators[type(node.op)](solve(node.operand, names))


def solve_and_or(node: ast.BoolOp, names: Names) -> Any:
    """Like Python: the first value that decides the answer, and nothing after it is solved."""
    value = None
    for part in node.values:
        value = solve(part, names)
        if bool(value) != isinstance(node.op, ast.And):
            return value
    return value


def solve_comparison(node: ast.Compare, names: Names) -> bool:
    """Whether a comparison, which can be a chain such as a < b < c, is true."""
    left = solve(node.left, names)
    for op, part in zip(node.ops, node.comparators):
        right = solve(part, names)
        if not operators[type(op)](left, right):
            return False
        left = right
    return True


def solve_choice(node: ast.IfExp, names: Names) -> Any:
    """The value of x if c else y."""
    return solve(node.body if solve(node.test, names) else node.orelse, names)


def solve_list(node: ast.List | ast.Tuple, names: Names) -> list[Any]:
    """A written list or tuple, as a list."""
    return [solve(part, names) for part in node.elts]


def has_text_keys(node: ast.Dict) -> bool:
    """Whether every key of a written dict is text."""
    return all(isinstance(key, ast.Constant) and isinstance(key.value, str) for key in node.keys)


def solve_dict(node: ast.Dict, names: Names) -> Names:
    """A written dict with text keys."""
    if not has_text_keys(node):
        raise refuse(node)
    return {key.value: solve(part, names) for key, part in zip(node.keys, node.values)}


def solve_call(node: ast.Call, names: Names) -> Any:
    """The result of a call to first or to one of the allowed functions."""
    if not isinstance(node.func, ast.Name) or node.keywords:
        raise refuse(node)
    if node.func.id == "first":
        return solve_first(node, names)
    if node.func.id not in functions:
        raise ValueError(
            f"an expression cannot call {node.func.id}; it can call first, {', '.join(functions)}"
        )
    return functions[node.func.id](*[solve(part, names) for part in node.args])


def solve_first(node: ast.Call, names: Names) -> Any:
    """first(a, b, ...) is the first of its arguments that is ready."""
    for part in node.args:
        try:
            return solve(part, names)
        except NotReady:
            continue
    raise NotReady(f"{ast.unparse(node)}: none of these is there yet")


solvers = {
    ast.Constant: solve_constant,
    ast.Name: solve_name,
    ast.Attribute: solve_attribute,
    ast.Subscript: solve_subscript,
    ast.BinOp: solve_arithmetic,
    ast.UnaryOp: solve_sign,
    ast.BoolOp: solve_and_or,
    ast.Compare: solve_comparison,
    ast.IfExp: solve_choice,
    ast.List: solve_list,
    ast.Tuple: solve_list,
    ast.Dict: solve_dict,
    ast.Call: solve_call,
}


def solve(node: ast.AST, names: Names) -> Any:
    """The value of a node of the syntax tree, with names for the outputs of the workflow's nodes."""
    if type(node) not in solvers:
        raise refuse(node)
    return solvers[type(node)](node, names)


def evaluate(text: str, names: Names) -> Any:
    """The value of the text of an expression, without its braces."""
    return solve(parse(text), names)


def fill(value: Any, names: Names) -> Any:
    """value with every expression in it, at any depth, replaced by its result."""
    if is_expression(value):
        return evaluate(value[1:-1], names)
    if isinstance(value, dict):
        return {k: fill(v, names) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [fill(v, names) for v in value]
    return value


allowed = (*solvers, ast.Slice, ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.expr_context)


def references(text: str) -> list[tuple[str, list[str], bool]]:
    """What an expression reads, found without solving it, to check a workflow before it runs.

    Each entry is a name, the attributes read from it, and whether it is inside first(), where it may be not ready.
    An expression with something that is not allowed raises ValueError."""
    found: list[tuple[str, list[str], bool]] = []

    def walk(node: ast.AST, inside_first: bool) -> None:
        """Add what node reads to found."""
        check_allowed(node)
        if isinstance(node, ast.Call):
            for part in node.args:
                walk(part, inside_first or called_name(node) == "first")
            return
        attributes = []
        while isinstance(node, ast.Attribute):
            attributes.insert(0, node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            if node.id.lower() not in constants or attributes:
                found.append((node.id, attributes, inside_first))
        elif attributes:
            walk(node, inside_first)
        else:
            for part in ast.iter_child_nodes(node):
                walk(part, inside_first)

    walk(parse(text), False)
    return found


def called_name(node: ast.Call) -> str:
    """The name of the function that a call calls."""
    return node.func.id if isinstance(node.func, ast.Name) else ast.unparse(node.func)


def check_allowed(node: ast.AST) -> None:
    """Refuse a part of an expression that solve would refuse."""
    if not isinstance(node, allowed) or (isinstance(node, ast.Dict) and not has_text_keys(node)):
        raise ValueError(
            f"an expression cannot use {ast.unparse(node)!r}; it can use names, numbers, text, lists, "
            "dicts with text keys, arithmetic, comparisons, and, or, not, x if c else y, and calls"
        )
    if isinstance(node, ast.Call):
        if node.keywords:
            raise ValueError(f"an expression cannot name arguments: {ast.unparse(node)!r}")
        if called_name(node) != "first" and called_name(node) not in functions:
            raise ValueError(
                f"an expression cannot call {called_name(node)}; it can call first, {', '.join(functions)}"
            )


def expressions_in(value: Any) -> Iterator[str]:
    """Every expression in value, at any depth, without its braces."""
    if is_expression(value):
        yield value[1:-1]
    elif isinstance(value, dict):
        for part in value.values():
            yield from expressions_in(part)
    elif isinstance(value, (list, tuple)):
        for part in value:
            yield from expressions_in(part)
