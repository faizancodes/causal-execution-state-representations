from __future__ import annotations

import hashlib
import random
from typing import Any, Callable

from cesr.prompts import attach_prompt, choose_answer_options


TRAIN_VARS = {
    "x": ["x", "z", "n"],
    "y": ["y", "w", "m"],
    "i": ["i", "j", "k"],
}
HELDOUT_VARS = {
    "x": ["foo", "total", "value", "acc"],
    "y": ["bar", "other", "tmp", "result"],
    "i": ["idx", "step", "count", "pos"],
}


def stable_id(*parts: object) -> str:
    payload = "|".join(str(part) for part in parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def expr(lhs: str, op: str, rhs: str | int, style: str) -> str:
    if style == "compact":
        return f"{lhs}{op}{rhs}"
    return f"{lhs} {op} {rhs}"


def assign(var: str, value: str | int, style: str) -> str:
    if style == "compact":
        return f"{var}={value}"
    return f"{var} = {value}"


def mod_expr(inner: str, style: str) -> str:
    if style == "compact":
        return f"({inner})%10"
    return f"({inner}) % 10"


def labels_for_lines(states: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {f"after_line_{idx}": state for idx, state in enumerate(states, start=1)}


def with_common_fields(
    family: str,
    split: str,
    template_id: str,
    style: str,
    var_names: dict[str, str],
    lines: list[str],
    states: list[dict[str, Any]],
    final_output: int,
    seed_parts: tuple[Any, ...],
) -> dict[str, Any]:
    labels = labels_for_lines(states)
    labels["after_print"] = states[-1]
    labels["answer"] = states[-1]
    example_id = stable_id(family, split, template_id, style, seed_parts, lines)
    return {
        "example_id": example_id,
        "task_family": family,
        "split": split,
        "template_id": template_id,
        "format_style": style,
        "var_names": var_names,
        "program": "\n".join(lines),
        "line_count": len(lines),
        "states": states,
        "labels_by_position": labels,
        "final_output": final_output,
    }


def make_straight_line(
    rng: random.Random,
    split: str,
    template_id: str,
    style: str,
    x_name: str,
    forced_x0: int | None = None,
    forced_a: int | None = None,
    forced_b: int | None = None,
    forced_c: int | None = None,
) -> dict[str, Any]:
    x0 = rng.randrange(10) if forced_x0 is None else forced_x0
    a = rng.randrange(1, 10) if forced_a is None else forced_a
    b = rng.randrange(1, 10) if forced_b is None else forced_b
    c = rng.randrange(1, 10) if forced_c is None else forced_c
    x = x_name

    lines = [assign(x, x0, style)]
    states = [{"x": x0, "y": None, "branch_taken": None, "final_output": None}]
    if template_id == "add_mul":
        x1 = (x0 + a) % 10
        lines.append(assign(x, mod_expr(expr(x, "+", a, style), style), style))
        states.append({"x": x1, "y": None, "branch_taken": None, "final_output": None})
        x2 = (x1 * b) % 10
        lines.append(assign(x, mod_expr(expr(x, "*", b, style), style), style))
    elif template_id == "mul_add":
        x1 = (x0 * b) % 10
        lines.append(assign(x, mod_expr(expr(x, "*", b, style), style), style))
        states.append({"x": x1, "y": None, "branch_taken": None, "final_output": None})
        x2 = (x1 + a) % 10
        lines.append(assign(x, mod_expr(expr(x, "+", a, style), style), style))
    elif template_id == "affine_sub":
        inner = f"{b}*{x}+{a}" if style == "compact" else f"{b} * {x} + {a}"
        x1 = (b * x0 + a) % 10
        lines.append(assign(x, mod_expr(inner, style), style))
        states.append({"x": x1, "y": None, "branch_taken": None, "final_output": None})
        x2 = (x1 - c) % 10
        lines.append(assign(x, mod_expr(expr(x, "-", c, style), style), style))
    else:
        raise ValueError(f"Unknown straight-line template: {template_id}")
    states.append({"x": x2, "y": None, "branch_taken": None, "final_output": x2})
    lines.append(f"print({x})")
    states.append({"x": x2, "y": None, "branch_taken": None, "final_output": x2})
    ex = with_common_fields(
        "straight_line",
        split,
        template_id,
        style,
        {"x": x},
        lines,
        states,
        x2,
        (x0, a, b, c),
    )
    ex["operands"] = {"x0": x0, "a": a, "b": b, "c": c}
    return ex


def make_single_variable_easy(
    rng: random.Random,
    split: str,
    template_id: str,
    style: str,
    x_name: str,
    forced_x0: int | None = None,
) -> dict[str, Any]:
    x0 = rng.randrange(10) if forced_x0 is None else forced_x0
    a = rng.randrange(1, 10)
    x = x_name
    lines = [assign(x, x0, style)]
    states = [{"x": x0, "y": None, "branch_taken": None, "final_output": None}]
    if template_id == "copy":
        final = x0
    elif template_id == "add_once":
        final = (x0 + a) % 10
        lines.append(assign(x, mod_expr(expr(x, "+", a, style), style), style))
        states.append({"x": final, "y": None, "branch_taken": None, "final_output": None})
    elif template_id == "mul_once":
        final = (x0 * a) % 10
        lines.append(assign(x, mod_expr(expr(x, "*", a, style), style), style))
        states.append({"x": final, "y": None, "branch_taken": None, "final_output": None})
    else:
        raise ValueError(f"Unknown easy template: {template_id}")
    lines.append(f"print({x})")
    states.append({"x": final, "y": None, "branch_taken": None, "final_output": final})
    return with_common_fields(
        "single_variable_easy",
        split,
        template_id,
        style,
        {"x": x},
        lines,
        states,
        final,
        (x0, a),
    )


def make_overwrite_state(
    rng: random.Random,
    split: str,
    template_id: str,
    style: str,
    x_name: str,
    forced_x0: int | None = None,
    forced_x1: int | None = None,
) -> dict[str, Any]:
    if template_id != "overwrite":
        raise ValueError(f"Unknown overwrite template: {template_id}")
    x0 = rng.randrange(10) if forced_x0 is None else forced_x0
    x1 = rng.randrange(10) if forced_x1 is None else forced_x1
    x = x_name
    lines = [
        assign(x, x0, style),
        assign(x, x1, style),
        f"print({x})",
    ]
    states = [
        {"x": x0, "y": None, "branch_taken": None, "final_output": None},
        {"x": x1, "y": None, "branch_taken": None, "final_output": None},
        {"x": x1, "y": None, "branch_taken": None, "final_output": x1},
    ]
    return with_common_fields(
        "overwrite_state",
        split,
        template_id,
        style,
        {"x": x},
        lines,
        states,
        x1,
        (x0, x1),
    )


def make_arithmetic_update_small(
    rng: random.Random,
    split: str,
    template_id: str,
    style: str,
    x_name: str,
    forced_a: int | None = None,
    forced_b: int | None = None,
) -> dict[str, Any]:
    if template_id not in {"add_update", "add_commuted"}:
        raise ValueError(f"Unknown arithmetic-update template: {template_id}")
    a = rng.randrange(1, 9) if forced_a is None else forced_a
    if not (1 <= a <= 8):
        raise ValueError(f"arithmetic_update_small requires 1 <= a <= 8, got {a}")
    max_b = 9 - a
    b = rng.randrange(1, max_b + 1) if forced_b is None else forced_b
    if not (1 <= b <= max_b):
        raise ValueError(f"arithmetic_update_small requires 1 <= b <= {max_b}, got {b}")
    final = a + b
    x = x_name
    update_expr = expr(x, "+", b, style)
    if template_id == "add_commuted":
        update_expr = expr(b, "+", x, style)
    lines = [
        assign(x, a, style),
        assign(x, update_expr, style),
        f"print({x})",
    ]
    states = [
        {"x": a, "y": None, "branch_taken": None, "final_output": None},
        {"x": final, "y": None, "branch_taken": None, "final_output": None},
        {"x": final, "y": None, "branch_taken": None, "final_output": final},
    ]
    ex = with_common_fields(
        "arithmetic_update_small",
        split,
        template_id,
        style,
        {"x": x},
        lines,
        states,
        final,
        (a, b),
    )
    ex["operands"] = {"a": a, "b": b}
    return ex


def make_arithmetic_update_two_step(
    rng: random.Random,
    split: str,
    template_id: str,
    style: str,
    x_name: str,
    forced_a: int | None = None,
    forced_b: int | None = None,
    forced_c: int | None = None,
) -> dict[str, Any]:
    if template_id not in {"add_chain", "add_chain_commuted"}:
        raise ValueError(f"Unknown two-step arithmetic-update template: {template_id}")
    a = rng.randrange(1, 8) if forced_a is None else forced_a
    if not (1 <= a <= 7):
        raise ValueError(f"arithmetic_update_two_step requires 1 <= a <= 7, got {a}")
    max_b = 8 - a
    b = rng.randrange(1, max_b + 1) if forced_b is None else forced_b
    if not (1 <= b <= max_b):
        raise ValueError(f"arithmetic_update_two_step requires 1 <= b <= {max_b}, got {b}")
    max_c = 9 - a - b
    c = rng.randrange(1, max_c + 1) if forced_c is None else forced_c
    if not (1 <= c <= max_c):
        raise ValueError(f"arithmetic_update_two_step requires 1 <= c <= {max_c}, got {c}")
    x1 = a + b
    final = a + b + c
    x = x_name
    update_b = expr(x, "+", b, style)
    update_c = expr(x, "+", c, style)
    if template_id == "add_chain_commuted":
        update_b = expr(b, "+", x, style)
        update_c = expr(c, "+", x, style)
    lines = [
        assign(x, a, style),
        assign(x, update_b, style),
        assign(x, update_c, style),
        f"print({x})",
    ]
    states = [
        {"x": a, "y": None, "branch_taken": None, "final_output": None},
        {"x": x1, "y": None, "branch_taken": None, "final_output": None},
        {"x": final, "y": None, "branch_taken": None, "final_output": final},
        {"x": final, "y": None, "branch_taken": None, "final_output": final},
    ]
    ex = with_common_fields(
        "arithmetic_update_two_step",
        split,
        template_id,
        style,
        {"x": x},
        lines,
        states,
        final,
        (a, b, c),
    )
    ex["operands"] = {"a": a, "b": b, "c": c}
    return ex


def make_two_variable(
    rng: random.Random,
    split: str,
    template_id: str,
    style: str,
    x_name: str,
    y_name: str,
    forced_x0: int | None = None,
) -> dict[str, Any]:
    x0 = rng.randrange(10) if forced_x0 is None else forced_x0
    y0 = rng.randrange(10)
    a = rng.randrange(1, 10)
    b = rng.randrange(1, 4)
    x, y = x_name, y_name
    lines = [assign(x, x0, style), assign(y, y0, style)]
    states = [
        {"x": x0, "y": None, "branch_taken": None, "final_output": None},
        {"x": x0, "y": y0, "branch_taken": None, "final_output": None},
    ]
    if template_id == "xy_yupdate":
        x1 = (x0 + y0) % 10
        lines.append(assign(x, mod_expr(expr(x, "+", y, style), style), style))
        states.append({"x": x1, "y": y0, "branch_taken": None, "final_output": None})
        inner = f"{b}*{x}+{a}" if style == "compact" else f"{b} * {x} + {a}"
        y1 = (b * x1 + a) % 10
        lines.append(assign(y, mod_expr(inner, style), style))
    elif template_id == "yx_xupdate":
        y1_pre = (y0 + x0) % 10
        lines.append(assign(y, mod_expr(expr(y, "+", x, style), style), style))
        states.append({"x": x0, "y": y1_pre, "branch_taken": None, "final_output": None})
        y1 = y1_pre
        x1 = (b * y1 + a) % 10
        inner = f"{b}*{y}+{a}" if style == "compact" else f"{b} * {y} + {a}"
        lines.append(assign(x, mod_expr(inner, style), style))
        states.append({"x": x1, "y": y1, "branch_taken": None, "final_output": None})
        lines.append(f"print({x})")
        states.append({"x": x1, "y": y1, "branch_taken": None, "final_output": x1})
        return with_common_fields(
            "two_variable",
            split,
            template_id,
            style,
            {"x": x, "y": y},
            lines,
            states,
            x1,
            (x0, y0, a, b),
        )
    else:
        raise ValueError(f"Unknown two-variable template: {template_id}")
    states.append({"x": x1, "y": y1, "branch_taken": None, "final_output": None})
    lines.append(f"print({y})")
    states.append({"x": x1, "y": y1, "branch_taken": None, "final_output": y1})
    return with_common_fields(
        "two_variable",
        split,
        template_id,
        style,
        {"x": x, "y": y},
        lines,
        states,
        y1,
        (x0, y0, a, b),
    )


def make_branch(
    rng: random.Random,
    split: str,
    template_id: str,
    style: str,
    x_name: str,
    y_name: str,
    forced_x0: int | None = None,
) -> dict[str, Any]:
    x0 = rng.randrange(10) if forced_x0 is None else forced_x0
    a = rng.randrange(1, 10)
    b = rng.randrange(1, 10)
    x, y = x_name, y_name
    taken = (x0 % 2 == 0) if template_id == "even_branch" else (x0 >= 5)
    true_value = (x0 + a) % 10
    false_value = (x0 + b) % 10
    y_final = true_value if taken else false_value
    cond = f"{x} % 2 == 0" if template_id == "even_branch" else f"{x} >= 5"
    if style == "compact":
        cond = cond.replace(" ", "")
    lines = [
        assign(x, x0, style),
        f"if {cond}:",
        f"    {assign(y, mod_expr(expr(x, '+', a, style), style), style)}",
        "else:",
        f"    {assign(y, mod_expr(expr(x, '+', b, style), style), style)}",
        f"print({y})",
    ]
    states = [
        {"x": x0, "y": None, "branch_taken": None, "final_output": None},
        {"x": x0, "y": None, "branch_taken": taken, "final_output": None},
        {"x": x0, "y": true_value if taken else None, "branch_taken": taken, "final_output": None},
        {"x": x0, "y": true_value if taken else None, "branch_taken": taken, "final_output": None},
        {"x": x0, "y": y_final, "branch_taken": taken, "final_output": None},
        {"x": x0, "y": y_final, "branch_taken": taken, "final_output": y_final},
    ]
    return with_common_fields(
        "branch",
        split,
        template_id,
        style,
        {"x": x, "y": y},
        lines,
        states,
        y_final,
        (x0, a, b),
    )


def make_unrolled_loop(
    rng: random.Random,
    split: str,
    template_id: str,
    style: str,
    x_name: str,
    i_name: str,
    forced_x0: int | None = None,
) -> dict[str, Any]:
    x0 = rng.randrange(10) if forced_x0 is None else forced_x0
    x, i = x_name, i_name
    lines = [assign(x, x0, style)]
    states = [{"x": x0, "y": None, "i": None, "branch_taken": None, "final_output": None}]
    current = x0
    for step in range(3):
        lines.append(assign(i, step, style))
        states.append({"x": current, "y": None, "i": step, "branch_taken": None, "final_output": None})
        if template_id == "add_i":
            current = (current + step) % 10
            update = expr(x, "+", i, style)
        elif template_id == "mul_add_i":
            current = (2 * current + step) % 10
            update = f"2*{x}+{i}" if style == "compact" else f"2 * {x} + {i}"
        else:
            raise ValueError(f"Unknown unrolled-loop template: {template_id}")
        lines.append(assign(x, mod_expr(update, style), style))
        states.append({"x": current, "y": None, "i": step, "branch_taken": None, "final_output": None})
    lines.append(f"print({x})")
    states.append({"x": current, "y": None, "i": 2, "branch_taken": None, "final_output": current})
    return with_common_fields(
        "unrolled_loop",
        split,
        template_id,
        style,
        {"x": x, "i": i},
        lines,
        states,
        current,
        (x0,),
    )


def make_compact_loop(
    rng: random.Random,
    split: str,
    template_id: str,
    style: str,
    x_name: str,
    i_name: str,
    forced_x0: int | None = None,
) -> dict[str, Any]:
    x0 = rng.randrange(10) if forced_x0 is None else forced_x0
    x, i = x_name, i_name
    current = x0
    for step in range(3):
        current = (current + step) % 10 if template_id == "add_i" else (2 * current + step) % 10
    update = expr(x, "+", i, style) if template_id == "add_i" else (
        f"2*{x}+{i}" if style == "compact" else f"2 * {x} + {i}"
    )
    lines = [
        assign(x, x0, style),
        f"for {i} in range(3):",
        f"    {assign(x, mod_expr(update, style), style)}",
        f"print({x})",
    ]
    states = [
        {"x": x0, "y": None, "i": None, "branch_taken": None, "final_output": None},
        {"x": x0, "y": None, "i": None, "branch_taken": None, "final_output": None},
        {"x": current, "y": None, "i": 2, "branch_taken": None, "final_output": None},
        {"x": current, "y": None, "i": 2, "branch_taken": None, "final_output": current},
    ]
    return with_common_fields(
        "compact_loop",
        split,
        template_id,
        style,
        {"x": x, "i": i},
        lines,
        states,
        current,
        (x0,),
    )


Generator = Callable[[random.Random, str, str, str, str, str | None, int | None], dict[str, Any]]


def pick_names(rng: random.Random, heldout: bool, needs_y: bool, needs_i: bool) -> dict[str, str]:
    pool = HELDOUT_VARS if heldout else TRAIN_VARS
    names = {"x": rng.choice(pool["x"])}
    if needs_y:
        names["y"] = rng.choice(pool["y"])
    if needs_i:
        names["i"] = rng.choice(pool["i"])
    return names


def make_example(
    rng: random.Random,
    family: str,
    split: str,
    template_id: str,
    style: str,
    heldout_vars: bool,
    forced_x0: int | None = None,
) -> dict[str, Any]:
    if family == "straight_line":
        names = pick_names(rng, heldout_vars, needs_y=False, needs_i=False)
        return make_straight_line(rng, split, template_id, style, names["x"], forced_x0)
    if family == "copy_value":
        names = pick_names(rng, heldout_vars, needs_y=False, needs_i=False)
        return make_single_variable_easy(rng, split, "copy", style, names["x"], forced_x0)
    if family == "overwrite_state":
        names = pick_names(rng, heldout_vars, needs_y=False, needs_i=False)
        return make_overwrite_state(rng, split, template_id, style, names["x"], forced_x0)
    if family == "arithmetic_update_small":
        names = pick_names(rng, heldout_vars, needs_y=False, needs_i=False)
        return make_arithmetic_update_small(rng, split, template_id, style, names["x"], forced_x0)
    if family == "arithmetic_update_two_step":
        names = pick_names(rng, heldout_vars, needs_y=False, needs_i=False)
        return make_arithmetic_update_two_step(rng, split, template_id, style, names["x"], forced_x0)
    if family == "single_variable_easy":
        names = pick_names(rng, heldout_vars, needs_y=False, needs_i=False)
        return make_single_variable_easy(rng, split, template_id, style, names["x"], forced_x0)
    if family == "two_variable":
        names = pick_names(rng, heldout_vars, needs_y=True, needs_i=False)
        return make_two_variable(rng, split, template_id, style, names["x"], names["y"], forced_x0)
    if family == "branch":
        names = pick_names(rng, heldout_vars, needs_y=True, needs_i=False)
        return make_branch(rng, split, template_id, style, names["x"], names["y"], forced_x0)
    if family == "unrolled_loop":
        names = pick_names(rng, heldout_vars, needs_y=False, needs_i=True)
        return make_unrolled_loop(rng, split, template_id, style, names["x"], names["i"], forced_x0)
    if family == "compact_loop":
        names = pick_names(rng, heldout_vars, needs_y=False, needs_i=True)
        return make_compact_loop(rng, split, template_id, style, names["x"], names["i"], forced_x0)
    raise ValueError(f"Unknown family: {family}")


TRAIN_TEMPLATES = {
    "copy_value": ["copy"],
    "overwrite_state": ["overwrite"],
    "arithmetic_update_small": ["add_update"],
    "arithmetic_update_two_step": ["add_chain"],
    "single_variable_easy": ["copy", "add_once", "mul_once"],
    "straight_line": ["add_mul", "mul_add"],
    "two_variable": ["xy_yupdate"],
    "branch": ["even_branch"],
    "unrolled_loop": ["add_i"],
    "compact_loop": ["add_i"],
}
HELDOUT_TEMPLATES = {
    "copy_value": ["copy"],
    "overwrite_state": ["overwrite"],
    "arithmetic_update_small": ["add_commuted"],
    "arithmetic_update_two_step": ["add_chain_commuted"],
    "single_variable_easy": ["add_once", "mul_once"],
    "straight_line": ["affine_sub"],
    "two_variable": ["yx_xupdate"],
    "branch": ["threshold_branch"],
    "unrolled_loop": ["mul_add_i"],
    "compact_loop": ["mul_add_i"],
}


def generate_examples(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seed = int(config.get("seed", 0))
    rng = random.Random(seed)
    ds = config["dataset"]
    families = ds["families"]
    n_train = int(ds["n_train_per_family"])
    n_test = int(ds["n_test_per_family"])
    n_pairs = int(ds["n_pairs_per_family"])
    prompt_style = ds.get("prompt_style", "research_plan")

    examples: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []

    split_specs = [
        ("train_random", n_train, False, "normal", TRAIN_TEMPLATES),
        ("test_random", n_test, False, "normal", TRAIN_TEMPLATES),
        ("test_var", n_test, True, "normal", TRAIN_TEMPLATES),
        ("test_template", n_test, False, "normal", HELDOUT_TEMPLATES),
        ("test_format", n_test, False, "compact", TRAIN_TEMPLATES),
    ]

    for family in families:
        for split, count, heldout_vars, style, templates in split_specs:
            for idx in range(count):
                template_id = rng.choice(templates[family])
                ex = make_example(rng, family, split, template_id, style, heldout_vars)
                ex["example_id"] = stable_id(ex["example_id"], family, split, idx)
                ex = attach_prompt(ex, rng, prompt_style=prompt_style)
                examples.append(ex)

        for pair_idx in range(n_pairs):
            template_id = rng.choice(TRAIN_TEMPLATES[family])
            style = "normal"
            heldout_vars = False
            if family == "overwrite_state":
                names = pick_names(rng, heldout_vars, needs_y=False, needs_i=False)
                first_value = rng.randrange(10)
                clean_second = rng.randrange(10)
                corrupt_second = rng.choice([digit for digit in range(10) if digit != clean_second])
                clean = make_overwrite_state(
                    rng,
                    "patch_pairs",
                    "overwrite",
                    style,
                    names["x"],
                    forced_x0=first_value,
                    forced_x1=clean_second,
                )
                corrupt = make_overwrite_state(
                    rng,
                    "patch_pairs",
                    "overwrite",
                    style,
                    names["x"],
                    forced_x0=first_value,
                    forced_x1=corrupt_second,
                )
            elif family == "arithmetic_update_small":
                names = pick_names(rng, heldout_vars, needs_y=False, needs_i=False)
                a = rng.randrange(1, 8)
                clean_b = rng.randrange(1, 10 - a)
                corrupt_b = rng.choice([b for b in range(1, 10 - a) if b != clean_b])
                clean = make_arithmetic_update_small(
                    rng,
                    "patch_pairs",
                    "add_update",
                    style,
                    names["x"],
                    forced_a=a,
                    forced_b=clean_b,
                )
                corrupt = make_arithmetic_update_small(
                    rng,
                    "patch_pairs",
                    "add_update",
                    style,
                    names["x"],
                    forced_a=a,
                    forced_b=corrupt_b,
                )
            elif family == "arithmetic_update_two_step":
                # Hold lines 2-3 (b, c) fixed and vary only the line-1 literal a.
                # Pure addition makes the final a+b+c differ whenever a differs,
                # and c >= 1 keeps the intermediate a+b distinct from the final,
                # so every pair has a fully divergent trajectory and a
                # state-vs-answer gap at line 2.
                names = pick_names(rng, heldout_vars, needs_y=False, needs_i=False)
                pair_b = rng.randrange(1, 7)
                max_a = 8 - pair_b
                clean_a = rng.randrange(1, max_a + 1)
                corrupt_a = rng.choice([v for v in range(1, max_a + 1) if v != clean_a])
                pair_c = rng.randrange(1, 9 - pair_b - max(clean_a, corrupt_a) + 1)
                clean = make_arithmetic_update_two_step(
                    rng,
                    "patch_pairs",
                    template_id,
                    style,
                    names["x"],
                    forced_a=clean_a,
                    forced_b=pair_b,
                    forced_c=pair_c,
                )
                corrupt = make_arithmetic_update_two_step(
                    rng,
                    "patch_pairs",
                    template_id,
                    style,
                    names["x"],
                    forced_a=corrupt_a,
                    forced_b=pair_b,
                    forced_c=pair_c,
                )
            elif family == "straight_line":
                # Hold lines 2-3 (operands, template, names, style) fixed and vary
                # only the line-1 literal, so a patched intermediate state must be
                # carried through the remaining shared computation to change the
                # answer. Final outputs differing implies the full state
                # trajectory (x0, x1, x2) diverges, since lines 2-3 are
                # deterministic shared maps.
                names = pick_names(rng, heldout_vars, needs_y=False, needs_i=False)
                a = rng.randrange(1, 10)
                b = rng.randrange(1, 10)
                c = rng.randrange(1, 10)
                clean_x0 = rng.randrange(10)
                clean = make_straight_line(
                    rng,
                    "patch_pairs",
                    template_id,
                    style,
                    names["x"],
                    forced_x0=clean_x0,
                    forced_a=a,
                    forced_b=b,
                    forced_c=c,
                )
                corrupt = None
                candidates_x0 = [digit for digit in range(10) if digit != clean_x0]
                rng.shuffle(candidates_x0)
                for x0 in candidates_x0:
                    candidate = make_straight_line(
                        rng,
                        "patch_pairs",
                        template_id,
                        style,
                        names["x"],
                        forced_x0=x0,
                        forced_a=a,
                        forced_b=b,
                        forced_c=c,
                    )
                    if candidate["final_output"] != clean["final_output"]:
                        corrupt = candidate
                        break
            else:
                clean = make_example(rng, family, "patch_pairs", template_id, style, heldout_vars)
                corrupt = None
                for x0 in range(10):
                    candidate = make_example(rng, family, "patch_pairs", template_id, style, heldout_vars, forced_x0=x0)
                    if candidate["final_output"] != clean["final_output"]:
                        corrupt = candidate
                        break
            if corrupt is None:
                continue
            choices = choose_answer_options(
                clean["final_output"],
                rng,
                required_outputs=[corrupt["final_output"]],
            )
            pair_id = stable_id("pair", family, pair_idx, clean["program"], corrupt["program"])
            clean["example_id"] = stable_id(clean["example_id"], pair_id, "clean")
            corrupt["example_id"] = stable_id(corrupt["example_id"], pair_id, "corrupt")
            clean = attach_prompt(clean, rng, choices, prompt_style=prompt_style)
            corrupt = attach_prompt(corrupt, rng, choices, prompt_style=prompt_style)
            clean["pair_id"] = pair_id
            corrupt["pair_id"] = pair_id
            clean["pair_role"] = "clean"
            corrupt["pair_role"] = "corrupt"
            clean["paired_example_id"] = corrupt["example_id"]
            corrupt["paired_example_id"] = clean["example_id"]
            clean["clean_correct_letter"] = clean["correct_letter"]
            clean["corrupt_correct_letter"] = corrupt["correct_letter"]
            corrupt["clean_correct_letter"] = clean["correct_letter"]
            corrupt["corrupt_correct_letter"] = corrupt["correct_letter"]
            pairs.extend([clean, corrupt])

    return examples, pairs


def audit_examples(examples: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    for ex in examples:
        if ex["example_id"] in seen_ids:
            errors.append(f"duplicate example_id: {ex['example_id']}")
        seen_ids.add(ex["example_id"])
        if ex["final_output"] not in range(10):
            errors.append(f"{ex['example_id']}: final_output outside digit range")
        if ex["choices"][ex["correct_letter"]] != ex["final_output"]:
            errors.append(f"{ex['example_id']}: correct_letter does not map to final_output")
        if len(set(ex["choices"].values())) != 4:
            errors.append(f"{ex['example_id']}: answer choices are not unique")
        if ex["line_count"] != len(ex["program"].splitlines()):
            errors.append(f"{ex['example_id']}: line_count mismatch")
        for pos, char_end in ex["position_char_ends"].items():
            if not (0 <= char_end <= len(ex["prompt"])):
                errors.append(f"{ex['example_id']}: bad char_end for {pos}")
        if ex["labels_by_position"]["answer"]["final_output"] != ex["final_output"]:
            errors.append(f"{ex['example_id']}: answer label disagrees with final_output")
    return errors
