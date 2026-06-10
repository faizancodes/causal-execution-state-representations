from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


LETTERS = ("A", "B", "C", "D")


@dataclass(frozen=True)
class PromptBundle:
    prompt: str
    choices: dict[str, int]
    correct_letter: str
    position_char_ends: dict[str, int]


def choose_answer_options(
    correct_output: int,
    rng: random.Random,
    required_outputs: list[int] | None = None,
) -> dict[str, int]:
    required = [correct_output]
    for value in required_outputs or []:
        if value not in required:
            required.append(value)
    if len(required) > 4:
        raise ValueError("At most four required answer outputs can be supplied.")
    digits = list(range(10))
    rng.shuffle(digits)
    options = list(required)
    for digit in digits:
        if digit not in options:
            options.append(digit)
        if len(options) == 4:
            break
    rng.shuffle(options)
    return {letter: value for letter, value in zip(LETTERS, options, strict=True)}


def build_mc_prompt(
    program: str,
    line_count: int,
    correct_output: int,
    rng: random.Random,
    choices: dict[str, int] | None = None,
    prompt_style: str = "research_plan",
) -> PromptBundle:
    if choices is None:
        choices = choose_answer_options(correct_output, rng)
    correct_letters = [letter for letter, value in choices.items() if value == correct_output]
    if len(correct_letters) != 1:
        raise ValueError(f"Correct output {correct_output} must appear exactly once in choices.")
    correct_letter = correct_letters[0]

    choice_lines = [f"{letter}. {choices[letter]}" for letter in LETTERS]
    if prompt_style == "research_plan":
        prefix = "What is the output of this Python program?\n```python\n"
        suffix = "\n```\n\nChoose the correct answer:\n" + "\n".join(choice_lines) + "\n\nAnswer:"
    elif prompt_style == "strict_mc":
        prefix = (
            "You are a careful Python interpreter. Compute the exact output of the program.\n"
            "Reply with only one letter: A, B, C, or D.\n\n"
            "Program:\n```python\n"
        )
        suffix = "\n```\n\nChoices:\n" + "\n".join(choice_lines) + "\n\nAnswer:"
    else:
        raise ValueError(f"Unknown prompt_style: {prompt_style}")
    prompt = prefix + program + suffix

    code_start = len(prefix)
    lines = program.splitlines()
    if len(lines) != line_count:
        raise ValueError(f"Expected {line_count} lines, got {len(lines)}.")

    position_char_ends: dict[str, int] = {"after_instruction": code_start}
    cursor = code_start
    for idx, line in enumerate(lines, start=1):
        cursor += len(line)
        position_char_ends[f"after_line_{idx}"] = cursor
        if line.lstrip().startswith("print("):
            position_char_ends["after_print"] = cursor
        if idx != len(lines):
            cursor += 1
    position_char_ends["answer"] = len(prompt)
    if "after_print" not in position_char_ends:
        position_char_ends["after_print"] = position_char_ends[f"after_line_{line_count}"]

    return PromptBundle(
        prompt=prompt,
        choices=choices,
        correct_letter=correct_letter,
        position_char_ends=position_char_ends,
    )


def attach_prompt(
    example: dict[str, Any],
    rng: random.Random,
    choices: dict[str, int] | None = None,
    prompt_style: str = "research_plan",
) -> dict[str, Any]:
    bundle = build_mc_prompt(
        program=example["program"],
        line_count=example["line_count"],
        correct_output=example["final_output"],
        rng=rng,
        choices=choices,
        prompt_style=prompt_style,
    )
    out = dict(example)
    out["prompt"] = bundle.prompt
    out["choices"] = bundle.choices
    out["correct_letter"] = bundle.correct_letter
    out["position_char_ends"] = bundle.position_char_ends
    out["prompt_style"] = prompt_style
    return out
