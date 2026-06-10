from __future__ import annotations

import random

import pandas as pd

from cesr.datasets import audit_examples, generate_examples
from cesr.io import load_config
from cesr.mlx_screening import parse_generated_letter
from cesr.prompts import build_mc_prompt, choose_answer_options
from cesr.screening import select_examples, summarize_candidate, write_screen_report
from cesr.stats import rescue_fraction


def test_answer_choices_are_unique_and_include_required_outputs():
    rng = random.Random(0)
    choices = choose_answer_options(3, rng, required_outputs=[7])
    assert len(choices) == 4
    assert len(set(choices.values())) == 4
    assert 3 in choices.values()
    assert 7 in choices.values()


def test_prompt_positions_are_within_prompt():
    rng = random.Random(0)
    program = "x = 2\nx = (x + 3) % 10\nprint(x)"
    bundle = build_mc_prompt(program, 3, 5, rng)
    assert bundle.position_char_ends["after_line_1"] < bundle.position_char_ends["after_line_2"]
    assert bundle.position_char_ends["after_print"] < bundle.position_char_ends["answer"]
    assert bundle.prompt[bundle.position_char_ends["after_line_1"] - 1] == "2"
    assert bundle.choices[bundle.correct_letter] == 5


def test_generated_dataset_passes_static_audit():
    config = load_config("configs/smoke.yaml")
    examples, pairs = generate_examples(config)
    errors = audit_examples(examples) + audit_examples(pairs)
    assert not errors
    assert examples
    assert pairs


def test_clean_corrupt_pairs_have_identical_choices_and_different_answers():
    config = load_config("configs/smoke.yaml")
    _, pairs = generate_examples(config)
    by_pair = {}
    for row in pairs:
        by_pair.setdefault(row["pair_id"], {})[row["pair_role"]] = row
    for roles in by_pair.values():
        clean = roles["clean"]
        corrupt = roles["corrupt"]
        assert clean["choices"] == corrupt["choices"]
        assert clean["final_output"] != corrupt["final_output"]
        assert clean["correct_letter"] != corrupt["correct_letter"]


def test_overwrite_pairs_share_first_assignment_but_change_second_assignment():
    config = load_config("configs/gemma4_e2b_overwrite.yaml")
    _, pairs = generate_examples(config)
    by_pair = {}
    for row in pairs:
        by_pair.setdefault(row["pair_id"], {})[row["pair_role"]] = row
    assert by_pair
    for roles in by_pair.values():
        clean = roles["clean"]
        corrupt = roles["corrupt"]
        clean_lines = clean["program"].splitlines()
        corrupt_lines = corrupt["program"].splitlines()
        assert clean_lines[0] == corrupt_lines[0]
        assert clean_lines[1] != corrupt_lines[1]
        assert clean["labels_by_position"]["after_line_1"]["x"] == corrupt["labels_by_position"]["after_line_1"]["x"]
        assert clean["labels_by_position"]["after_line_2"]["x"] != corrupt["labels_by_position"]["after_line_2"]["x"]
        assert clean["final_output"] != corrupt["final_output"]


def test_arithmetic_update_small_examples_and_pairs_are_minimal_computation():
    config = load_config("configs/gemma4_e2b_arithmetic_update.yaml")
    examples, pairs = generate_examples(config)
    assert examples
    for ex in examples:
        if ex["task_family"] != "arithmetic_update_small":
            continue
        a = ex["operands"]["a"]
        b = ex["operands"]["b"]
        assert 1 <= a <= 8
        assert 1 <= b
        assert a + b <= 9
        assert ex["labels_by_position"]["after_line_1"]["x"] == a
        assert ex["labels_by_position"]["after_line_2"]["x"] == a + b
        assert ex["final_output"] == a + b

    by_pair = {}
    for row in pairs:
        by_pair.setdefault(row["pair_id"], {})[row["pair_role"]] = row
    assert by_pair
    for roles in by_pair.values():
        clean = roles["clean"]
        corrupt = roles["corrupt"]
        clean_lines = clean["program"].splitlines()
        corrupt_lines = corrupt["program"].splitlines()
        assert clean_lines[0] == corrupt_lines[0]
        assert clean_lines[1] != corrupt_lines[1]
        assert clean_lines[2] == corrupt_lines[2]
        assert clean["operands"]["a"] == corrupt["operands"]["a"]
        assert clean["operands"]["b"] != corrupt["operands"]["b"]
        assert clean["labels_by_position"]["after_line_1"]["x"] == corrupt["labels_by_position"]["after_line_1"]["x"]
        assert clean["labels_by_position"]["after_line_2"]["x"] != corrupt["labels_by_position"]["after_line_2"]["x"]
        assert clean["final_output"] != corrupt["final_output"]


def test_screening_selection_preserves_all_splits():
    config = load_config("configs/gemma4_e2b_arithmetic_update.yaml")
    examples, _ = generate_examples(config)
    selected = select_examples(examples, max_examples=50, seed=0)
    assert len(selected) == 50
    assert {ex["split"] for ex in selected} == {
        "train_random",
        "test_random",
        "test_var",
        "test_template",
        "test_format",
    }


def test_screening_gate_requires_full_scope_for_gate_pass():
    gate = {
        "overall_min_accuracy": 0.75,
        "heldout_min_accuracy": 0.70,
        "shortcut_margin": 0.50,
        "max_predicted_letter_share": 0.55,
    }
    rows = []
    for split in ["train_random", "test_random", "test_var", "test_template", "test_format"]:
        for idx in range(20):
            rows.append(
                {
                    "split": split,
                    "correct": True,
                    "predicted_letter": "ABCD"[idx % 4],
                    "pred_eq_computed": True,
                    "pred_eq_stale": False,
                    "pred_eq_operand_b": False,
                }
            )
    smoke = summarize_candidate(
        rows,
        status="ok",
        error=None,
        candidate={"name": "candidate", "model_id": "local/model"},
        seconds=1.0,
        screened_n=100,
        total_n=560,
        gate=gate,
    )
    assert smoke["screen_pass"] is True
    assert smoke["gate_pass"] is False
    assert smoke["full_gate_required"] is True

    full = summarize_candidate(
        rows,
        status="ok",
        error=None,
        candidate={"name": "candidate", "model_id": "local/model"},
        seconds=1.0,
        screened_n=100,
        total_n=100,
        gate=gate,
    )
    assert full["screen_pass"] is True
    assert full["gate_pass"] is True


def test_parse_generated_letter():
    assert parse_generated_letter("A") == "A"
    assert parse_generated_letter("  c.") == "C"
    assert parse_generated_letter("The answer is D") == "D"
    assert parse_generated_letter("no valid option") is None


def test_screen_report_uses_mlx_gate(tmp_path):
    report_path = tmp_path / "report.md"
    config = {
        "run_id": "mlx_gate_test",
        "mlx_screening": {
            "gate": {
                "overall_min_accuracy": 0.91,
                "heldout_min_accuracy": 0.82,
                "shortcut_margin": 0.73,
                "max_predicted_letter_share": 0.44,
            }
        },
        "outputs": {"screen_report_md": str(report_path)},
    }
    write_screen_report(config, pd.DataFrame())
    text = report_path.read_text(encoding="utf-8")
    assert "- Overall accuracy >= 0.91" in text
    assert "- Every held-out split accuracy >= 0.82" in text
    assert "- Computed-output rate beats stale/operand shortcuts by >= 0.73" in text
    assert "- Max predicted-letter share <= 0.44" in text


def test_rescue_fraction_formula():
    assert rescue_fraction(ld_clean=4.0, ld_corrupt=-2.0, ld_patched=1.0) == 0.5
