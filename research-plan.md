This is a full end-to-end plan for the Causal Execution-State Circuits in Gemma 4 project, designed specifically for your 32 GB Apple M4 MacBook Pro and for a portfolio-quality mechanistic interpretability result.

The core idea is:

Build tiny programs where the true runtime state is known exactly, test whether Gemma 4 internally represents that state, and then causally intervene on those representations to see whether they actually affect the model’s answer.

This should not be “I trained a probe and got 92% accuracy.” The publishable version is:

Does the model causally use an execution-state representation, or is execution state merely decodable from activations without being part of the computation?

That distinction is the whole project.

⸻

0. Local feasibility and model choice

Your laptop is strong enough for this if the project is scoped correctly. Google’s Gemma 4 docs list E2B and E4B as the small on-device-oriented variants, with approximate inference memory requirements of 11.4 GB / 17.9 GB in BF16, 5.7 GB / 8.9 GB in SFP8, and 2.9 GB / 4.5 GB in Q4_0 for E2B/E4B respectively. The same table warns that these are only inference-load estimates and that KV cache, framework overhead, and fine-tuning/activation work require extra memory.  ￼

For this project, I would use:

Primary model:    Gemma 4 E4B-it
Replication:      Gemma 4 E2B-it
Precision plan:   develop on Q4/SFP8, confirm key results on BF16 if stable locally
Do not use:       12B/26B/31B for full local mechanistic work

MLX is the best Apple Silicon starting point; Google’s MLX guide explicitly describes MLX as an array framework for Apple silicon and gives a Gemma 4 E2B 4-bit local generation example.  ￼ For mechanistic work, you will need activation access, so expect to modify the model forward pass or use whatever local stack currently exposes hidden states cleanly.

⸻

Project title

Causal Execution-State Representations in a Local Code Language Model

A more Anthropic-style subtitle:

Distinguishing decodable program state from causally used computation in Gemma 4

Anthropic’s recent circuit-tracing work emphasizes causal graph descriptions, interpretability, sufficiency, and mechanistic faithfulness, not just correlational feature discovery.  ￼ Your project should mirror that standard at a smaller local scale.

⸻

1. Define the exact research question

The broad question is:

Does Gemma 4 internally track the runtime state of simple programs, and does that state representation causally influence its prediction of program output?

Make this precise with four subquestions.

Q1. Decodability:
Can variable values, branch outcomes, and final outputs be decoded from hidden states?
Q2. Temporal localization:
Do state representations appear only after the relevant code has been read?
Q3. Generalization:
Do the representations survive identifier renaming, formatting changes, and held-out program templates?
Q4. Causality:
If we patch or steer the candidate state representation, does the model’s predicted output change as if the program state had changed?

Your main claim should only be positive if Q4 works. Otherwise the result should be framed as:

Execution state is decodable but not shown to be causally used.

That negative result is still strong.

⸻

2. Decide what counts as success

Before writing code, define success criteria.

Strong positive result

You can claim a causal execution-state circuit if you show all of this:

1. The model behaviorally solves the task above chance.
2. A simple probe decodes current program state from specific layers/positions.
3. The decoded state generalizes to held-out templates and variable names.
4. Clean/corrupt activation patching causes the model to switch answers.
5. The patching effect is specific to the relevant state position/layer, not all positions.
6. Answer-choice controls rule out “letter patching” or output-token artifacts.

Strong negative result

You can publish a negative result if you show:

1. The model solves the task behaviorally.
2. State is linearly decodable from activations.
3. But patching the state representation does not causally change the output.
4. Multiple controls rule out implementation mistakes.

That would directly challenge overinterpretation of probing results.

Weak result to avoid

Avoid ending with only:

“I trained probes and they worked.”

That is not enough. The project stands out only if it includes causal tests.

⸻

3. Build the toy programming world

Start with a deliberately tiny Python-like language, not arbitrary Python. The goal is interpretability, not benchmark realism.

Phase 1 task: straight-line arithmetic

Use programs like:

x = 2
x = x + 3
x = x * 2
print(x)

Keep values small, ideally modulo 10 at first:

x = 2
x = (x + 3) % 10
x = (x * 2) % 10
print(x)

Why modulo 10? It keeps answers single-digit, making logit analysis much easier.

For each program, store the true state after each line:

{
  "program": "x = 2\nx = (x + 3) % 10\nx = (x * 2) % 10\nprint(x)",
  "states": [
    {"line": 1, "x": 2},
    {"line": 2, "x": 5},
    {"line": 3, "x": 0}
  ],
  "final_output": 0
}

This lets you ask whether the model represents x = 2, then x = 5, then x = 0 at the right places.

Phase 2 task: two-variable arithmetic

Add x and y:

x = 2
y = 4
x = (x + y) % 10
y = (2 * x + 1) % 10
print(y)

Now you can test whether the model distinguishes:

state of x
state of y
final answer
irrelevant variable

This is important because a model might only encode the final answer, not a structured execution state.

Phase 3 task: branches

Use simple conditional programs:

x = 4
if x % 2 == 0:
    y = (x + 3) % 10
else:
    y = (x + 7) % 10
print(y)

Labels:

x value
condition true/false
branch taken
y value
final output

This tests control flow.

Phase 4 task: unrolled loops

Do not start with compact loops. Start with unrolled loops:

x = 2
i = 0
x = (x + i) % 10
i = 1
x = (x + i) % 10
i = 2
x = (x + i) % 10
print(x)

This gives you explicit token positions for each update.

Only after that should you test compact loops:

x = 2
for i in range(3):
    x = (x + i) % 10
print(x)

The compact loop is harder because the model must simulate repeated execution internally without separate visible lines for each iteration. Treat that as an extension, not the first milestone.

⸻

4. Prompt design

Use two prompt formats: multiple choice first, free-form later.

Format A: multiple choice

This is best for causal patching.

What is the output of this Python program?
```python
x = 2
x = (x + 3) % 10
x = (x * 2) % 10
print(x)

Choose the correct answer:
A. 0
B. 3
C. 5
D. 8

Answer:

You score the model using the logits for `A`, `B`, `C`, `D`.
Important: randomize which letter is correct. Otherwise the model may learn answer-position artifacts.
## Format B: direct answer
Use this later for external validity.
```text
What is the output of this Python program? Answer with only the integer.
```python
x = 2
x = (x + 3) % 10
x = (x * 2) % 10
print(x)

Output:

For direct answers, compute log probability of the full correct answer token sequence. But for early experiments, multiple choice is much cleaner.
---
# 5. Dataset splits
The splits matter a lot. Random train/test splits are not enough.
Use four splits.
## Split 1: random examples
Basic sanity check.
```text
Train and test contain the same kinds of templates but different values.

Split 2: held-out variable names

Train:

x, y, z

Test:

foo, bar, total, acc, value

This tests whether probes rely on variable-name artifacts.

Split 3: held-out templates

Train templates:

x = (x + a) % 10
x = (x * b) % 10

Test templates:

x = (b * x + a) % 10
x = (x - a) % 10

This tests whether the representation is about state rather than memorized operation templates.

Split 4: held-out formatting

Train:

x = (x + 3) % 10

Test:

x=(x+3)%10

or:

x = (
    x + 3
) % 10

This tests whether the representation is robust to formatting.

⸻

6. Generate clean/corrupt pairs

Causal patching requires matched pairs.

A clean/corrupt pair should differ minimally but have different execution states and different final answers.

Example:

Clean:
x = 2
x = (x + 3) % 10
x = (x * 2) % 10
print(x)
Final: 0
Corrupt:
x = 3
x = (x + 3) % 10
x = (x * 2) % 10
print(x)
Final: 2

The answer choices should be identical across the pair:

A. 0
B. 2
C. 5
D. 8

Clean correct answer: A
Corrupt correct answer: B

This gives you a clean logit-difference metric:

LD_clean   = logit(A) - logit(B)
LD_corrupt = logit(A) - logit(B)

A successful patch from clean into corrupt should increase logit(A) - logit(B).

⸻

7. Build the behavioral baseline

Before doing any interpretability, check that the model can solve the tasks.

For each model and task family, measure:

accuracy
mean log probability of correct answer
logit margin between correct and strongest incorrect answer
sensitivity to formatting
sensitivity to variable renaming
sensitivity to misleading comments

Recommended minimums before doing causal work:

Straight-line arithmetic:    >70% accuracy
Two-variable arithmetic:     >55–60% accuracy
Branch tasks:                >55–60% accuracy
Unrolled loops:              >50–60% accuracy
Compact loops:               optional, likely harder

If accuracy is low, simplify the world. Do not force mechanistic analysis on a task the model cannot do.

⸻

8. Instrument activation capture

You need to save hidden states at specific positions.

Do not save every activation for every token at first. That will waste memory and make analysis slow.

Capture positions

For straight-line code, save activations at:

P0: after the prompt instruction
P1: after line 1
P2: after line 2
P3: after line 3
Pprint: after print(x)
Panswer: after "Answer:"

For two-variable programs, also save:

after assignments to x
after assignments to y
after lines where x and y interact

For branch programs, save:

after condition line
after true branch line
after false branch line
after print line
after Answer:

Capture layers

Start with:

all residual-stream layers if feasible
otherwise every 2nd layer
always include first, middle, and final layers

Save in a format like:

activations/
  model=gemma4-e4b-it/
    task=straight_line/
      split=train/
        layer_00.npy
        layer_02.npy
        ...

Each row should have metadata:

{
  "example_id": "abc123",
  "task_family": "straight_line",
  "template_id": "add_mul_mod",
  "position": "after_line_2",
  "layer": 12,
  "x_state": 5,
  "y_state": null,
  "final_output": 0,
  "correct_letter": "A",
  "corrupt_pair_id": "abc123_corrupt"
}

Engineering advice

Run one example or one small batch at a time. Save selected activations immediately to disk. Use float16 storage. Keep prompts under 1–2K tokens. Your 32 GB memory is enough if you are disciplined.

⸻

9. Train probes, but treat them as hypothesis generators

Use probes to find candidate layers and positions.

Start simple:

multinomial logistic regression
ridge regression
linear SVM
one-hidden-layer MLP only as a secondary check

Probe targets:

current x value
current y value
branch taken
final output
correct answer letter

The key probe is not final answer. The key probe is current state after each line.

Example:

Activation after line 2 → predict x after line 2
Activation after line 3 → predict x after line 3
Activation after line 1 → should not predict x after line 3

That last condition is important. Because the transformer is causal, activations after line 1 should not contain future execution state unless there is a data leak.

Probe controls

Run these controls:

1. Shuffled labels.
2. Random activations.
3. Held-out templates.
4. Held-out variable names.
5. Same final answer but different intermediate states.
6. Same intermediate state but different final answer.

You are trying to distinguish:

“this layer encodes x”

from:

“this layer encodes the final answer”
“this layer encodes the template”
“this layer encodes the answer letter”
“this probe is exploiting dataset artifacts”

Probe result figure

Your first major figure should be a heatmap:

x-axis: layer
y-axis: token position
color: probe accuracy for current x

A strong result would show something like:

After line 1: x-state decodable after line 1, not before
After line 2: updated x-state decodable after line 2
After line 3: updated x-state decodable after line 3
Answer position: final state strongly decodable

That would be a beautiful mechanistic-interp figure.

⸻

10. Build the causal patching experiment

This is the heart of the project.

Basic residual-stream patching

For each clean/corrupt pair:

Run clean prompt.
Save activation at layer L, position P.
Run corrupt prompt.
Replace corrupt activation at layer L, position P with clean activation.
Continue forward pass.
Measure whether the output shifts toward the clean answer.

Metric:

LD = logit(clean_correct_letter) - logit(corrupt_correct_letter)

Then compute rescue fraction:

rescue_fraction =
    (LD_patched - LD_corrupt) / (LD_clean - LD_corrupt)

Interpretation:

0.0  = patch did nothing
1.0  = patch fully restored clean behavior
>1.0 = patch over-restored
<0.0 = patch pushed in the wrong direction

First patching target

Start with the final answer position:

Patch residual stream at "Answer:" from clean into corrupt.

This should work if the model has computed the answer somewhere. It is a sanity check.

Then move earlier:

Patch after line 1.
Patch after line 2.
Patch after line 3.
Patch after print(x).

If state is causally represented, patching after the line where the state diverges should matter more than patching before it.

Expected causal pattern

For this pair:

Clean:   x = 2 → x = 5 → x = 0
Corrupt: x = 3 → x = 6 → x = 2

You might expect:

Patch after line 1: some effect
Patch after line 2: stronger effect
Patch after line 3: strongest effect
Patch unrelated instruction tokens: little effect

But do not assume this. The model might only compute the result near the final answer.

That would itself be interesting.

⸻

11. Localize the mechanism further

Once residual-stream patching finds a layer/position with high rescue, decompose it.

On your laptop, do this gradually.

Level 1: block-level patching

Patch only:

attention output
MLP output
post-block residual

For each candidate layer.

Ask:

Is the state update mostly in attention, MLP, or residual accumulation?

Level 2: value direction patching

Compute mean activation differences:

direction_x_equals_7_minus_2 =
    mean(activation | x=7) - mean(activation | x=2)

Then test:

activation += alpha * direction

or:

activation -= alpha * direction

Does the model’s answer shift as if x had changed?

This is weaker than full activation patching but useful for finding compact state directions.

Level 3: head-level or neuron-level only if necessary

Head-level patching can get expensive. Only do it after you know the layer and position.

A good local strategy:

1. Find top 2–4 important layers.
2. Test attention-vs-MLP in those layers.
3. Only then test individual attention heads or MLP subcomponents.

Do not try all heads × all layers × all positions at the beginning.

⸻

12. Distinguish state representation from answer representation

This is the most important conceptual control.

The model might not represent program execution state. It might jump straight to answer representation.

You need experiments that separate these.

Control A: same final answer, different intermediate state

Example:

Program 1:
x = 2
x = (x + 3) % 10
x = (x * 2) % 10
print(x)
Final: 0
Program 2:
x = 8
x = (x + 7) % 10
x = (x * 0) % 10
print(x)
Final: 0

Same final output, different intermediate states.

If a probe claims to decode intermediate x, it should distinguish the intermediate states despite the same final answer.

Control B: same intermediate state, different final answer

Example:

Program 1:
x = 2
x = (x + 3) % 10   # x = 5
x = (x * 2) % 10   # final 0
Program 2:
x = 1
x = (x + 4) % 10   # x = 5
x = (x + 3) % 10   # final 8

At line 2, both have x = 5, but final answers differ.

If there is a true current-state representation, activations after line 2 should share something across these programs.

Control C: answer-choice permutation

Keep the same program but permute answer letters:

A. 0
B. 2
C. 5
D. 8

versus:

A. 8
B. 5
C. 2
D. 0

If your patching effect only follows the letter, you are not studying execution state. You are studying answer-option mapping.

⸻

13. Run branch-specific causal tests

After straight-line arithmetic works, move to branches.

Example clean/corrupt pair:

# Clean
x = 4
if x % 2 == 0:
    y = (x + 3) % 10
else:
    y = (x + 7) % 10
print(y)
# Corrupt
x = 5
if x % 2 == 0:
    y = (x + 3) % 10
else:
    y = (x + 7) % 10
print(y)

Labels:

Clean branch: true branch
Corrupt branch: false branch

Now test:

Can branch outcome be decoded after the condition?
Does patching condition-state activations flip the branch-dependent answer?
Does patching the irrelevant branch body have little effect?

This lets you claim something about control flow, not just arithmetic.

⸻

14. Run unrolled-loop tests

Use unrolled loops before compact loops.

Example:

x = 2
i = 0
x = (x + i) % 10
i = 1
x = (x + i) % 10
i = 2
x = (x + i) % 10
print(x)

Probe:

current i
current x
number of updates completed
final x

Patch:

patch after first update
patch after second update
patch after third update

A strong result would show a state trajectory across lines.

Then compare to compact loop:

x = 2
for i in range(3):
    x = (x + i) % 10
print(x)

Do not overclaim if compact loops fail. The paper can say:

Gemma 4 shows causal state tracking in explicitly unrolled execution traces, but compact-loop simulation is weaker or less localized.

That is a real result.

⸻

15. Add quantization robustness as a final chapter

This is optional, but it makes the project more distinctive because you are doing everything locally.

Compare:

E4B BF16 or SFP8 vs E4B Q4
E2B BF16 or SFP8 vs E2B Q4

Ask:

Does behavioral accuracy change?
Do probe locations change?
Do patching effects transfer?
Does a direction learned in higher precision work in Q4?
Does a direction learned in Q4 work in higher precision?

Google’s docs explicitly distinguish standard post-training quantization from QAT and note that QAT is designed to reduce quality degradation by simulating quantization during training.  ￼ That gives you a clean framing:

Does quantization preserve not only behavior, but the causal mechanisms underlying code reasoning?

That is an unusually good local-compute angle.

⸻

16. Statistical analysis

For every major plot, include uncertainty.

Use:

bootstrap confidence intervals over examples
paired tests for clean/corrupt comparisons
per-template held-out analysis
per-answer-value stratification
per-operation stratification

Report:

mean accuracy
mean logit difference
mean rescue fraction
95% confidence intervals
number of examples
number of templates
number of held-out templates

Do not rely only on aggregate results. Show failure modes.

Example reporting table:

Task	Model	Accuracy	Best probe acc.	Best patch rescue	Interpretation
Straight-line x	E4B-it	88%	96%	0.71	Strong causal state evidence
Two-variable	E4B-it	74%	89%	0.43	Partial state evidence
Branch	E4B-it	68%	84%	0.35	Control-flow signal weaker
Compact loop	E4B-it	51%	60%	0.05	No strong causal evidence

A table like this is useful whether results are positive or negative.

⸻

17. Main figures to produce

Aim for six strong figures.

Figure 1: Task setup

Show a tiny program, its true state trajectory, and the clean/corrupt pair.

Figure 2: Behavioral accuracy

Accuracy by task family:

straight-line
two-variable
branch
unrolled loop
compact loop

Figure 3: Probe heatmap

Layer × token position heatmap for decoding current x.

Figure 4: Causal patching heatmap

Layer × token position heatmap for rescue fraction.

This is probably the most important figure.

Figure 5: State-vs-answer control

Show that intermediate-state probes and patches are not merely final-answer probes.

Figure 6: Quantization robustness

Show whether the same causal sites appear across precision settings.

⸻

18. Implementation roadmap

Week 1: setup and minimal behavioral task

Deliverables:

repo initialized
Gemma 4 E2B/E4B running locally
dataset generator for straight-line arithmetic
behavioral evaluation script
multiple-choice logit scoring
first accuracy table

Repository structure:

gemma4-execution-circuits/
  README.md
  pyproject.toml
  configs/
    model_e2b_q4.yaml
    model_e4b_q4.yaml
  data/
    raw/
    processed/
  src/
    generate_programs.py
    prompts.py
    run_model.py
    score_logits.py
    collect_activations.py
    train_probes.py
    patching.py
    analysis.py
  notebooks/
    01_behavior.ipynb
    02_probe_heatmaps.ipynb
    03_patching.ipynb
  results/
    figures/
    tables/

Week 2: activation capture and probes

Deliverables:

activation logging works
metadata schema finalized
linear probes trained
probe heatmaps generated
held-out variable-name split
held-out template split

Gate:

If state is not decodable on straight-line tasks, simplify the task.
If state is decodable only on random split, improve controls before continuing.

Week 3: clean/corrupt patching

Deliverables:

clean/corrupt pair generator
residual-stream patching implementation
logit-difference metric
first patching heatmap
sanity check: final-position patching works

Gate:

If final-position patching does not work, debug implementation.
If final-position works but earlier state positions do not, that is a possible negative result.

Week 4: state-vs-answer controls

Deliverables:

same-final-different-state control
same-state-different-final control
answer-choice permutation control
template-held-out patching

Gate:

If patching follows answer letters rather than state, revise prompt format.
If patching survives controls, you have the core result.

Week 5: branches and two-variable programs

Deliverables:

two-variable dataset
branch dataset
probe heatmaps for x, y, branch outcome
patching results for control-flow examples

Gate:

If straight-line works but branches fail, frame this as limits of causal state tracking.
If both work, the paper is substantially stronger.

Week 6: unrolled loops and compact-loop extension

Deliverables:

unrolled-loop dataset
compact-loop dataset
state-trajectory probes
patching comparison: unrolled vs compact

Gate:

Unrolled loops are enough for a main result.
Compact loops are a stretch result.

Week 7: quantization and replication

Deliverables:

E2B replication
E4B precision comparison if feasible
Q4 vs SFP8/BF16 mechanism comparison

Gate:

If results reproduce across E2B/E4B, claim robustness across small Gemma 4 models.
If not, discuss scale/model-specificity honestly.

Week 8: write-up and release

Deliverables:

paper-style PDF or blog post
public GitHub repo
reproducibility instructions
figures
model cards / experiment cards
failure cases
limitations section

⸻

19. What the final paper should argue

Use a result matrix.

Case A: decodable and causal

Claim:

Gemma 4 E4B forms execution-state representations for small programs and causally uses them to answer output-prediction questions.

Implication:

Small local code models can implement interpreter-like state tracking, at least in constrained domains.

Case B: decodable but not causal

Claim:

Execution state is linearly decodable from Gemma 4 activations but is not shown to be causally used by the model’s output computation.

Implication:

Probing alone overstates program-understanding. Mechanistic interpretability for code needs causal tests.

Case C: neither decodable nor causal, but behavior works

Claim:

Gemma 4 solves some tiny execution tasks without a simple localized state representation discoverable by residual-stream probes and patching.

Implication:

The mechanism may be distributed, nonlinear, or not well captured by simple activation patching.

Case D: behavior fails

Claim carefully:

Small local Gemma 4 variants struggle with controlled execution tasks under these prompt formats.

This is less exciting, so design the task ladder to avoid getting stuck here. Start simple enough that the model can succeed.

⸻

20. Common traps and how to avoid them

Trap 1: overclaiming from probes

Bad:

“The model understands execution because x is decodable.”

Good:

“x is decodable; causal patching tests whether this representation is used.”

Trap 2: answer-letter artifacts

If the correct answer is usually A, the model may learn formatting artifacts. Randomize answer choices.

Trap 3: final-answer leakage

A probe for x after line 3 might really be a final-answer probe. Use same-final/different-state and same-state/different-final controls.

Trap 4: patching too much

If you patch the entire final residual stream, you may just transplant the whole answer decision. That is a useful sanity check, not a mechanism. The interesting result is earlier, localized, and specific.

Trap 5: too many task families

Do not start with arithmetic, branches, loops, recursion, lists, dictionaries, and exceptions all at once. Start with straight-line arithmetic. Expand only after the causal method works.

⸻

21. Minimal viable publishable version

The minimum strong project is:

Model:
  Gemma 4 E4B-it, plus E2B-it replication
Tasks:
  straight-line arithmetic
  two-variable arithmetic
  branches
Methods:
  behavioral logit scoring
  linear probes
  clean/corrupt residual-stream patching
  state-vs-answer controls
  held-out templates
  answer-choice permutation
Main result:
  decodable vs causal execution state

That is enough for a serious blog post or workshop submission if done carefully.

⸻

22. Strong portfolio version

The Anthropic-facing version adds:

1. Very clean figures.
2. A polished interactive patching dashboard.
3. Full reproducibility on Apple Silicon.
4. Quantization robustness.
5. A careful negative-result section.
6. Clear distinction between representation, causality, and explanation.

A possible final title:

Does a Local Code Model Simulate Programs? Causal Evidence from Execution-State Patching in Gemma 4

That is crisp, relevant, local-compute-friendly, and aligned with modern mechanistic interpretability standards.