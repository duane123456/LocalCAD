# DEX rotary assembly experiments

The question was whether a small amount of checked, task-specific training could improve a local model's **first attempt** at a new assembly. The model proposed components and connections. DEX resolved dimensions, built a single-axis mechanism in SolidCraft, reopened the CAD, and checked exported solids, positive drive and motion.

These tests cover a narrow family of mechanisms. An unaided pass still uses the same DEX solver and stock catalogue as every other condition. The model received explicit dimensions and component order. No test required it to invent a complete product from a vague request.

## First trial · 12 unseen briefs

| Model | Strict first attempt | Including the height correction |
| --- | ---: | ---: |
| Base Qwen4 35B A3B | 0/12 | 1/12 |
| Public CAD v19 adapter | 0/12 | 0/12 |
| DEX pilot adapter | 5/12 | 6/12 |

The height correction applies a requested dimension only when both ways of resolving the proposal yield the same geometry. Seven base attempts failed first on height and five on working elements. For v19 the first failures were six working-element mismatches, four heights, one support placement and one coupling engagement. The public adapter targets another CAD representation. This comparison does not evaluate its native CadQuery performance.

The pilot used nine examples. One was previously verified geometry, four were new unchanged answers and four had their upright heights resolved by DEX. The review of 500 earlier exchanges did not treat a positive comment as proof of a complete assembly. No conversation transcript was a training target.

## Continuation · 16 different unseen briefs

| Condition | Pilot | Continued | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Standard prompt, first attempt | 1/16 | **12/16** | 11 | 0 |
| Standard, including filtering | 10/16 | 12/16 | 3 | 1 |
| Extra relationship planning, first attempt | 0/16 | 11/16 | 11 | 0 |
| Extra planning, including filtering | 7/16 | 11/16 | 6 | 2 |

Each row compares identical requests between adapters. The same 16 cases were reused across conditions. Case variants share four layouts, so the 16 trials are correlated. The two trials use different difficulty levels and should be compared within each table. No earlier benchmark score was used to choose among continuation checkpoints.

The standard prompt was the primary condition. Additional planning instructions and an ordered inventory extracted from the brief did not improve it. Filtering is a separate diagnostic. It may discard surplus shaft stations only when every explicitly requested station has one exact match in order. It preserves journals and spaces. Ambiguous matches are rejected. The original proposals remain failures. Filtered candidates have to pass the same geometry checks. Replaying this step from the request alone reproduced the nine additional standard-prompt passes for the pilot.

The strict improvement was large. With filtering, the pilot already solved ten and one previously solved case regressed. The evidence for a gain to the whole assisted workflow is weaker.


### Paired observations

Each letter is one requested station in order. L denotes a solid land and P a perforated wheel. The standard and planning columns compare the pilot with the continuation. **Pass** means a strict native pass, **Filter** means a pass only after filtering, and a dash means neither.

| Case | Layout | Standard pilot | Standard continued | Planning pilot | Planning continued |
| --- | --- | --- | --- | --- | --- |
| new-00 | LPL | – | Pass | – | Pass |
| new-01 | PLLP | Filter | Pass | – | Pass |
| new-02 | PLPLP | – | – | Filter | – |
| new-03 | PPL | Filter | Pass | Filter | Pass |
| new-04 | LPL | – | Pass | – | Pass |
| new-05 | PLLP | Filter | Pass | Filter | Pass |
| new-06 | PLPLP | Filter | Pass | – | – |
| new-07 | PPL | Filter | Pass | Filter | Pass |
| new-08 | LPL | – | Pass | – | – |
| new-09 | PLLP | Filter | Pass | Filter | Pass |
| new-10 | PLPLP | – | – | – | – |
| new-11 | PPL | Filter | Pass | Filter | Pass |
| new-12 | LPL | Pass | Pass | – | Pass |
| new-13 | PLLP | Filter | – | – | Pass |
| new-14 | PLPLP | – | – | Filter | – |
| new-15 | PPL | Filter | Pass | – | Pass |

### Where the attempts failed

- The pilot's standard prompt failed first on working elements, order or dimensions in 12 cases, on upright height twice and on shaft engagement once.
- The continued adapter requested more accessible journal length than was available in three cases. One proposal exceeded the solver's 12-station limit, which counts gaps. This is a representation limit.
- With extra planning, three pilot attempts and one continued attempt hit a five-field versus seven-field record mismatch. Count these as interface failures. They do not demonstrate physical impossibility.
- A separate transmission reasoning probe scored **0/29 for both adapters** under the strict output contract. After normalizing field syntax, one response per adapter passed. For the pilot, 11 cases failed on schema or stage count and 17 on signs, ratios or units. For the continuation those counts were five and 23. This probe used five numerical inputs per chain and checked intermediate motion. It did not build CAD or run the full MATE-CAD benchmark.

### How the data were selected

The 2,048 candidate variants came from eight parent designs. Grouping by parent, resolved rotating sections, keys, coupling and patterns yielded 40 groups. The variations often changed only the base length and support height. Training sampled one verified example per group. The remaining variants are a separate robustness audit, not thousands of new mechanisms.

Of 32 new learning briefs, 22 produced eligible examples. Nine were unchanged proposals, two used locked support heights and 11 required the surplus-station filter. The remaining ten were excluded. The verified set of 62 included no held-out layout, and the answer labels were structured decisions. Local selection permitted up to two proposals per learning brief. Evaluation used one proposal per condition.

A pass required the specified dimensions, sequence, supports, spacing and keyed connections, a working native build, a reopened STEP check, 181 sweep samples and 61 measured poses through a full turn. Independent pose checks rejected a frozen hub, drifting support, offset axis and wrong input angle in deliberately corrupted copies. A prescribed motion path cannot establish strength, fatigue life, retention under load, or real motor performance.

### Training configuration

- AMD Ryzen Threadripper 3970X, 32 cores, 128 GB RAM, RTX 4090 24 GB and RTX 3060 12 GB.
- BF16 text backbone with frozen experts streamed from host memory on the 4090. Evaluation used Q6_K with both GPUs, local inference, seed 4517, temperature zero, and a 720-token response limit.
- Rank 8 LoRA, alpha 16, zero dropout. Attention query, key, value and output projections plus shared expert gate, up and down projections. 4,177,920 trainable parameters.
- Continued from the nine-example pilot with a fresh AdamW optimizer, learning rate 0.00006, zero weight decay, gradient clipping at 1, four examples per update and a final batch of two. One pass, 16 saved updates, 10,701 supervised tokens, assistant answers and end tokens only.
- The final checkpoint reloaded with matching loss. The exported adapter matched 160 projection pairs. Excluding the first cold batch and the last batch, median forward-plus-backward time was about 54 seconds for four examples versus 44 seconds for one in the pilot. These are local observations across different batches.

Final audit on 19 December 2026 — all 2,048 variants across 40 groups passed independent verification, covering 124,928 motion poses. Of those variants, 2,046 passed on the first run and 2 passed on retry. None were quarantined.

## Using the public components

Run `python -m unittest discover -v` with the root requirements. The portable tests need no model or proprietary files. See [the synthetic fixture](test_rotary_fit.py) for the structured proposal and stock shape.

1. Call `rotary_fit.resolve(proposal, stock)` and `rotary_cad.compile_rotary(design, stock)`. For the optional Windows build, supply a trusted stock survey, a fresh directory, a locally installed SolidCraft CLI and a matching STEP file as the explicit `stock_source` argument to `rotary_cad.evaluate`. Set `LOCALCAD_CAD_PYTHON` to an interpreter with CadQuery 2.8 and NumPy. No supplier CAD is supplied.
2. Check the brief independently, then call `rotary_evidence.verify_example` for keyed direct-drive builds. Keep an unchanged raw answer and a separate record for each repair. Use `paired` to compare boolean results by case ID. Never move missing or rejected cases into the passing count.
3. For an optional training experiment use locally licensed and verified weights, a compatible Transformers implementation of Qwen4 MoE, PyTorch, Accelerate, PEFT and safetensors. [stream_bf16.py](stream_bf16.py) loads the frozen text model. [adapter_fit.py](adapter_fit.py) contains the continuation loop. Call `encode_examples(tokenizer, rows)` with unique IDs, messages and checked JSON answers. Supply a trainable pilot adapter on the frozen backbone, encoded examples in the intended order, a fresh output directory, a CUDA device and a device safety callback to `train`. The callback must raise if the GPU is too hot or occupied. The experiment used an 85 °C stop threshold.
4. Freeze the holdout and evaluation settings before fitting. Keep parent designs and layouts grouped. Score the final checkpoint against the starting adapter. Report first-pass and repaired results separately.

The public code is a portable extraction. Private launchers, source documents, prompts, model files, hardware identifiers and raw logs are excluded. The archived run cannot be reproduced byte for byte from this repository. The portable geometry and evidence functions were checked against all 62 local training records. The extracted training wrapper has not been used to repeat the GPU run.

See [credits and source boundaries](CREDITS.md).

## Transmission and linkage follow-up · 19 December 2026

We compared three saved adapters on the same 63 requests, one response per request. The reference is the 62-example continuation above. Each new round continued from the preceding adapter. The table counts strict passes before any extra guide adjustment.

| Check | Reference | Round 1 | Round 2 |
| --- | ---: | ---: | ---: |
| Serial transmission equations | 0/29 | 1/29 | 5/29 |
| Branched transmission equations | 0/12 | 1/12 | 3/12 |
| Single-axis CAD assemblies | 12/16 | 10/16 | 16/16 |
| Guided linkages, including the original crank | 0/5 | 0/5 | 0/5 |
| Partial winch test | 0/1 | 0/1 | 0/1 |

Round 1 used 36 independently checked transmission examples and eight rotary replays. Round 2 used 16 checked linkage examples and 16 replays. Twelve linkage examples were variants of one earlier crank. The other four came from Qwen proposals with adjusted guide heights. Two of those four needed a separate cycle counter that handled a mid-stroke start. The primary test checks stayed fixed.

The serial probe drew on [Fan et al., MATE-CAD](https://arxiv.org/abs/2612.24648). Both transmission groups check numerical motion relationships only. Six family names and joint metadata from [Sandflow’s sand3d-automate](https://huggingface.co/datasets/Sandflow/sand3d-automate/tree/83cb3d4c063b4805bc17b892a3b0410a233dc116), derived from [Jones et al., AutoMate](https://doi.org/10.5061/dryad.2547d7wvw), informed task selection. No source programs were used as training targets. See [credits and source boundaries](CREDITS.md).

Round 2 recovered all four earlier rotary failures and retained all 12 prior passes. It still gave the wrong stage count on 19 serial cases and a wrong direction or ratio on nine branched cases. The rotary and serial tests were reused, so these results need confirmation on fresh requests. The original crank was a regression case. Three final linkage proposals disagreed with the required travel and two joint loops failed to close. A separate guide adjustment recovered one reference linkage and none for either new adapter. All three winch proposals failed the upright-height constraint. Even a pass would cover only part of the winch design.

## Free linkage dimensions and verification tools · 19 December 2026

A local structured-planning trial used six fresh motion briefs. Qwen chose the connections. On the first pump attempt it placed two pivot centres together. A separate dimension solver kept the topology, repositioned the pivots and produced a working 32 mm reciprocating linkage. The native CAD sweep, independent STEP measurements and both ideal-joint dynamics checks passed. This was a motion demonstrator. It did not include fluid handling or prove a working pump.

The other five remained unsuccessful within four attempts each. The lift was overconstrained, the clamp and iris had singular starting configurations, steering used an external gear relation in place of rack contact, and the gearbox left an extra degree of freedom. The final retry used stricter schema decoding. No complete product passed.

A separate same-brief check requested 26 mm travel. The plate-level interface failed clearance twice. With named connections and free pivot sizing the first proposal passed after solver placement. The two simulated strokes were 26.00025 mm and 26.00006 mm. This is one comparison with different representations, insufficient to establish a general success rate.

The portable diagnostic replay reproduced the earlier serial counts of 0, 1 and 5 out of 29. The final adapter returned 19 wrong stage counts, one wrong unit, one broken path and three incorrect transfers. Supplying the correct path kinds directly to the deterministic calculator gave 29/29. This control isolates arithmetic and does not count as a model pass or a CAD build.

## Local clearance trial

A fresh local Qwen topology for 28 mm vertical travel passed on the first proposal after solver dimensioning. The [synthetic tolerance profile](example_fits.json) excludes the previous 0.25 mm pin and 0.30 mm guide defaults. DEX selected 0.32 mm radial and 0.40 mm per side, giving calculated local ranges of 0.18–0.46 mm and 0.17–0.63 mm respectively. STEP inspection measured all three nominal radial gaps at 0.32 mm. The two ideal-joint simulations returned strokes of 28.00027 and 28.00007 mm. This is one more crank-slider example. No parts were manufactured or tested under load.

## Training export correction

An earlier trial export of a verified topology run paired compiled plate dimensions with a plate prompt. That was the solver's output. Replaying the local 26 mm proposal reproduced the original CAD input and recovered the exact topology answer for training. The correction changes no CAD score and involved no training. Synthetic regressions also cover recovery of a failed topology followed by a successful one and rejection of a swapped topology.

## Five fresh mixed-joint retries

The local Qwen adapter received five previous failures in separate empty conversations. It chose the moving bodies, contacts, drive and output. DEX could expand repeated members, size tooth counts for requested modes and rescale for travel. The first interface used deterministic decoding, up to four proposals per brief, and solver feedback only. No previous proposals were provided at the start.

| Motion | Attempts | Distinct proposals | Observed failure |
| --- | ---: | ---: | --- |
| Rack steering | 4 | 1 | Zero input travel and no rack contact |
| Two selectable speeds | 4 | 1 | Zero input travel, coincident shaft centres and independent gear pairs |
| Level lift | 4 | 1 | Zero input travel and no shared crossing pivot |
| Toggle clamp | 4 | 3 | Final chain lacked a frame connection and had five uncontrolled freedoms with the input held |
| Variable opening | 4 | 2 | Explicit members plus a repeated pattern exceeded the body limit. The reserved frame ID was also reused |

**0/5 passed sampled kinematics.** Zero travel appeared in 18/20 proposals and was the first rejection for 13. No proposal reached native CAD. This batch measures an interface failure as well as model errors. It does not measure meshing quality, buildability or physical performance. Subsequent changes added nonzero sweep constraints, explicit target data, duplicate rejection and better frame diagnostics. Tested with synthetic fixtures only pending operator feedback.

## Spatial solver controls

Synthetic fixtures only. A two-ball link drove an inclined slider. Independent line–sphere intersection checked all 73 uniform poses. A coarsely measured stroke could miss the target at higher resolution. After local extrema refinement, adjusting one crank point to target 16 mm gave 15.99986 mm in the fitted trace and 15.99976 mm on an independent 721-pose resampling, with 12.79981 mm of vertical travel. A second control compared a universal joint at 32 degrees of shaft inclination against its analytic velocity-phase relationship. These are numerical checks of known mechanisms, separate from Qwen trials.

## Mixed-joint retry with unrelated examples

The same local adapter received all five original briefs from blank conversations. Every request included the same three generic syntax demonstrations. The new interface also supplied explicit targets, restricted the drive sweep, varied retry temperature and stopped on identical rejected proposals. Their individual effects cannot be isolated.

| Brief | Proposals | Final blocking issue |
| --- | ---: | --- |
| Rack steering | 2 | Combined rack contact duplicated explicit frame supports |
| Two speeds | 2 | Two selectable-group rows confused mode counts with ratios |
| Level lift | 4 | Platform guide and coincident linkage constraints failed closure |
| Toggle clamp | 2 | Aligned pivots left a singular start |
| Variable opening | 4 | No feasible sweep. A blade tip rotated at a fixed radius |

Zero drive commands fell from 18/20 to 0/14. Sampled success stayed at **0/5**. There was no native build. Three runs stopped after a duplicate, two exhausted four proposals. The blade sweep search and common module search have synthetic positive tests only.

An isolated local Qwen review identified duplicated supports. It also misstated previous drive counts and suggested adding an existing pivot. A structured review of the second batch returned one finding with valid references and four with invalid attempt or joint references. The single traceable finding still requires independent testing. No reviewer suggestion was treated as a verified correction.

## Feedback replay and static geometry controls

Replaying the last saved inputs ruled out two suggested repairs. Removing the cited platform pins left a free motion. An extra frame pivot duplicated an existing support. On the old rack record, retaining just the compound contact passed the travel check but discarded conflicting placement information. The new planner therefore separates support and contact instead of silently dropping conflicting dimensions. A saved singular linkage gave a sampled reversal after moving one free pin. That was a replay, not a new model success or proof of locking.

Three synthetic examples outside the five evaluation briefs produced 5, 5 and 8 solids. CadQuery reopened all three STEP files. SolidCraft imported, saved, reopened and exported them, and a second STEP check confirmed counts and volumes. No positive intersection volumes were found at rest. This exercise did not test moving contact or load capacity.
