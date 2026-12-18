# Deus Ex Machina (DEX)

**Mechanical design with local AI**

DEX checks whether parts fit together and move as intended. This repository contains the geometry and motion checks from the project previously called LocalCAD.

**Built by [OpenAI Codex](https://github.com/codex) under the direction of [@duane123456](https://github.com/duane123456).** Codex wrote the geometry and motion verification software in this edition, built the test suite and ran the CAD comparisons. Duane defined the design goals, reviewed the results and identified mechanical problems that shaped the checks. Qwen generated the design proposals locally.

This is a standalone development snapshot of the geometry and verification layers. It supports testing new assembly logic without a model server, local datasets, or a desktop CAD installation. All lengths use millimetres. Angles use degrees.

## New experiment · single-axis rotary assemblies

In a paired test of 16 unseen briefs the pilot produced **1** successful first-attempt build and the continued adapter produced **12**. With a separate surplus-component filter the scores were 10 and 12. The same adapters both failed the strict 29-case transmission probe. The sample spans four related layouts and does not establish general mechanical design ability.

- [Results, negative findings, hardware and replication notes](EXPERIMENTS.md)
- [Credits, data provenance and third-party notices](CREDITS.md)
- [Rotary geometry solver](rotary_fit.py) · [CAD compiler](rotary_cad.py) · [evidence checks](rotary_evidence.py) · [local adapter continuation](adapter_fit.py)

Contributions are especially useful for testing shaft engagement, variable-length station records, and multi-stage motion. A minimal synthetic regression case, expected behaviour and observed failure make a good starting point. Keep private drawings, transcripts, model files and machine configuration out of issues.

## Quick start

Use Python 3.11 in a virtual environment. From the repository root run

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
```

The portable tests cover relative face placement, axial profiles, physical stops and closed-loop motion traces. The tests use synthetic inputs. They do not start a model, open CAD documents or access the network.

## Try the motion checks

The planar solver works with rectangular plates, vertical pin joints and X or Y guides. It computes the full swept radius including corners. It moves a guide only when its body is listed in `free_guides`. Moving a guide can change the link length and base footprint. The report records the shift and the affected pin coordinates.

To try the geometry checks with a small synthetic fixture, run

```sh
python -m unittest -v test_planar_fit test_pin_features test_funcad_evidence
```

For a local end-to-end run, use Windows with SolidCraft CLI installed at the path in `engine.py`. Set `LOCALCAD_CAD_PYTHON` to a Python executable with CadQuery 2.8.0 and NumPy. Set `LOCALCAD_CHRONO_PYTHON` to the Python executable in a Project Chrono environment with PyChrono 10.0.0 and NumPy. Both default to the current interpreter. Use a new output directory on every run.

```sh
python planar_run.py design.json new-run --stroke 30
```

Replace 30 with the required travel in millimetres for a single guided output. Omit the flag to use the supplied travel limits. See `test_planar_fit.py` for synthetic input structures. These test fixtures exercise clearance logic and can intentionally fail the full motion check.

| JSON field | Meaning |
| --- | --- |
| `plates` | Rows of `[id, level, thickness, xMargin, yMargin]`. Put the fixed base first at level 0. Margins extend past the outer pin centres. |
| `joints` | Start with a driven base pin. Pin rows are `["pin", a, b, pinOwner, x, y, diameter, radialGap]`. Guide rows are `["slider", base, body, axis, low, high, sideGap, railWidth]`. |
| `free_guides` | Optional array of guide body IDs that may shift along their travel. |
| `full_turns` | Optional indices of additional base pins to screen for a full rotation. Only the first joint is driven. |

A successful run writes `verified-motion.json` after reopening the CAD document, checking all pairs every 2°, measuring STEP pivots and guide faces, and comparing 61 CAD poses with two PyChrono simulations. The default rigid-body test assumes 2700 kg/m³, 30 rpm and 20 N·s/m viscous resistance. It uses ideal joints. It cannot establish continuous collision clearance, friction, strength, retention or safe operation.

## Help wanted

A useful first contribution would detect **a collision between sampled poses**. Build a synthetic case where a thin obstruction clears both sampled angles but intersects a moving link in between. Add a nearby case that genuinely clears. Try adaptive subdivision or a conservative swept bound and report the extra checks required.

Fork the repo, create a branch and submit a pull request with a regression test and test output. Keep contributions generic. Leave chat logs, private designs, model weights and machine-specific paths out of commits.

## Code map

| File | Responsibility |
| --- | --- |
| connection_solver.py, face_placement.py, coaxial.py | Resolve relative positions and interfaces |
| axial_chain.py, subsystems.py | Compile and validate profile chains |
| layout_check.py | Screen geometry and sampled poses before CAD operations |
| engine.py, subsystem_cad.py, feedback.py | Optional Windows SolidCraft session, operation compilation and motion probes |
| mate_contract.py, verify_interfaces.py | Freeze expectations and inspect measured STEP solids, motion and stop contacts |
| planar_fit.py, pin_features.py | Compute swept clearances and compile plates, pins, bores and guides |
| planar_run.py, planar_measure.py, planar_physics.py | Run the SolidCraft, STEP and dynamics checks |
| planar_tool.py | Optional local agent adapter for isolated candidate checks |
| funcad_evidence.py | Check physical engagement and complete slider cycles |
| motion_bodies.py, motion_trace.py | Recover world poses and check a planar single-input cycle |

The source is extracted from the desktop research project. The planning agent, UI, history, external stock catalogue, local inference and third-party software are excluded. There is no stock catalogue lookup. The optional rotary builder requires an explicit local STEP file with a matching survey hash. The optional STEP verifier uses CadQuery 2.8.0. The optional SolidCraft bridge requires a locally installed Windows copy and a new private working directory. Neither is needed for the portable tests. The SolidWorks comparison is separate from this snapshot.

The trace validator expects relative 4×4 homogeneous transforms for each body, a fixed ground, a positive Z input and a specified linear output direction. Its sampled stroke is a lower bound when the true extrema fall between frames. See test_motion_trace.py for the input format. Passing a trace does not establish material continuity, load capacity, physical retention, or safe use.

## Licence

[MIT](LICENSE). The adapted checks in [funcad_evidence.py](funcad_evidence.py) retain the original MIT notice from [FunCAD-Harness](https://github.com/thegenlab/fun-CAD-harness/tree/34b6dbe8573ebbdc02d495bdc7cf90a1ef7a5d4b). SolidCraft and the optional simulation dependencies are distributed separately.
