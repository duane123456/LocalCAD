# LocalCAD · geometry and motion

**Built by [OpenAI Codex](https://github.com/codex) under the direction of [@duane123456](https://github.com/duane123456).** Codex wrote the geometry and motion verification software in this edition, built the test suite and ran the CAD comparisons. Duane defined the design goals, reviewed the results and identified mechanical problems that shaped the checks. Qwen generated the design proposals locally.

This is a standalone development snapshot of the geometry and verification layers. It supports testing new assembly logic without a model server, local datasets, or a desktop CAD installation. All lengths use millimetres. Angles use degrees.

## Quick start

Use Python 3.11 in a virtual environment. From the repository root run

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
```

The portable tests cover relative face placement, axial profiles, physical stops and closed-loop motion traces. The tests use synthetic inputs. They do not start a model, open CAD documents or access the network.

## First contribution

A valid joint constraint can exist even if a pin has been cut away. The first improvement we need is a generic check for **physical engagement at each moving joint**.

1. Reproduce a revolute joint with a concentric hole but no pin, using a small synthetic fixture. The transforms can close correctly even with missing material.
2. Reject empty or disconnected geometry. Verify which two solids provide the pin and the receiving surface. Report their measured overlap along the axis and their radial clearance.
3. Add a positive control and tests for a short pin, a wrong axis and a pin separated from its parent. Cover both ends and intermediate positions.
4. Keep kinematic closure, contact, collision and retention as distinct outcomes. An unknown check must stay unknown.

Use a branch and submit a pull request with the failing test, fix and test output. Keep examples generic and small. Never commit local run folders, personal data, model files or CAD documents.

## Code map

| File | Responsibility |
| --- | --- |
| connection_solver.py, face_placement.py, coaxial.py | Resolve relative positions and interfaces |
| axial_chain.py, subsystems.py | Compile and validate profile chains |
| layout_check.py | Screen geometry and sampled poses before CAD operations |
| engine.py, subsystem_cad.py, feedback.py | Optional Windows SolidCraft session, operation compilation and motion probes |
| mate_contract.py, verify_interfaces.py | Freeze expectations and inspect measured STEP solids, motion and stop contacts |
| motion_bodies.py, motion_trace.py | Recover world poses and check a planar single-input cycle |

The source is extracted from the desktop research project. The planning agent, UI, history, external stock catalogue, local inference and third-party software are excluded. Stock lookups explicitly fail in this edition. The optional STEP verifier uses CadQuery 2.8.0. The optional SolidCraft bridge requires a locally installed Windows copy and a new private working directory. Neither is needed for the portable tests. The SolidWorks comparison is separate from this snapshot.

The trace validator expects relative 4×4 homogeneous transforms for each body, a fixed ground, a positive Z input and a specified linear output direction. Its sampled stroke is a lower bound when the true extrema fall between frames. See test_motion_trace.py for the input format. Passing a trace does not establish material continuity, load capacity, physical retention, or safe use.
