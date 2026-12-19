# Deus Ex Machina (DEX)

**Mechanical design with local AI**

DEX checks whether parts fit together and move as intended. This repository contains the geometry and motion checks from the project previously called LocalCAD.

**Built by [OpenAI Codex](https://github.com/codex) under the direction of [@duane123456](https://github.com/duane123456).** Codex wrote the geometry and motion verification software in this edition, built the test suite and ran the CAD comparisons. Duane defined the design goals, reviewed the results and identified mechanical problems that shaped the checks. Qwen generated the design proposals locally.

This development snapshot includes a local structured planner, an optional Windows worker and portable geometry and verification layers. It supports testing new assembly logic without a model server, local datasets, or a desktop CAD installation. All lengths use millimetres. Angles use degrees.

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

## Spatial motion

[spatial_motion.py](spatial_motion.py) is an independent NumPy solver for three-dimensional closed loops. Try `python -m unittest -v test_spatial_motion` or `python spatial_motion.py sketch.json motion-3d.json --closed` for a complete return cycle. The [synthetic tests](test_spatial_motion.py) include an inclined slider with two spherical ends and a Cardan joint.

Use `spatial_schema()` for the named JSON contract. The fixed body is `G`. All positions and axes share the initial world frame. Revolute, prismatic, cylindrical and planar joints use an axis (the normal for planar contact). A spherical joint needs just a point. A universal joint needs perpendicular axes on parent and child. Select a revolute or prismatic input by zero-based joint number. Track a material point projected onto a fixed measurement axis.

`solve_spatial` returns relative 4×4 transforms, output positions and sample displacements. A link supported only by two ball joints has free roll. Its off-axis measurements are rejected. Other uncontrolled motion or singularity fails the solve. `fit_stroke` brackets one expressly adjustable joint position along a specified line, leaving all other positions fixed. It resamples near measured extrema. A sampled pass cannot establish continuous clearance, arbitrary orientation of a free-rolling rod, strength, or native CAD verification. The planar planner remains separate.

## Mixed planar joints

The [mixed-joint solver](joint_motion.py) accepts a rest sketch with a fixed frame `G`. See [executable examples](test_joint_motion.py). Call `graph(proposal)`, then `trace(g, mode=mode)` for **every** entry in `g["modes"]`. The default is 181 samples per commanded interval. Poses are per-body XY translations and rotations in degrees relative to the original world sketch.

| Joint record | Constraint |
| --- | --- |
| `["pin", A, B, x, y]` | Coincident pivot at the rest point |
| `["rocker", A, B, x, y, low, high]` | Pin with limits on B's rotation relative to A from rest |
| `["slide", A, B, "X"]` | B translates along A's X or Y axis |
| `["slot", A, B, x, y, angle, low, high]` | A's pin travels along a straight slot in B. Signed distances bound the pin centre. Omit both bounds to measure required travel |
| `["mesh", A, B, teethA, teethB, mode]` | External gearing between fixed centres. Omit mode for permanent engagement |
| `["ratios", A, B, [a,b], [c,d]]` | Two or more mutually exclusive tooth pairs between the same pivoted shafts |
| `["rack", A, B, teeth, "+Y"]` | B slides tangent to wheel A on the named side. Supply pitch radius in mm via `trace(..., pitch=...)`. Default module is 1 mm |
| `["tip", A, x, y]` | Material point used for output displacement |

Compound `gears` and `gearrack` include the frame pivots and guide. Consistent redundant equations are allowed. A rank deficiency with the input held reports the affected bodies. Incompatible equations, branch jumps and limit overruns reject the sampled motion. A kinematic screen cannot establish continuous clearance, tooth contact, actual selection hardware, locking force or strength. It does not issue the native planar verifier's receipt.

### Local mixed-joint planner

With the same loopback inference settings as the plate planner, use a fresh folder and a JSON objective. For example, in a POSIX shell run

```sh
python joint_planner.py "One rotary input with two selectable output reductions" '{"reductions":[1.5,4]}' runs/reduction
```

The first argument supplies the brief. The second is the independent numerical check. Select one output objective from `reductions` (magnitudes), `rack_mm` (end-to-end), `rise_mm` (level output), `reversal_mm` (minimum travel with an interior reversal), or `opening` (count, min_mm, max_mm). Optional `input_deg` fixes the magnitude of rotation. Optional `crossed` checks for crossed links moving about a common pivot. An empty object screens for nonzero motion only. No text parser establishes that these checks cover a brief.

The constrained planner now declares each frame pivot and guide explicitly. It uses `["rack",wheel,bar,teeth,side]` only for contact and `["select",A,B]` to delegate the mode count and tooth pairs to the solver. Legacy compound rows and explicit mode counts remain readable by the evaluator. Each mode must transmit motion to every declared moving body without treating ground as a transmission. `["pattern",A,count]` repeats one pivoted member and its pin, slot and tip data around the origin. Both preserve the original proposal separately. The planner can resize free sketches for measured travel. Its decoder requests nonzero whole-unit sweeps unless a rotation magnitude is supplied. The solver accepts fractional values independently and rejects zero even if a server ignores schema bounds.

All briefs receive the same three synthetic syntax examples from other mechanisms. Retry temperatures rise from 0 to 0.25, 0.45 and 0.6. Selectable pairs search a preferred list of common modules at the supplied spacing before falling back to individually sized pairs. Check the reported module values. Exact rack travel can imply a non-stock module.

For an opening with no locked input angle, the solver searches for a feasible rotary excursion in the supplied direction and then scales the layout. The ratio search uses sampled tip diameters. It may stop at the first unclosable interval. Failure does not prove that no other branch works. Supplying `input_deg` disables the search.

Each brief gets up to four attempts. Repeating an identical rejected proposal stops retries early. Inspect `joint_attempts.jsonl` locally. Only a passing numerical screen writes `motion.json`. An output reversal is insufficient evidence of a mechanical lock. Tip radii cannot establish a clear aperture. No mixed-joint result counts as a native build, physics pass or verified training example.

The existing [inter-pose regression suite](test_interpose_collision.py) covers the plate and pin screen. The mixed solver has no equivalent continuous clearance guarantee.

The mixed planner assumes an adjustable rest sketch. When closure or reversal fails, it may move one free inter-body pin at a time, subject to a 49-layout budget. It keeps the connectivity, fixed pivots and commanded input unchanged in this search. A coarse screen cannot pass a layout by itself. The planner replays the full sample count before saving a candidate. The `placement` field records the trial count and any change. Use `evaluate` directly to disable this offset search. Travel objectives may still rescale the layout.

### Static CAD previews for mixed joints

With CadQuery 2.8 and NumPy installed, run `python joint_preview.py run/motion.json run/stock`. Add `--solidcraft` on Windows to import STEP into a blank document, save, reopen and re-export. Each STEP round trip checks solid count, topology validity and volumes. Inspect `preview.json` for overlap volumes at rest. A saved preview may still have clashes.

The optional preview uses illustrative 4 mm stock, rounded links and traced-slot cuts. Gears and racks are pitch discs and bars. Independent layers and loose pins make the topology inspectable. The preview omits teeth, detailed guides, bearings, clutches, retention and mounting hardware. It cannot be used as fabrication geometry or evidence of native motion.

### Reviewing failed proposals

The mixed-joint CLI writes `failure-review.json` after a failed brief. For several briefs, use `--skip-audit` on individual runs and then `python joint_audit.py runs/first runs/second --out batch-review.json`. The reviewer uses one separate local request for the failed journals. The same report path reuses the saved review. Keep the output private.

DEX provides zero-based joint indices for specific conflicts. The reviewer suggests hypotheses and tests. DEX checks attempt numbers and row references against the final proposals, flags missing or invalid citations and leaves all prose unverified. Reproduce a claim against the recorded failure before adopting any change. Reviews do not authorize a retry, alter a score or enter the training export.

## Local design and repair

Use a local OpenAI-compatible server with a model or adapter alias that supports JSON Schema. Set `LOCALCAD_LLM_BASE_URL` to its loopback origin or v1 URL, `LOCALCAD_LLM_MODEL` to the served alias and `LOCALCAD_LLM_API_KEY` if required. Defaults are loopback port 8080, alias `qwen-cad-lora` and key `local`. The server loads the adapter. DEX does not download weights or start training.

```sh
python agent_loop.py "One rotary input driving a guided return slide" runs/trial --stroke 24 --max-retries 2 --skip-solidcraft
python agent_loop.py "Single guided carriage driven by a continuous rotation" runs/graph --stroke 24 --topology
```

Use a fresh output directory per brief. A draft plus up to four repairs is the default. The first command runs the portable screen. The second asks for named pivots, a driver and one guide, then searches free pivot spacing, checks loop closure, sets the travel and runs the native verifier. Use topology mode only when the stroke is the only locked dimension. It may change all sketch coordinates. For fixed layouts use the plate schema and leave locked bodies out of `free_guides`. The adapter must support the selected interface.

Each attempt in `trajectory.jsonl` records the original reply, candidate, diagnostics, verification stage and any receipt. Screened designs still need native verification. Logs may contain sensitive briefs and geometry. Keep them local.

### Optional worst-case pin and guide fits

Add `--fit-profile example_fits.json` to either planner command to try [synthetic limits](example_fits.json). Supply measured process capabilities and design limits before evaluating your own parts. No process is assumed by default.

For each pin or slider, `inner_size_pm` and `outer_size_pm` are bilateral ± errors on full bore and pin diameters or full rail opening and carriage widths. `offset_max` bounds relative centre error. The worst one-sided gap differs from nominal by up to half the sum of the two size errors plus the offset. Both extremes must lie within the inclusive positive `gap_min` and `gap_max` limits in mm. The existing 0.2 mm nominal guide floor also applies.

Topology mode chooses the midpoint of each feasible range. Plate mode returns unacceptable gaps for repair. The trajectory records the limits and each joint's extrema. This checks individual fits at the specified alignment. It does not propagate errors through an entire linkage, simulate play or certify a manufacturing process. The motion solver still uses ideal joints. The current dataset exporter skips process-specific runs to avoid dropping requirements.

## Optional Windows worker

On the Windows computer configure the existing CAD and Chrono interpreters, `LOCALCAD_SOLIDCRAFT_CLI` if installed outside the default location, and a writable `LOCALCAD_WORKER_WORKSPACES`. Run `python cad_worker_server.py`. It defaults to loopback port 8765 and one concurrent native job. The worker reports executable availability via `GET /health`. Dependency imports are checked by running an actual job.

Set `LOCALCAD_WORKER_URL` on the planner to use the worker. Leave it unset for direct execution. Set the same `LOCALCAD_WORKER_TOKEN` on both ends when using authentication. Non-loopback binding via `LOCALCAD_WORKER_HOST` requires a token. Override the port with `LOCALCAD_WORKER_PORT`. Use loopback or a trusted encrypted tunnel. The development server serves plain HTTP and is unsuitable for public exposure.

`POST /jobs/planar` takes a design, optional stroke and optional job_id. Poll `GET /jobs/{id}` or append `?sync=true` to the POST. Successful jobs expose only the two files in the checksummed artifact manifest via `GET /jobs/{id}/artifacts/{filename}`. Reused IDs are rejected. A client timeout does not cancel an accepted job. Files survive a restart, in-memory job status does not.

## Offline evidence and diagnostics

```sh
python dataset_builder.py runs --out derived --eval-fraction 0.2
python rotary_diagnostics.py cases.json diagnostics --minimize
```

The builder re-screens trajectories. Historical runs require a parent `job.json` with a brief, matching `design.json`, STEP and a motion receipt. SFT records carry the messages and answer fields used by `adapter_fit.encode_examples`. Trajectories store `proposal_mode`, the initial messages, the model proposal and the compiled candidate separately. SFT and DPO targets use the original topology with its topology prompt, scoring the compiled geometry. Repairs are distilled against the initial brief. Plate and topology responses are never paired. Legacy topology records require replay from the original response and an exact match to the logged design for verification. Rebuild older exports from the original logs before training. DPO pairs use later progress within a trajectory or a smaller verified design for the same brief. Cost uses a component count and a swept-footprint estimate. Rounding for identity never changes the verified answer. Split by the emitted `split` field before training. No training occurs here.

`compute_cad_reward` returns a score, stage and diagnostics. Use explicit stroke instructions in mm. This is a mechanical verifier, not a semantic judge of arbitrary brief requirements. Unavailable native dependencies are infrastructure failures.

The rotary CLI reads a JSON array. Each case may contain a DEX `proposal` and inline `stock`, `stations` with id/start/end and optional fit measurements, or a `probe` with stage kinds and independent numeric samples alongside candidate `stages`. See [test cases](test_rotary_diagnostics.py). Only supplied evidence can be checked. A numerical transfer pass says nothing about physical binding. The minimizer preserves the first stage and error code. Its output may still contain original geometry, so create a synthetic equivalent before sharing.

[transmission_solver.py](transmission_solver.py) compiles an already selected serial path. The optional tooth search supports one or two rotary stages and an exact signed speed ratio. Use fractions such as `"1/12"` for exact input. A float such as `1/12` is recovered only if a bounded rational rounds back to that same float. It does not verify gear strength or shared centre distance.

## Help wanted

The planar screen now checks overlapping Z layers using oriented boxes and circular pin sections. It uses joint solutions at intermediate angles and a conservative bound on departure from each chord. An uncertain interval at the minimum step is rejected. The minimum reported clearance is the smallest evaluated sample. Matched pin bores rely on separate fit checks. Arbitrary cut solids, nonplanar motion, flexible bodies and loaded contact remain outside this screen.

Useful contributions include additional narrow-obstacle cases, independent checks on the chord bounds, physical retention evidence and tests on unfamiliar mechanisms.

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

The source is extracted from the desktop research project. The original desktop agent, UI, history, external stock catalogue, model server, weights and third-party software are excluded. There is no stock catalogue lookup. The optional rotary builder requires an explicit local STEP file with a matching survey hash. The optional STEP verifier uses CadQuery 2.8.0. The optional SolidCraft bridge requires a locally installed Windows copy and a new private working directory. Neither is needed for the portable tests. The SolidWorks comparison is separate from this snapshot.

The trace validator expects relative 4×4 homogeneous transforms for each body, a fixed ground, a positive Z input and a specified linear output direction. Its sampled stroke is a lower bound when the true extrema fall between frames. See test_motion_trace.py for the input format. Passing a trace does not establish material continuity, load capacity, physical retention, or safe use.

## Licence

[MIT](LICENSE). The adapted checks in [funcad_evidence.py](funcad_evidence.py) retain the original MIT notice from [FunCAD-Harness](https://github.com/thegenlab/fun-CAD-harness/tree/34b6dbe8573ebbdc02d495bdc7cf90a1ef7a5d4b). SolidCraft and the optional simulation dependencies are distributed separately.
