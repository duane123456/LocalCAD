# Credits and source boundaries

Duane set the design goals and reviewed failures. OpenAI Codex wrote the project code and ran the local experiments. Anthropic Claude Fable 5.2 independently reviewed selected development snapshots and cross-checked implementation choices. Review findings were inputs to testing. Claude did not generate the scored designs or certify a release. The Qwen model generated the assembly proposals locally.

## Adapted source shipped in this repository

- **The FunCAD-Harness Authors**, [FunCAD-Harness](https://github.com/thegenlab/fun-CAD-harness/tree/34b6dbe8573ebbdc02d495bdc7cf90a1ef7a5d4b). [funcad_evidence.py](funcad_evidence.py) adapts portions of `mechanism/joint_realization.py` and `slim_harness/measurements.py` for DEX joint metadata, millimetre units and measured poses. Its original copyright and full MIT licence remain in that file.

## Tools and model dependencies

- [Tangency Labs and SolidCraft contributors](https://github.com/tangency-labs/solidcraft) provide the CAD engine, native commands, STEP export and driven joint inspection. DEX uses a separately installed copy. See the [SolidCraft automation documentation](https://docs.solidcraft.io/dev/mcp.html).
- [CadQuery](https://github.com/CadQuery/cadquery), [OCP](https://github.com/CadQuery/OCP), [Open CASCADE Technology](https://dev.opencascade.org/) and [NumPy](https://numpy.org/) support independent geometry measurements. [Project Chrono](https://projectchrono.org/) supplies the separate planar physics backend.
- [Qwen](https://github.com/QwenLM) developed the model family. The local experiment used [synthetic0x's Qwen4-35B-A3B-Heretic](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic/tree/8eaf42bdb95da44be1b5bbb58d32ccb73fdd3385) and a local Q6_K inference build. [PyTorch](https://pytorch.org/), Hugging Face [Transformers](https://github.com/huggingface/transformers), [Accelerate](https://github.com/huggingface/accelerate), [PEFT](https://github.com/huggingface/peft), [safetensors](https://github.com/huggingface/safetensors) and [llama.cpp](https://github.com/ggml-org/llama.cpp) supported training, conversion and inference. The low-rank adaptation method is due to [Hu et al.](https://arxiv.org/abs/2106.09685).
- REV Robotics component models were local reference stock for the direct-drive experiments. The physical components and vendor designs are not DEX inventions. No supplier geometry, drawings, surveys or product imagery are included.

## Research, data and comparisons

| Source | How it was used |
| --- | --- |
| [amit00516, Qwen4 CAD v19](https://huggingface.co/amit00516/qwen4-35b-a3b-cad-v19-lora/tree/99697e1271761431e91ae13af9c5742365d67024) | Independent comparison adapter for the first 12 briefs. No weights merged or distributed. |
| [Jones et al., AutoMate](https://doi.org/10.5061/dryad.2547d7wvw) and [Sandflow, sand3d-automate](https://huggingface.co/datasets/Sandflow/sand3d-automate/tree/83cb3d4c063b4805bc17b892a3b0410a233dc116) | Sandflow rewrote AutoMate assemblies as programs. Its metadata identifies the source as CC0 and the rewritten programs as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We parsed 780 training-split programs locally without executing them. Static expansion matched the declared joint count in 721. We left 59 with dynamic control flow unresolved. The 74 mixed-motion candidates with at least four joints remain unverified. No programs or labels were imported into the adapter. |
| [Fan et al., MATE-CAD](https://arxiv.org/abs/2612.24648), [functional synthesis cases](https://github.com/562590763/MATE-CAD-Benchmark/tree/2335a13945dd833d83bf8e11caffb4b3e8e29888/data/functional-synthesis/cases) | Inspected 57 specifications. Used 29 serial motion contracts as the basis of a separate local transfer probe. Only aggregate observations are reported. No benchmark code, contracts, prompts, or target values are distributed. |
| [Shui et al., ArtiCAD](https://arxiv.org/abs/2604.10992) | Motivation for the separate relationship-planning condition. DEX did not reproduce the full multi-agent system. |
| [CADBuildr contributors](https://github.com/cadbuildr/cadbuildr-ai-plugin/tree/c4390aafe48e1554c0d0eaf8f77aee7c4ae00889) and [munikor, FreeCAD LoRA work](https://github.com/munikor/qwen4-freecad-lora/tree/main/training) | Background on reusable assemblies and learning from errors. No plugin code, training answers or managed export service included. |

The [repository licence](LICENSE) covers DEX's own contributions. External projects, model weights, supplier assets and datasets have their own terms. A source link credits work and does not grant redistribution rights. This snapshot includes no upstream training corpora, model or adapter weights, private designs or review transcripts.

## Additional design reviews

The project owner provided suggestions from Google Gemini on the structured planner, HTTP worker, interval collision checks, dataset extraction and rotary failure analysis. A separate Anthropic Claude review suggested prioritizing mechanism topology, free dimensions and editable constraints. A follow-up Claude review identified a mismatch between topology answers and exported training targets, and a repeating-ratio bug in tooth selection. A review from xAI Grok suggested worst-case tolerance checks against explicit process capabilities. Later changes combined Claude’s free-dimension and geometry recommendations, Grok’s assembly and interoperability suggestions, and Gemini’s constrained output and structured diagnostics. Local Qwen failure reviews were checked against saved journals before use. Further owner-supplied review suggested generic worked examples, retry variation, a second free parameter for range goals and common gear modules. These were design inputs. The implementation and synthetic tests in this repository were written for DEX by OpenAI Codex.

[Onshape mate relations](https://cad.onshape.com/help/Content/Assembly/relations.htm) and the [FeatureScript MCP workflow](https://www.onshape.com/en/features/featurescript-mcp) informed the distinction between specifying relationships and executing geometry. No Onshape source, service or account is required.
