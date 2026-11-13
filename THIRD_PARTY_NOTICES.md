# Source attribution

Only the operators used in PanKAN are distributed. The independent network no longer
inherits from any private baseline model. Refactoring does not erase operator provenance:

- GDFN / layer normalization: Restormer, https://github.com/swz30/Restormer
- Spline layers: Efficient-KAN lineage, https://github.com/shawcharles/efficient-kan
- Adopted KAN-CAB: HSR-KAN, https://arxiv.org/abs/2409.06705
- HIN / refinement operator lineage: Pan-Mamba and collaborator-provided implementation.
- Conditional injection operators originated in collaborator-provided code; no baseline
  network, experiment variants, baseline file or baseline inheritance is included here.

The evaluation directory contains the original reference metrics from
https://github.com/wasaCheney/IQA_pansharpening_python (source header GNU-3.0).
Its functions were extracted without changing formulas; evaluation/LICENSE supplies GPLv3.
The command-line wrapper retains the historical NewPan evaluation behavior.

The model's overall license is not yet assigned. Confirm upstream license notices and
collaborator redistribution rights before public publication. The evaluator's GPL notice
must be retained; no blanket MIT/Apache license for the entire repository is asserted.
