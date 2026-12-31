# Working on the Go study

The [language run is postponed](results/checks/language-postponed.json). Preserve both recovery slots, the journals, and the original schedule. Do not start or resume training, evaluation or a queue without renewed direction.

## Evidence and reporting

- Keep the [registered direct-play test](reports/preregistration.md), [development comparisons](reports/runs.md#head-to-head-priority) and [language match screen](reports/language-protocol.md#question-and-decision) separate. See [amendments](reports/amendments.md) before interpreting any run.
- Preserve raw results, earlier protocols, examples and visualizations. Record prospective changes before new outcomes exist. Explain missing observations and distinguish game or opening variation from variation across training seeds.
- Change report generators in [src/go_study](src/go_study/) alongside any static prose. Follow the [independent review instructions](docs/audit.md#independent-scientific-review) for CPU checks and the [setup guide](docs/reproduce.md#local-setup) for the locked environment. Keep the manuscript disclosure in the PDF.
- Inspect the generated PDF, desktop and phone layouts, figures, captions, links and numerical tables before publication. Keep the README, paper, site, experiment records and Hub cards consistent with the [archived review](reports/reviews/independent-audit.md) and [evidence audit](reports/reviews/evidence-audit.md). Preserve unverified results in place with a visible warning, a link to the surviving evidence and an explanation of what is missing. Exclude them from supported conclusions.
- Publish only reviewed, tracked artifacts and the intended public run files. Keep local credentials, raw training logs, private adapters and recovery state outside Git. Follow the [release procedure](docs/reproduce.md) for accepted changes and verify public copies.
