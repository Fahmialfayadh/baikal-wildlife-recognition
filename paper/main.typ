#import "template.typ": *

#let appendix-body = include "sections/07_appendix.typ"

#show: paper.with(
  title: [
    Dual-Path Long-Tailed Wildlife Recognition with Leakage-Free
    Burst Curation and Fuzzy Reliability Aggregation
  ],
  authors: (
    (
      name: "Author Name",
      marker: "1",
      affiliation: "Department, University, City, Country",
    ),
  ),
  // Abstract is intentionally left blank until the modelling results are in.
  abstract: text(fill: luma(150))[—],
  keywords: (
    "camera trap",
    "long-tailed recognition",
    "dual-path routing",
    "burst aggregation",
    "Sugeno fuzzy inference",
  ),
  appendix-body: appendix-body,
)

#include "sections/01_intro.typ"
#include "sections/02_related.typ"
#include "sections/03_method.typ"
#include "sections/04_experiments.typ"
#include "sections/05_conclusion.typ"
#include "sections/06_future.typ"

#heading(numbering: none)[Declarations]

*Data availability.* The imagery and annotations analysed in this study are
publicly available in the PACTraD release on Zenodo (record 20475463). Derived
artefacts (split manifest, WebDataset shards, and prediction files) are
reproducible from the released configuration files and random seed.

*Code availability.* The curation, preprocessing, training, and aggregation code
is maintained in the project repository, together with the verification scripts
that check the split and pruning invariants.

*Conflict of interest.* The authors declare no competing interests.

#bibliography("refs.bib", style: "ieee", title: [References])
