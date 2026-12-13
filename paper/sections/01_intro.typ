#heading(numbering: none)[1 Introduction]

Camera traps are now the default instrument for terrestrial mammal surveys, and
the resulting archives routinely outgrow the capacity of the people who review
them. A single protected area can accumulate hundreds of thousands of frames per
season, while annotation budgets grow far more slowly. PACTraD @pactrad
addresses this gap with a multi-task benchmark for classification, detection,
and segmentation of protected-area imagery. The Baikal subset used throughout
this work contains 116,973 annotated frames over eight classes: seven mammals
(`wolf`, `lynx`, `badger`, `hare`, `boar`, `bear`, `deer`) and one background
class (`no_animals`).

Supervised recognition on such an archive is usually presented as an eight-way
classification problem. The data support that description only superficially.
Four properties of the archive determine which pipeline components remain valid.

*(P-i) Metadata poverty.* The annotation file exposes six fields
(`image_name`, `object_detection_confidence`, `class`, `height`, `width`,
`xyxy`) and no camera identifier and no sequence identifier. Consecutive frames
are near-duplicates: 99.87% of adjacent pairs share an identical resolution and
the mean intersection-over-union between successive animal boxes is 0.9363. A
random frame-level split therefore places near-identical frames on both sides of
the evaluation, and a location-disjoint split must first invent the location it
wants to isolate.

*(P-ii) Class-dependent detection failure.* Detection is not uniformly reliable
across the label set. At the annotation stage, 92.7% of `hare` and 49.7% of
`badger` frames carry no bounding box at all, whereas `deer` and `boar` are
almost always boxed. The frames that a two-stage pipeline discards as
"no animal" are therefore concentrated in the rarest classes.

*(P-iii) Redundancy and a long tail.* `deer` accounts for 73.1% of the raw
records with an average of 42.9 frames per burst, and `bear` averages 93.2
frames per burst. The ratio between the largest and the smallest class is
413.2:1. Most of the volume is repeated observation of the same event, not new
information.

*(P-iv) Within-burst heterogeneity.* Frames belonging to one event are not
equally informative. Motion blur, infrared noise, partial occlusion, and
exposure changes vary within a few seconds, so a burst is a sequence of votes of
unequal reliability rather than a single sample observed several times.

These four properties are not independent nuisances. Each one invalidates a
standard component of a conventional pipeline, and the invalidations interact.
A two-stage detector maps frames without boxes to the background class
@beery, which removes the majority of `hare` before the classifier ever sees
it. A classifier trained with a long-tail loss is usually evaluated on a random
split, where near-duplicate frames from the same burst and the same camera
inflate every metric. An aggregation step that averages frames uniformly, or
weights them by maximum softmax confidence, gives an indistinct but
overconfident frame the same authority as a sharp one.

This paper separates the problem into four decisions, one per property, and
keeps the artefact produced by each decision explicit, so that the effect of a
component can be measured rather than assumed.

- C1 — *Leakage-free curation.* Bursts and camera locations are reconstructed
  from image content, and whole groups are assigned to splits before any pruning
  is applied, yielding zero burst leakage and zero camera overlap between
  training and validation.
- C2 — *Routing instead of vetoing.* Frames without a box are routed to a rescue
  path rather than relabelled as background, with a detection threshold
  calibrated per class and a confidence filter applied only to rescued animal
  crops.
- C3 — *Redundancy pruning, not class pruning.* Training data are reduced by a
  group-aware, class-quota water filling that preserves every occurrence of the
  tail classes and every burst, and that never touches validation or test.
- C4 — *Reliability-aware aggregation.* Burst-level decisions are formed from
  calibrated logits weighted by two reliability signals, while species rarity
  affects only the priority of human review, not the weight of a frame.

C1–C3 are properties of the constructed dataset. They are reported here as
measured quantities: leakage counts, overlap counts, per-class retention, and
split coverage. C4 is a hypothesis about aggregation, and it is therefore
evaluated as an ablation against calibrated pooling rather than asserted as an
outcome.

Section 2 reviews the four bodies of work that motivate these decisions.
Section 3 specifies each stage and the artefact it passes on. Section 4 reports
the curation and routing evidence, states the protocol for the classification
and aggregation experiments, and isolates the design choices that can be
measured without a trained model. Section 5 concludes.
