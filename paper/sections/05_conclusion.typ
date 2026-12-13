#heading(numbering: none)[5 Conclusion]

Camera-trap recognition at scale fails for reasons that are visible in the data
before any model is trained. This paper treated four of them explicitly:
missing location metadata, class-dependent detection failure, burst redundancy
under an extreme long tail, and unequal reliability within a burst.

The first three are answered by construction and reported as measured outcomes.
Reconstructing bursts from IoU and resolution, and cameras from masked
background hashes clustered with complete linkage, produces a split with zero
burst leakage and zero camera overlap between training and validation, while
keeping all eight classes present in every split. Routing frames without boxes
to a rescue path, instead of relabelling them as background, raises Path A
coverage from 93.2% to 99.0% for `wolf` and from 59.6% to 63.5% for `badger`.
Grouped water filling reduces the training split from 26,665 to 15,933 frames
without removing a single frame from the five minority classes, and lowers the
largest-to-smallest class ratio from 413.2:1 to 30.5:1.

The fourth is a hypothesis and is treated as one. The contribution is a rule
structure in which the weight of a frame depends only on calibrated confidence
and visual reliability, while species rarity raises the priority of human review
instead of the weight of the vote. The paired ablation of Section 4.3.4 tests
whether that separation improves tail-class decisions beyond calibrated pooling,
and the triage score makes the same evidence actionable for a review queue.

Taken together, the four stages form a pipeline in which each component answers
a property of the archive that the others cannot repair: routing cannot recover
a leaked split, pruning cannot recover a discarded detection, and aggregation
cannot recover a class that the classifier never saw.
