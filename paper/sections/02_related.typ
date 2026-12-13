#heading(numbering: none)[2 Background and Related Work]

#heading(numbering: none)[2.1 Long-tailed recognition in camera traps]

PACTraD @pactrad is the closest reference point for the present study. Its
classification baseline combines a DINO-family backbone with attention priors and
reports a weighted F1 of 0.964 against a macro F1 of 0.829 on the same
collection. The distance between the two numbers is the tail: a model that
predicts the four frequent classes well can still miss most occurrences of
`wolf`, `lynx`, and `badger`. The benchmark is also explicit that its validation
split is location-disjoint, which indicates that the authors regard location
leakage as a first-order threat to validity. The same release supplies
detection and segmentation annotations, which is what makes a routing stage
possible without introducing a second data source.

Cunha et al. @cunha analyse the standard remedies for camera-trap imbalance and
reach a conclusion that constrains the design space. Random undersampling to a
1:1 ratio removes background diversity and damages majority-class accuracy,
whereas a square-root budget, which keeps a number of samples proportional to
the square root of the class frequency, recovers roughly fifteen points of rare
class accuracy at a cost of about three points on the head classes. Their
experiments also show that the benefit of resampling shrinks once the backbone
is fine-tuned, which suggests that the class prior should be addressed in the
loss and in the split rather than only in the sampler. The relevant lesson for
this paper is narrower: the tail should be preserved in full and the head should
be reduced, not the reverse.

Liu and Burghardt @liu extend the argument to long-tailed losses. They report
that long-tailed recognition objectives combined with regularisation outperform
aggressive data pruning, and that tail classes remain the most fragile under
domain shift. Because camera-trap archives shift by construction whenever a
camera is relocated or a season changes, this result argues against any
evaluation protocol that mixes locations, and it argues for keeping the tail
complete even when its frames are few. Both findings point in the same
direction: pruning is a tool for removing redundancy, not for equalising class
counts.

#heading(numbering: none)[2.2 Detection as a routing decision]

The conventional camera-trap pipeline runs a detector and treats frames without
a detection as empty @beery. This is an acceptable approximation when the
detector is reliable for the target classes and when the background class
dominates. Neither condition holds here. In the archive studied in this paper,
the probability that an annotated animal frame carries no box depends strongly
on the class, which means that a detector threshold tuned on the dataset as a
whole is effectively a class-specific exclusion rule. The pipeline reported by
Beery et al. was designed to reduce review effort on large archives, and its
success criterion is the fraction of empty frames that can be discarded, not the
recall of small or partially occluded animals.

Once detection is understood as a routing decision, two design questions follow.
First, the threshold must be calibrated per class rather than globally, because
the cost of a false positive and the cost of a missed box differ between a
`deer` and a `hare`. Second, the path for frames without a box must still
produce a class prediction, because otherwise the rarest classes are exactly the
ones that disappear. The dual-path design in Section 3.2 is an implementation of
this view: the detector decides the input geometry, not the existence of the
animal.

#heading(numbering: none)[2.3 Redundancy and grouped pruning]

Camera-trap archives are dominated by bursts: sequences recorded within a few
seconds of each other. Sha et al. @sha formalise the consequence for data
pruning. Because frames inside a burst are near-duplicates, pruning at the frame
level either keeps many copies of the same event or discards an event entirely.
Their grouped data pruning method allocates a class quota first and a per-group
quota second, then selects frames inside each group, which preserves event
diversity while reducing volume. Two properties of their formulation carry over
directly here: the quota is computed from the training population only, and the
selection inside a group is deterministic given the confidence scores.

The same reasoning explains why a frame-level random split leaks: the group, not
the frame, is the unit of information. In the archive used here the effect is
extreme, because a single `deer` burst can hold more than a hundred frames and a
single `bear` burst can hold more than a thousand. Any split that ignores the
burst boundary will place nearly identical images on both sides, and any pruning
rule that ignores the class quota will either erase a rare class or leave the
head untouched.

#heading(numbering: none)[2.4 Aggregating evidence across a burst]

A burst produces several predictions for one event, and the aggregation rule
determines the event label. Ordered weighted averaging @yager generalises the
mean by assigning weights to ranked inputs, and data-driven variants derive those
weights from the input distribution. All such operators are agnostic about the
source of the evidence: a blurred frame and a sharp frame enter the same ranking
unless a quality signal is supplied explicitly. Feeding the operator a
confidence score does not solve the problem, because a confidently wrong
prediction on an indistinct frame is still a confident prediction.

Fuzzy inference offers a way to supply the quality signal in an interpretable
form. The Takagi–Sugeno system @takagi maps continuous inputs through linguistic
sets and combines rule consequents by weighted average, so that each rule can be
read as a sentence about the evidence. The price is that the rule base must be
specified, which is why purely data-driven aggregation has been preferred in
recent work. A middle position, adopted here, keeps the rule structure but
parameterises it with two monotone functions that can be fitted on validation
data.

Aggregation also presupposes calibrated inputs. Guo et al. @guo show that
modern networks are systematically overconfident and that a single temperature
scalar fitted on validation data restores usable probabilities. Because the two
input paths of a dual-path pipeline have different visual statistics, calibration
must be applied per path rather than globally; a temperature fitted on crops
underestimates the uncertainty of full frames, which is where the missed
detections live.

A burst is also a weak sequence, and an alternative is to model it as one. A
recurrent or attention-based sequence model over the frames of a burst could in
principle learn the aggregation rule instead of being given it. Two properties of
the archive argue against that choice here. Burst lengths range from a single
frame to more than a thousand, which makes fixed-length sequence batching wasteful; and
the label is attached to the burst, not to the frame, so a sequence model would
inherit exactly the same weak supervision that pooling receives. Pooling with an
explicit reliability weight keeps the decision inspectable, which is a
requirement for the review queue described in Section 3.5.

#heading(numbering: none)[2.5 Gap]

The four literatures above are usually developed in isolation. Curation papers
optimise splits but assume that detection is solved. Long-tail papers assume a
clean split and a fixed evaluation set. Aggregation papers assume a calibrated
single-domain classifier and do not consider that rarity and reliability should
play different roles. We are not aware of a study that couples leakage-free
group curation, routing of failed detections, and reliability-weighted burst
aggregation on the same archive, nor one that ablates the aggregation stage
against calibrated pooling on a split that has been verified free of burst and
location leakage. That coupling is the subject of this paper.
