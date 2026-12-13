#heading(numbering: none)[6 Future Work]

Four extensions follow directly from the design. First, the augmentation policy
deliberately excludes background-aware copy-paste, which composes tail-class
crops onto empty backgrounds matched by camera cluster and colour mode; it is
the most plausible next gain for `lynx` and `wolf` at unseen locations and is
specified as an extension of the augmentation policy. Second, the triage score
produced in P4 defines a review queue, which makes active learning a natural
extension: labels obtained from the critical-review zone can be fed back into
the train split under the same group constraints. Third, the location proxy is
inferred from background hashes, and validating it against camera metadata from
another protected area would establish how far the split protocol transfers.
Fourth, the pipeline assigns one label per burst; extending the sequence
aggregation to multiple animals per event would require a detection-level
sequence model rather than a burst-level pooling rule.
