# Superseded material

These are the scripts and HTML report behind the first version of the manuscript, kept for
provenance. **Do not cite their numbers.** They run and mostly reproduce the first version's
tables, but the protocol had problems that `code/benchmark.py` fixes:

| Problem | Effect |
|:--|:--|
| UNSW-NB15 was tested on a random slice of its *training* file | 97% of Generic test attacks were exact copies of training rows |
| GPM's update was projected before Adam's rescaling, and biases were not projected | about 20% of the update norm landed in the protected subspace, so GPM and "SOUL-Base" looked worse than they are |
| Replay+EWC used an untuned λ = 0.05 | validation selects values 20 to 20,000 times larger |
| Headline tables used one seed, and several seeds were hard-coded | baseline numbers differ between machines with the same code |
| "SOUL-Base" is GPM plus replay, not the SOUL system | renamed GPM+Replay |
| No trivial reference points | on CIC-IDS2017, streaming accuracy with 0% labels is below a detector that never alerts |

`fb_nsla_auto.py` (streaming) and `fb_nsla_pytorch.py` were not re-validated under the new protocol
and are not part of the paper's claims.
