# Post-chorus 2 seed components

The preserved studio seed from 4:31.7167 to 4:49 combines a timed baseline,
contributions inherited from the preceding solo and post-chorus, the later
low/high response, and an interaction term. The component evidence comes
from controlled replays of the original generator and later historical
scripts; source snapshot and replay hashes are recorded in
`choreography-postchorus2-full-c-components.json`.

`verify_post2_seed_components_portable.py` sums the pinned evidence against
the approved studio score. All 1,037 frames match within 7.22e-15 per
coordinate. The interaction reaches approximately 0.00203 in one
coordinate, so omitting it is not an exact replay.

These are counterfactual terms evaluated at one set of settings, not a
general independent linear mixer: shared clipping and blending make the
interaction depend on the inputs. To edit a gain, rerun the ordered source
operations and calculate the changed result, rather than scaling a stored
term while holding interaction fixed. The cardioid-run wobble uses a
symmetric Gaussian filter on prior motion and therefore depends on future
studio samples; this proof does not establish a causal live controller.
