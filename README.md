# SCOPE

**Identifying and Resolving GPU Warp Scheduling Conflicts through Minimal Hardware Observations**

SCOPE uses one observation from a returning load to resolve conflicts between warp orders. For six overlapping windows with one load slot, two of the ten directed neighbor tests attain the eight-row bound. The controller trades an extra observation for a shorter scheduling hint.

## Check the finite result

From the repository root, run the following command with Python 3.9 or newer. It needs no external packages.

    python3 -B analysis/fixed.py

The checker enumerates 32,768 column patterns, 128 signatures, 37 supports and 70 fixed-weight minima. It checks both feasible directions against the included tables. The controller sources, verification records and synthesis scripts are in the controller directory. Rebuilding the isolated hardware requires a matching SKY130 library and external synthesis tools.
