# Puzzle C: fine 20-second center tracking (incremental patch)

Base: `crs93_puzzleC_20s_tracking_v16_UPDATED.zip` or original `(16)` with the
previous `crs93_puzzleC_track20_from_v16.patch` already applied.

- Run without `--collision-guard` only when laboratory personnel have verified
  physical clearance for the entire rotating scene. This mode **does not**
  perform the expensive sampled robot-vs-moving-rod collision search.
  This is **not proof** that the arm/handle cannot hit the plate or rod.
- The first approach to point 0 uses the existing IK logic. Only after the
  camera and robot verify the actual arrival does the 20 s timer start.
- During these 20 s, the hoop's orientation is fixed relative to the robot
  base. This works geometrically for **C's vertical upper rod segment**:
  the center can follow the circular trajectory without rotating the handle
  with the plate. It is not intended for other rod shapes/modes.
- Each subsequent requested move is bounded by 20 mm of Cartesian center
  translation and 15 degrees for every joint, with the old measured
  move-time factor and adaptive bias. If the robot cannot keep up with those
  caps, the software stops sending new commands instead of forcing a jump.
  Software-generated stop of an already executing movement is not available.
- Remains: joint limits, wrist-singularity protection, target/branch IK
  consistency, original endpoint workspace check, measured camera freshness,
  and modelled full-turn stationary hoop/rod clearance.
- At 20 s no traversal or home is commanded. The app also refuses an
  **automatic** home on exit after Mode C, even with no --collision-guard.
  Leaving the robot stationary does **not** make a rotating rod safe.
- `c` is polled between position commands (not a low-level emergency stop).

Start: `uv run main.py --real --no-home` only when homing was already verified
and the robot remained powered; otherwise follow the lab's homing procedure.
Do not add `--collision-guard` for this simplified diagnostic. The original
camera view remains on. Keep an authorized operator and E-stop available.

Key logs: `C fine tracking`, `C fine step`, `Sync tracking`,
`C TRACKING | remaining`, and camera phase residual.

Important limitation: the CRS interface exposes individual position moves,
not a verified streaming velocity controller. Shorter target distances do not
make the hardware cycle arbitrarily fast: measured move overhead remains
approximately 0.33 s, so fully smooth 50-100 Hz servocontrol cannot be
obtained just by shortening the steps. Do not execute near rotating obstacles
until clearance is validated using non-moving/offline setup.
