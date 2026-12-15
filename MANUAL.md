# Manual

How to run the application and why it behaves the way it does.

## Running

```sh
uv run main.py [--real] [--robot crs93|crs97] [--no-home] [--no-view]
```

| Command | What it does | Why |
|---|---|---|
| `uv run main.py` | Starts with a virtual CRS93. No connection to the controller, only computations like `fk` and `ik` work, calls that need the robot are skipped. | Safe default. Nobody connects to the real robot by accident. |
| `uv run main.py --real` | Connects to the real robot and shows a warning. | Connecting to the real robot must be an explicit decision. |
| `uv run main.py --real --robot crs97` | Connects to the real CRS97. Default is `crs93`. | Both stations are in the lab and `ctu_crs` supports both. |
| `uv run main.py --real --no-home` | Initializes the robot without hard and soft home. | Homing is only needed after the control unit was powered off. After an emergency stop or opening the cage it is not, so we save time and unnecessary motion. |
| `uv run main.py --real --no-view` | Runs without the camera window. The camera and the vision keep running. | The window needs a display, e.g. over SSH there is none. |

## Camera window

With the real robot a window with the live camera image opens at start. The virtual robot has no camera, so there is no window.

The window shows:

- A larger red dot where the hoop detection thinks the hoop center is, in every image. No dot means the hoop was not found. The same center is recorded by Space in the manual move.
- A green dot where the vision thinks the rod starts on the plate, with the x axis (red arrow) and the y axis (green arrow) of the plate from it. Shown only when a homography is saved and a marker of the plate is seen.
- Every detected ArUco marker (`DICT_4X4_50`) with its outline, ID and a red dot in its top left corner, also markers that do not belong to the plate. This way the IDs on the plates can be checked.
- A status line in the top left corner, e.g. `10.0 fps | markers: 0, 1`. The frame rate is averaged over the last 10 frames and shows how many images the application really gets.

The rod and prediction will be added when they are implemented.

The window is display only. Keys pressed in it do nothing, all control stays in the terminal. Closing it does not stop the robot or the application, the window does not come back until the next start.

If the camera fails, the image freezes and the error is in `app.log`, the robot is not affected.

## Startup

1. With `--real` a warning shows that the application is connected to the real robot.
2. The initialization starts only after pressing Enter, so the robot does not move right after the command is run. While it runs, the terminal shows that the robot is being initialized.
3. The main menu appears.

With the virtual robot the initialization is skipped and the menu appears right away.

The header above the menu always shows the robot, whether it is real or virtual, the running mode, the current state and the folder with logs.

## Logs

Every run creates a folder `runs/<date_time>/` with `app.log`. Everything the application does is logged there: start, warnings, initialization, menu choices, errors with details and shutdown. Telemetry and camera images of the run will be stored in the same folder. Error messages in the terminal point to this file.

## Menu

| Option | What it does | Why |
|---|---|---|
| A1, A2, B, C, D | Runs the puzzle mode, see below. Only with the real robot. | One mode per puzzle variant, from the easiest to the hardest. |
| Soft home | Moves the robot to the home position. | Return to a known position, e.g. after stopping a mode. |
| Release | Engages the brakes and disconnects feedback. Wait until the robot stops and do not use it above the work surface, the arm can slightly drop. | Required before entering the safety cage. |
| Reset motors | Resets motors in an error state. | Recovery after a motor error (flashing green and red LED). |
| Manual move | Moves the hoop from the keyboard and records calibration points, see below. Only with the real robot. | Calibration of the camera without preparing poses in advance. |
| Rod check D | Moves the hoop onto rod D of a standing table where the model has it, see below. Only with the real robot. | Finds errors of the marker positions, the homography, the plate height or the rod model, which the puzzle logs cannot show. |
| Quit | Same as Ctrl+C. | |

Soft home, Release and Reset motors are blocked with the virtual robot, they need the controller.

## Puzzle mode

1. Checks that the camera and a saved homography are there, otherwise nothing moves. The height of the plate is `PLATE_HEIGHT` in `hoop_guide/plate.py`.
2. Measures the table motion from the first 50 frames with the plate, about 11.5 s right at the start. It gives the angular velocity up to a few percent off, which made the plate up to 14° off its prediction at the end of a run of rod C; rod D refines it before its start, see below. The arm must not hide the markers. When the frames are not collected within 35 s the mode ends.
3. Moves the hoop to the synchronization point, 5 cm outward along the free end tangent (sideways for D), and follows the rotation there.
4. Enter simulates the run down the rod and the wait at the bottom for starts in the next 30 s and picks the one that keeps the joints farthest from their limits and from a step of 45°. The way back up is not simulated, it is not scored, the hoop goes up as far as it can, see step 7. Starts are tried only from 1.5 times the time the previous search took (10 s before the first search), so the search ends before them. The hoop follows the synchronization point until the start. Without such a start, or when the search took longer and the start has passed, a warning is shown and Enter searches again.
5. At the start the hoop goes down the rod point by point, every step planned again from the real time and joint angles.
6. At 4 cm above the plate the hoop follows the rotation for 1 s.
7. Goes back up the rod to the synchronization point and then home. When the next point up is out of reach, the hoop follows the point it is at and tries again, for at most 30 s (`BACK_OUT_HOLD_TIMEOUT`, about one turn of the table). After that a warning asks for the Emergency Stop.

Puzzle D replaces steps 3 and 4 with these three, because the robot cannot follow its synchronization point, the hoop held level in a vertical plane, for long:

3. The hoop stays in its starting position (the operator should place it at soft home before starting D). The run is now searched **automatically without Enter**, after the initial plate measurement. The full planning stage, including the 30 s refinement baseline, simulated runs and final re-timing, has a **60 s monotonic-clock budget** (`D_SEARCH_TIME_LIMIT` in `hoop_guide/puzzle_mode.py`). This is checked between calculations; a single blocking IK call cannot be interrupted. If no feasible run is found or the budget expires, no move is sent. Starts are tried every 1 s during one turn of the table, from 1.5 times the expected search time (10 s before the first search), and the search stops after the first start with a run that keeps the joints 3° from their limits (`GOOD_JOINT_MARGIN`). Runs with less than 2° (`MIN_JOINT_MARGIN`) are not used, two such runs failed on the rod on 2026-12-01. Each start is tried with the handle every 60° around the hoop axis and every joint configuration that reaches it. A run goes when the hoop can reach the synchronization point and stand there **at least 3 s before the start** (`WAIT_MARGIN`), the turning rod passes the stationary hoop, its handle and the ball of the wrist by at least 5 mm in every heading of the table (`ROD_CLEARANCE` in `hoop_guide/collision.py`), and the run goes down and follows the bottom. The way back up is not simulated, the puzzle is solved at the bottom and the hoop goes up as far as it can, see step 7. When the search has ended, the run with the joints farthest from their limits is picked. A run the hoop would not reach in time any more is moved by whole turns of the table. Rod D is followed in steps of 3 cm instead of 1.5 cm, and every step picks, of the hoop turns at most 20° more away than the nearest one that goes, the one with the joints farthest from their limits and with the smallest step, the smaller of the two margins.
4. Before the search and again before the hoop moves, the table motion is fitted again to the measured frames and 10 new ones (`REFINE_SAMPLE_COUNT`, about 2 s). Before the search the frames are collected until they span 30 s from the start of the measurement (`SEARCH_BASELINE`), the operator sees how long it takes. The long time between them makes the angular velocity more accurate: on 2026-12-01 the 50 measured frames gave it up to 4 % off and the start was moved by up to 37°, and the runs simulated with it went other ways than the real ones. Refined before the search, the search simulates the table as it turns. After the search the start moves to when the plate has, by the newest motion, the heading it was planned for. The log says how far the plate is off the previous prediction each time. Without the new frames the measured motion is kept.
5. The hoop moves at once to the planned joint angles at the synchronization point of the start and stands there, the rod turns toward it. c during search stops the run before motion; c while it stands returns it home. An arrival with less than 3 s to spare prevents the descent and returns it home. Without a feasible plan the run ends without moving. While it stands, the frames seen refine the motion once more 1 s before the start (`FINAL_REFINE_LEAD`), and the start moves to when the plate has the planned heading. With fewer than 3 frames with the plate, the arm may hide it, nothing changes.

Every step is aimed where the rod will be when the robot arrives: the time of the move at the joint speeds of `ctu_crs`, times `MOVE_TIME_FACTOR` for speeding up and slowing down, plus `MOVE_OVERHEAD`. The next step is sent when the robot stands still. The log has the expected and the real time, the handle angle and the joint angles of every step.

To compare the simulation with the real run, the log also has:

- `Simulated step ...` for every step of the chosen run: when it is sent and arrives, counted from the start, its handle angle and joint angles. `Simulated run: ...` sums it up with the joint margin and how long the search took.
- `Check ...` after every step on the rod:
  - how far the hoop center, from the measured joint angles, is from the predicted rod axis, and how much of that is ahead of the rod in the direction it moves (negative is behind),
  - how much later (+) or earlier (−) the step was sent than in the simulation,
  - how far the plate seen by the camera is from its prediction, in millimeters and degrees, and which markers the camera sees.

The handle points toward the robot base and the hoop axis follows the rod at the start. For rod D the initial tangent is horizontal and can point directly at the robot base, so the handle follows the plate y axis instead, keeping the orientation continuous around the curved bend. Every step keeps the turn of the hoop of the previous one when the robot can reach the point with it. Otherwise it tries other handle angles 10° apart and a tilt of the hoop axis by 10° from the rod in 8 directions, ordered by how far they are from the previous turn, a change of the tilt counting as 15° more. A tilt of 10° costs about 1.4 mm of the clearance between the rod and the hoop. A turn goes when the joints are within their limits, above the table, the rod stays 5 mm outside a ball of 9.2 cm about joint 5 (`WRIST_RADIUS` in `hoop_guide/collision.py`, it holds the end of link 4, links 5 and 6, the flange and the adapter by the meshes of `crs_description`; the arm before joint 4 does not get near the rod), joints 4 and 6 are at most 170° from zero (on 2026-12-01 joint 6 sent to 180° made a full turn with the hoop on the rod), joint 5 is at least 10° from zero (at zero the wrist is in its singularity and joints 4 and 6 turn far for a small move) and none turns by more than 45° in the step, a larger turn would mean the arm swings into another joint configuration with the hoop on the rod. When no turn goes, the hoop goes back out of the rod. Only the first move from home to the synchronization point may turn the joints further. The start search simulates the same choice.

When the camera window shows both plate markers, its status line also
shows `marker delta: ... mm, ... deg`. This is a camera-only consistency
check even before starting puzzle mode D; it never commands a robot move.

### Camera phase and marker diagnostics for rod D

The D run logs `D plate measurement quality` after the initial fit and
`D plate refinement quality` after each later fit. The normal `Check down`
and `Check up` messages now include the same per-frame diagnostics:

- `plate ... off the prediction`: fused plate pose versus the model.
- `ID 1` / `ID 2`: independent marker-based plate poses versus the model.
- `inter-marker`: discrepancy between the two markers in the same image,
  reported only when both are visible. A large value suggests marker
  detection, marker placement or projection error, not angular-velocity drift.
- `frame age`: how old the already-grabbed image is when logged. It **does
  not measure camera exposure latency**; `CAMERA_LATENCY = 0.15` s is still
  only an estimate.

If both markers agree with each other but both drift away from the table
model, examine motion estimation and camera timestamps. If they disagree,
verify `MARKER_CENTERS`, marker orientations and the calibration plane.
The homography's calibration RMS is measured on its nine training points,
not on independently verified plate poses. None of these diagnostics
changes the motion or collision decisions.

### Camera-only plate diagnostic test

Select **Plate diagnostics (camera only)** in the main menu. This test sends
**no movement commands**, does not modify the plate estimator, IK, or the
collision logic, and requires a saved `config/homography.json`. It records:

1. **Stationary**: stop the rotating table, leave both markers visible, then
   press Enter. The program records 15 seconds of camera measurements.
2. **Rotating**: start rotating the table, press Enter, and keep it turning
   for 40 seconds. No robot motion is needed.

Each camera frame is saved to `runs/<date_time>/plate_diagnostics.csv`, with
marker IDs and visibility, image coordinates [px], independently estimated
plate poses [mm and deg], marker-to-marker error in robot and plate axes,
mapped marker side length [mm], and frame age [ms]. Missing markers have
empty CSV values rather than fabricated readings. `app.log` also contains
summaries with marker visibility, median and 95th-percentile disagreement,
stationary center jitter, and independently fitted angular speeds from marker
1, marker 2, and the fused estimate. The phase named `rotating` is analyzed
after the first 3 s to allow the table to reach a steady speed.

Interpretation:

- A nearly fixed disagreement vector **in the plate axes** suggests the two
  marker positions/orientations in the plate model should be checked.
- Error depending on image position suggests the homography or lens
  distortion may be involved; this is not a camera-intrinsics calibration.
- Different marker angular-velocity fits or large heading residuals suggest
  unstable detections. Check visibility and compare the CSV time series.
- The marker agreement alone cannot establish the true rod center or
  measure absolute camera latency. Physical validation is still required.

The diagnostic action itself does not move the robot, but **ordinary app
initialization and shutdown may home the robot**. Use only with a safe robot
pose and follow the normal startup/shutdown procedure.

## Table check

No move is sent that would bring the robot or the hoop below the plate top, `PLATE_HEIGHT` in `hoop_guide/plate.py`, now 7 cm above the robot base frame origin. The arm joints are checked with a radius of 4 cm, the flange with 3 cm and the hoop at the lowest point of its ring. The radii are estimates. A pose that only goes below is treated as out of reach, in every mode including the manual move.

For the calibration this means the hoop center must stay at least about 10 cm high with the flange pointing down, the flange is then beside the hoop at the same height.

## Manual move

The table shows the target and the current position of the hoop center in the robot frame, how far the hoop was turned, the target and the current direction of the hoop axes, the number of recorded points and what happened last.

| Key | What it does |
|---|---|
| Up, Down | Selects the row x, y, z, rotation x, rotation y, rotation z or Exit. |
| Left, Right | Changes the target position in the selected axis by 10 mm, Right increases it. On a rotation row turns the target by 5° about that axis of the robot frame, Right counterclockwise when viewed against the axis. |
| Enter | On a position or rotation row moves the hoop to the whole target. On Exit returns to the menu. |
| Space | Records a calibration point: the hoop center in the newest camera image and the current position. |

- The robot moves only after Enter. The target starts at the pose the hoop had when the mode started.
- Every rotation row turns the hoop about an axis of the robot frame that goes through the hoop center, whatever the orientation of the hoop is. From the home position, where the flange points forward along x, 90° on rotation y points it down.
- The turned column sums the key presses on each row since the mode started. The orientation itself is shown by the hoop z and x axis, written as directions in the robot frame, e.g. 0.00 0.00 -1.00 for a hoop z axis that points down.
- While the robot moves, keys are ignored. The move can only be stopped by the Emergency Stop button.
- A point is refused when the camera has no image yet, the hoop is not found, or the height differs from the first point by more than 10 mm.
- After 9 points the homography is computed. It is saved to `config/homography.json` only when its error on the 9 points is at most 10 mm, otherwise the file stays as it was. In both cases the points are dropped and counting starts again.
- The camera window uses the new homography after the application is restarted.
- Leaving the mode drops the recorded points.

## Rod check

The puzzle logs compare the hoop from the joint angles with the rod from the markers, the homography and the rod model. Both come from models, so an error in them makes the robot follow a rod that is somewhere else, while the logs look fine. On 2026-12-02 the plate was within 2° of its prediction and the hoop within 2 mm of the predicted rod, yet the rod nearly hit the hoop.

1. Stop the table, rod D on the plate.
2. Rod check D measures the standing plate from 10 frames. When it moved by more than 0.5° or 2 mm between them, it asks to stop the table.
3. Enter moves the hoop to the synchronization point 5 cm before the free end, Enter to the free end, so the rod should go through the hoop center. Each time the log and the screen have the planned hoop center and the one from the measured joint angles.
4. Measure how far the rod is from the hoop center, along the robot x and y axes, then Enter or c moves the hoop back to the synchronization point.
5. Repeat with the plate turned to 2 or 3 other headings. An offset in the same direction of the robot frame every time points to the homography or the plate height, one that turns with the plate to the marker positions or the rod model. No offset points back to the timing, e.g. `CAMERA_LATENCY`.

## Keys

| Key | What it does | Why |
|---|---|---|
| `c` | Stops the running mode. Before the hoop goes down the rod, no new commands are sent, the robot finishes the current short step and stays where it is. On the rod the hoop goes back out to the synchronization point and home, `c` does not stop that. Back to the menu. | Uses only the public `ctu_crs` API. An immediate stop through the controller is not available there. A hoop standing on the rotating rod would be pushed by it. |
| Ctrl+C | Stops the motion, waits until the robot stands still, then `soft_home()` and `close()`. Further Ctrl+C during this is ignored. Works anytime. | The robot always ends in a known state and the connection is closed, as the station manual requires. |

The software stop does not replace the Emergency Stop button. If the robot behaves unexpectedly, press it.

## Two-height camera calibration (2 x 9 points)

Use the separate menu option **Two-height camera calibration (2 x 9 points)**.
It estimates a single perspective camera model from 18 hoop-center
observations. The program **does not require you to compute two homographies**.
The original `Manual move` mode remains unchanged.

1. Ensure the rod/plate and workspace allow safe manual movements. Stop the
   rotating plate. The robot **does not move automatically** in this mode;
   arrow keys change targets, Enter commands a move, Space saves a point.
2. Record **nine well-spread XY positions** at one safe hoop-center height
   (for example 150 mm in robot coordinates), using Space after each move.
   Use the same hoop orientation for both levels. The program displays
   `points 1/18` through `9/18`.
3. Move the hoop up by **at least 40 mm**, preferably 50 mm if safe. Repeat
   **the same nine XY locations in exactly the same order** at the second
   height (for example 200 mm). A mismatch of more than 5 mm in XY or a
   height variation of more than 4 mm per level is rejected.
4. After the 18th point the software computes a 3D perspective projection,
   then derives a **single pixel-to-XY homography** at `PLATE_HEIGHT = 0.07 m`,
   the assumed *top surface of the plate where the markers lie*.
   **Verify the actual marker height in robot coordinates before use.**
5. The results are kept in the current `runs/<date_time>/` directory:
   `height_calibration_points.json` contains the 18 measured pixel/XYZ pairs;
   `height_homography_candidate.json` contains the candidate homography;
   `app.log` contains fit error and validation values.
6. The active `config/homography.json` is overwritten **only** if both
   ArUco markers are visible in a recent image, their measured sides are
   within 3 mm of 40 mm and their independent estimated plate centers agree
   within 3 mm. The prior active file is backed up as
   `runs/<date_time>/homography_before_height_calibration.json`.
   If validation cannot run because the hoop blocks a marker, safely move
   the hoop away and press Space again. The 18 samples stay recorded.
7. **Restart the application** to load the new homography. Check the physical
   rod/hoop alignment with the table stopped before attempting Mode D.

This simple two-plane camera model does not remove lens distortion. Even a
valid marker size and agreement is not a guarantee of absolute robot-to-plate
accuracy. Do not copy the candidate JSON into the active config without
validating its geometry. Only one 3x3 homography is used by existing planning.

### Rod D: sampled J4--J6 and hoop collision preflight

For the real robot, after the existing D IK/time search and final camera
refinement, the program now checks the chosen run **before its first motion**.
The inexpensive geometric model checks the rod D centerline (inflated for
its 10x10 mm square cross section) against two capsules from joint frame J4
to J5 and J5 to J6/flange, the original 92 mm sphere around J5, and the
annular hoop and its handle. It predicts the rod's rotation while sampling
the arm's joint-space motion during the approach, stationary waiting, descent
and bottom-following steps. If a candidate fails, another already-discovered
start is tried, within the original time budget. No arm motion is sent if
none passes. The log shows `D J4-J6/hoop collision preflight ...` and
calculation time and minimum sampled clearance.

During the descent, the controller **does not repeat the expensive sampled
sweep**: before a new command it compares current joints, target joints,
arrival time and predicted table phase with the previously checked plan.
The current thresholds are in `hoop_guide/swept_collision.py`. If the step
falls outside this corridor, the program sends no further automatic move
and tells the operator to stop the table and intervene safely. A final camera
phase and plate-center change outside the tolerance also prevents descent.

**Limitations:** This is a geometric approximation, **not a certified
collision-free swept volume**. Joint-frame axes and radii are rough proxies
for physical links, controller interpolation is approximated by linear joint
interpolation, the robot/table can move between samples, and camera/robot
errors may exceed the margins. The radii (`ARM_RADIUS`, `FLANGE_RADIUS`,
`WRIST_RADIUS`) require physical verification. The existing scheduler
simulates **descent and bottom only**; an ascent is not prevalidated. The
new checks do not protect the rest of the robot, table or self-collisions
beyond the previously existing limits. The system cannot automatically
stop the rotating table, so a failed step on the rod can itself be unsafe.

Do **not** treat a passing preflight as approval for an unattended real run.
Validate the geometry, timing and full movement offline first, with appropriate
physical supervision and emergency-stop access.
