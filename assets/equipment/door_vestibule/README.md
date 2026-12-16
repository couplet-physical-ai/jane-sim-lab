# door_vestibule: vestibule-to-corridor hollow-metal door

The hinged door in the hollow-metal (HM) frame in the vestibule's south wall. It leads from the vestibule
(dark rubber mat, north) to the short tiled corridor south of it. It is a functional physics asset:
latch, lever lock and closer all work through real contacts and springs, with no joint limits.

**Only the frame was scanned. No leaf was captured.** The leaf, the hinge side, the swing direction and
all the hardware (hinges, lever lock, latch, strike, closer) are **assumptions** agreed with lab-world.
They follow standard US commercial HM practice for an opening of this size. The scan has weak evidence
for the hinge side (two dark pockets on the east jamb, at strike/deadbolt height). Treat every hardware
number below as a model of a typical door, not a measurement of this one.

## Placement (for lab-world)

| | value |
|---|---|
| asset origin | centre of the opening, on the local floor, **at the door stop face** |
| **stop face** | **lab y = -2.941** (frame south face -2.99 + 1-15/16 in door rabbet). This changes the earlier -2.979, which assumed the frame faces were at -2.86 / -3.03. |
| lab pose | **(-0.67, -2.941, -0.035), yaw -90 deg** |
| asset +X | push / opening direction = lab -y (south, into the corridor) |
| asset +Y | lab +x (east = latch jamb); the hinge (west) jamb is at asset -Y |
| asset z = 0 | lab -0.035 = top of the shell's `vestibule` floor slab, which runs under the whole frame throat (to y = -2.99). The leaf's 3/4 in undercut therefore clears the shell geometry. The scan's real floor at the door is -0.082 on both sides; the shell flattened the warped mat to -0.035. If lab-world lowers the floor locally, place the asset at that floor height instead. |
| frame envelope | X -0.122 .. +0.049 (lab y -2.819 .. -2.990), Y +-0.584, z 0 .. 2.286 |
| wall proxy | corridor_west wall face, lab x = -1.33 (asset Y = -0.66), X 0.049 .. 1.499, z 0 .. 2.6. Static collider at `/door_vestibule/standalone_only/proxy_corridor_west_wall` (not part of the frame body), only so the asset validates on its own; lab-world deactivates `standalone_only` in the lab, where its shell `corridor_west` wall is the real stop. |

## What is measured and what is assumed

| item | value | basis | confidence |
|---|---|---|---|
| jamb stop faces | lab x -1.19 / -0.15, 1.04 m apart | lab-world shell survey; re-measured: west jamb inner surface x -1.17..-1.20 | measured-from-scan |
| frame faces / throat | wall faces -2.82 / -2.99, so a 0.17 m throat = **6-3/4 in double-rabbet frame** | lab-world shell (`scenes/lab/data/shell.json` vestibule_south). The scan is noisy at 1-2 cm here: the S-face strip west of the frame reads -2.97, and the jamb bulge (stop) sits at y -2.93..-3.00 at z 1.4-2.0 | measured-from-scan (shell authority) |
| stop on the north half of the throat, leaf rabbet on the south | head soffit section: down-facing surfaces at z 2.185 for y -3.00..-2.95 (rabbet), z 2.13-2.15 for y -2.95..-2.85 (stop) | this author's scan section (see "Head height") | measured-from-scan (weak) |
| frame colour | #595d60 | scan median of the frame head (lab-world) | measured-from-scan |
| opening width | **42 in** (1.067 m between rabbets) | 42 in - 2 x 5/8 in stops = 40.75 in = 1.035 m, against the 1.04 m measured | inferred |
| opening height | **88 in (7'4")** | see below | inferred from scan |
| leaf | 41.75 x 87.125 x 1.75 in (1.0605 x 2.2130 x 0.0445 m), 18 ga honeycomb-core HM, colour = frame colour | SDI clearances: 1/8 in head and edges, 3/4 in undercut | assumed |
| hinge side / swing | west jamb, swings south into the corridor (push from the vestibule, pull from the corridor) | agreed with lab-world; the east-jamb strike-height pockets in the scan are weak support | assumed |
| hinges | 3 x 4.5 x 4.5 in full-mortise butts. The leaf is 87.1 in tall (< 90 in), so 3 hinges. Bottom hinge 10 in from the floor to its bottom edge, top hinge 5 in below the rabbet to its top edge, middle hinge centred. Pin 1/4 in outside the swing face: asset X 0.0508, Y -0.5318 | SDI / ANSI A250.8 hinge locations (not fetched) | assumed |
| lock | cylindrical passage lever lock (Schlage ND / Sargent 10-line class), 2-3/4 in backset, 38 in to centreline, 2-1/8 in cross bore, 1 in edge bore, levers 124.5 mm long (axis to tip), 19 mm round bar 57.5 mm off the face, pointing to the hinge | ANSI A115 / SDI lock preparation, 38 in standard lock height (not fetched); lever proportions estimated | assumed |
| latch | 1/2 in throw bolt, 5/8 x 20 mm head, bevel 12 mm (Y) over 11 mm (X) on the -X face | typical cylindrical latch (estimate) | assumed |
| strike | ASA strike in the east-jamb rabbet. Pocket X 0.010..0.034, 25 mm tall, 16 mm deep; lip X 0.034..0.049 | from the agreed functional design | assumed |
| closer | LCN 4040XP class, parallel-arm, body on the push face near the top hinge side (0.30 x 0.055 x 0.065 m, 4.5 kg). The arm is not modelled: its effect is the hinge drive. | class only; datasheet not fetchable from this box (vendor site 403, search engines blocked) | assumed |

### Head height (nominal 88 in)

In a scan section through the head at x -0.95..-0.4, the down-facing surfaces sit at z 2.185 (median) on
the south rabbet (y -3.00..-2.95) and at z 2.13-2.15 under the stop (y -2.95..-2.85). Lab-world's 2.174 is
the average of the two. The up-facing floor surfaces at the door read -0.082 on both sides; the vestibule
mat further north reads -0.056..-0.065. Opening height (floor to head rabbet):

- from the rabbet: 2.185 + 0.082 = 2.267 m = 89.3 in;
- from the stop: 2.14 + 0.082 + 5/8 in = 2.238 m = 88.1 in;
- from lab-world's mean soffit: 2.256 m = 88.8 in.

All three lie between 88 and 90 in and fall well clear of 84 in (2.134 m) and 86 in. The mean is closer to
**88 in (7'4")**, and so is the rabbet against the shell floor (2.185 + 0.035 = 2.22 m = 87.4 in). The
asset uses 88 in: head rabbet 2.235 m and stop 2.219 m above z = 0, so lab z 2.200 / 2.184 at the agreed
placement. That is 1.5 cm above the scanned rabbet; the scan is accurate to about 2 cm. 88 in is not an
SDI stock height (6'8", 7'0", 7'2", 7'10", 8'0"), but HM frames are made to any height.

## Bodies, joints, stops

| body | contents | mass |
|---|---|---|
| `frame` | 16 ga double-rabbet profile (jambs, head, 5/8 in stops, rabbets, 2 in faces) as collision boxes; strike pocket as a real hole; hinge knuckles (visual) | 25.41 kg |
| `leaf` | 1-3/4 in leaf built from boxes around a 54 mm square cross-bore cavity and a 25.4 mm square edge-bore cavity; latch faceplate lips; latch-case back stop; lock-chassis rest and full-turn stop blocks; closer body | 59.11 kg (bare leaf 53.2 kg) |
| `lever` | both levers + spindle + retractor cam (capsule) + stop tab, one body | 1.011 kg |
| `latch` | bevelled bolt head (convex hull), collar, tail bar, tail plate | 0.073 kg |

| joint | type / axis | physical stops (`exowatt.stop`) | drive |
|---|---|---|---|
| `frame_to_wall` | fixed; body0 = `/door_vestibule/wall_anchor`, a non-rigid Xform at the asset origin | - | - |
| `hinge` | revolute, pin axis (0,0,-1): opening positive | 0 = leaf push face on the frame stop. **93.92 deg** = the pull-side lever meets the corridor west wall (the leaf corner would reach it at 97.28 deg) | closer spring, see below |
| `lever` | revolute about +X through the spindle: lever down positive | 0 = tab on the chassis rest block; 45 deg = tab on the full-turn block | return spring |
| `latch` | prismatic +Y (out of the edge positive) | 0 = collar on the faceplate lips; -12.7 mm = collar on the latch-case back stop | latch spring |

The fixed joint's body0 is the asset's own `wall_anchor` Xform, not an empty rel. An empty body0 would put
the joint frame at the world origin, which is wrong once lab-world translates and rotates the asset. The
anchor follows the placement. PhysX treats a non-rigid body0 as the world at that prim's pose; the harness
treats it as a static frame.

Couplings are contacts, as in the real lock:

- **Lever to latch.** The cam on the spindle points up (+Z). Its tip (18 mm radius, 3 mm round) sits 0.5 mm
  from the latch's tail plate. Turning the lever down swings the tip toward -Y and pushes the plate: at
  45 deg the latch is retracted 18 sin 45 - 0.5 = 12.2 mm. The bolt clears the strike lip at 9.5 mm. The
  coupling works one way only: a bolt pushed in by the strike moves the plate away from the cam.
- **Latch to strike.** As the door closes (-X), the strike lip's corner rides the bolt's bevel and pushes
  the bolt in. The bolt then springs into the pocket. With the door latched, the pocket's +X wall holds
  it against opening (3.8 mm bolt play, 0.2 deg) and the frame stop holds it against -X.
- The bolt and tail are greased brass (`latch_brass_lubed`, mu 0.15, combine `min`; defined in the build
  script).

A static interference sweep of all convex colliders, across the lever (0-45 deg), the latch (0 to -12.7 mm)
and the hinge (0-93.5 deg with the lever turned), finds no overlap. The only contacts are the intended ones.

## Springs and dampers (closer, lever, latch)

| | value | why |
|---|---|---|
| closer spring | k 7.0 N\*m/rad toward -1.20 rad (past closed): 8.4 N\*m at closed, 19.4 N\*m at 90 deg | ADA 404.2.9: interior doors need <= 5 lbf (22.2 N) of continuous force to open fully. At the push point (0.99 m from the pin) that allows <= 22 N\*m at full open, minus the hydraulic share. The target cannot be placed further away: a PhysX D6 twist drive wraps the error at pi, so the slope can only drop to here. The 8.4 N\*m at the latch is EN 1154 size-1 class, the usual compromise for an ADA-adjusted 42 in door; the latch-speed valve gives the bolt its momentum. |
| closer damping (hydraulics) | sweep 70, latch speed 30 (< 12 deg), opening 5, backcheck 25 (> 70 deg opening), all N\*m\*s/rad. The asset authors 70; `behavior_door_vestibule.py` switches by direction and angle (check valve). | ADA 404.2.8.1: 90 -> 12 deg >= 5 s. Overdamped estimate (c/k) ln((pi/2+1.2)/(0.209+1.2)) = 6.8 s. |
| lever return | k 0.80 N\*m/rad toward -1.5 rad: 1.20 N\*m at rest (lever weight 0.35 N\*m), 1.83 N\*m at full turn | ADA 309.4: 5 lbf at the hardware. About 20 N at 85 mm including the latch spring (estimate). |
| latch spring | 200 N/m toward +40 mm: 8.0 N preload, 10.5 N retracted | estimate (cylindrical latch ~2 lbf) |
| contact offsets | 2 mm, rest offset 0 (wall proxy 5 mm) | mm-scale lock parts |

## Masses

Frame: developed 16 ga profile 0.330 m (2 x 2 in faces, 2 x 1/2 in returns, 1-15/16 + 2 in rabbets,
2 x 5/8 in stop sides, 2.81 in stop face) x 1.519 mm x 7850 kg/m3 x (2 jambs 2.286 m + head 1.168 m) =
22.6 kg. Add 7 ga hinge reinforcements 0.87 kg, 12 ga closer reinforcement 0.36 kg, anchors and strike
reinforcement 0.90 kg (estimate), the frame halves of the hinges 0.60 kg and the strike 0.08 kg:
**25.4 kg**.

Leaf: two 18 ga skins (1.214 mm) 44.7 kg, edge returns 1.9 kg, 16 ga top/bottom channels 1.7 kg,
kraft honeycomb 3.0 kg (30 kg/m3, estimate 24-40), adhesive 0.5 kg, 7 ga hinge reinforcement 0.8 kg,
lock reinforcement 0.25 kg and closer reinforcement 0.4 kg. That gives a **bare leaf of 53.2 kg =
4.66 lb/ft2** over 25.26 ft2; 4.5 lb/ft2 is typical for 18 ga honeycomb HM, which would give 51.6 kg.
On the leaf body as well: the door halves of the hinges 0.6 kg, lock chassis + roses + latch case 0.8 kg
(estimate) and the closer body 4.5 kg (estimate). The body totals **59.1 kg**. Levers: solid,
stainless density, 1.01 kg. Latch: brass, 73 g.

## Affordances

| aff | link / joint | action | grip | notes |
|---|---|---|---|---|
| `lever/aff_lever_push` | lever / `lever` | rotate down, action_dir (0,0,-1), 0 -> 45 deg | 19 mm round bar, fingers above/below, 45 mm depth (48 mm free behind the bar) | vestibule side; grasp 85 mm from the spindle; keep it down and push +X to open |
| `lever/aff_lever_pull` | lever / `lever` | same, from the corridor side (approach -X) | same | then pull +X |
| `leaf/aff_push_plate` | leaf / `hinge` | push +X with the closed gripper/palm | - | leaf face 150 mm above the lever rose, 0.99 m from the pin; `travel_preset` lever 45 deg |
| `leaf/aff_edge_pull` | leaf / `hinge` | +X | 44.5 mm across the leaf edge, depth 30 mm | latch edge; reachable only once the door is ajar (3 mm gap when closed); `travel_preset` lever 45 deg |

Measured forces: see Validation.

## Machine state (behaviour)

`behavior_door_vestibule.py` contains no Isaac import and reads joints from the harness or from USD poses.
Each step it:

- switches the hinge damping (check valve, backcheck, sweep, latch speed);
- writes `exowatt:door_angle_deg` (double), `exowatt:door_closed` (bool, < 1 deg) and `exowatt:latched`
  (bool: door < 1 deg and bolt > 4.7 mm out of the edge).

`validation_scenario(ctx)` runs the real sequence and reports times and forces.

## How a robot operates it (lab-robots)

1. **From the vestibule (push side).** Grasp `lever_push`, rotate it down to the stop (about 20 N at the
   grasp point), then push +X through the lever. The door unlatches after about 3.8 mm of bolt play. Let go
   of the lever once the door is ajar (> 3 deg) and push the leaf (`push_plate`) to open. It opens to
   about 94 deg; the open stop is the pull-side lever touching the corridor west wall.
2. **From the corridor (pull side).** Turn `lever_pull` down and pull +X.
3. Release, and the closer shuts and latches the door by itself. Never hold the leaf against the closer
   near the latch.

## Files

- `build_door_vestibule.py`: the generator (eqkit). It also computes the open-stop angle from the
  lever/leaf geometry and the wall proxy.
- `door_vestibule.usda`: the asset.
- `behavior_door_vestibule.py`: closer hydraulics, state and validation scenario.
- `sources/ada_2010_extract.txt`: 2010 ADA Standards 404.2.7, 404.2.8.1, 404.2.9, 309.4, fetched from
  access-board.gov.
- `validation/isaac61.{json,txt}`: Isaac Sim 6.1 headless validation.

## Validation (Isaac Sim 6.1 headless, lab-sim): PASS

GPU dynamics (`-- --gpu-full`, GPU broadphase, gpuMaxNumPartitions 32 as in the lab stage, 2026-11-12, asset sha256
eab33a48d0ba, unchanged, `validation/isaac61_gpufull.*`): **PASS**, every check (load, rest, mass, travel,
affordances, machine) as on CPU.

`validation/isaac61.{json,txt}`, 2026-11-11, asset sha256 a72c208d0aa8. Result:
load / rest / mass / travel / affordances / machine all PASS.

- **rest** (3 s): end speed 0.000 mm/s, base drift 0.000 mm. The closer holds the leaf on the stop, the
  return spring holds the lever on its rest block, the latch spring holds the bolt in the pocket.
- **mass**: 85.600 kg (frame 25.409, leaf 59.107, lever 1.011, latch 0.073), PhysX = authored.
- **travel**:
  - hinge (lever held at 45 deg by `travel_preset`): 93.91 deg against the 93.92 deg stop under a 201 N\*m
    slam (overshoot 0.23 deg), and 0.01 deg against the closed stop.
  - lever: 45.01 / -0.03 deg.
  - latch: 0.0 mm and -10.8 mm against the -12.7 mm stop, within the 2 mm tolerance. The harness sizes the
    test force from k x stop (2.5 N, x4 = 10.2 N), but the preloaded spring pushes back 10.5 N at full
    retraction, so the force balances about 1 mm before the stop. The bolt does reach -12.2 mm through
    the cam and -10.8 mm through the strike in the scenario.
- **affordances** (force at first motion):
  - `lever_push` 10.0 N, `lever_pull` 9.6 N, each reaching the 45 deg stop.
  - `push_plate` 12.8 N and `edge_pull` 12.0 N, each reaching the 60 deg `open_at` (67 / 64 deg by the end
    of the pull).
  - The generic pull lasts only 4.5 s at <= 0.25 m/s, and a full 94 deg swing at about 1 m radius needs
    6.6 s. So `open_at` is 60 deg (about 0.9 m clear passage); the scenario covers the full swing.
- **machine scenario** (`validation_scenario`, all PASS):

| check | result |
|---|---|
| latched door, 100 N at the push plate +X / -X | 0.27 deg (bolt play) / 0.00 deg: holds |
| lever down (ramp at 85 mm) | starts at 10.4 N, full turn at **17.3 N** (<= 22.2 N, ADA 309.4); latch -12.21 mm |
| push through the held lever | unlatched and 1 deg after 0.40 s, max 16.1 N |
| opening force at 0.08 rad/s, push plate, 10-90 deg | **max 15.9 N, mean 12.7 N** (15 deg 9.8, 45 deg 12.2, 75 deg 15.4, 89 deg 15.8 N) (<= 22.2 N, ADA 404.2.9) |
| open stop (40 N push) | 93.91 deg (pull lever on the corridor west wall) |
| lever after release | -0.02 deg (springs back to its rest stop) |
| closing time 90 -> 12 deg | **8.07 s** (>= 5 s, ADA 404.2.8.1) |
| re-latch | bolt pushed in to -10.78 mm by the strike lip, snaps out; latched 9.71 s after release (1.0 s after 12 deg); door_closed and latched true |
| re-latched door, 100 N push / corridor lever | 0.27 deg; pull-side lever full turn 16.1 N, latch -11.9 mm |

Placement proof (`validation/placed/`): a wrapper stage references the asset with translate
(1.33, 2.941, 0.035) + rotateZ -90, the same kind of transform lab-world applies, and the harness runs on it
(`--only=travel`). Result: rest PASS (vmax 4 mm/s, no snap to the origin) and travel PASS for hinge, lever
and latch. The `wall_anchor` body0 therefore follows the placement.

Run 1 (same day) failed two checks, fixed in the current asset:

- The hinge bounced off the wall (proxy restitution 0.55 steel). The wall proxy is now painted gypsum,
  e = 0.15.
- The full-swing affordance pulls ran out of time. Fixed with `open_at` 60 deg.

## Open issues

- The hardware is assumed. If someone photographs the real door (hinge side, closer, lever, wall stop),
  update the build constants.
- There is probably a wall bumper in reality. Without one, the pull-side lever is the open stop.
