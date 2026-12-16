# test_rig: custom aluminium T-slot test cart

The aluminium T-slot cart in the east-centre of the room, modelled as a geometry-only stand-in: a 1.5 in T-slot
frame on four levelling feet, a flat aluminium deck, and two 1 in T-slot rails on the deck carrying a flat plate.
It has no joints and no machine state; small lab items rest on the deck.

## Asset

| | |
|---|---|
| Frame | origin = footprint centre on the floor, lab (1.54, 1.01, 0); +X = lab -Y, lab-world yaw -90 |
| Envelope | 0.98 x 1.06 x 1.24 m; frame lab x 1.02..2.06, y 0.53..1.49 and deck top z 1.209 (from the scan) |
| Frame | 4 posts, perimeter rails at 3 levels, 1.5 in T-slot (2.14 kg/m, catalogue part) |
| Deck | 3 mm aluminium sheet, top z 1.209 |
| Deck rails + plate | two 1 in T-slot rails (0.744 kg/m, catalogue part) and a 1/8 in aluminium plate resting on them |
| Mass | 45.7 kg (geometry x density), one rigid body `body` with box colliders |

## Affordance

`body/aff_deck` (place_site): the deck south of the rails, asset (0.27, -0.01, 1.209) = lab (1.53, 0.74, 1.209).

## Placement

`placement.json`: lab (1.54, 1.01, 0), yaw -90; stands free on its 4 feet.

Files: `build_test_rig.py` -> `test_rig.usda` (needs only usd-core: `python assets/equipment/test_rig/build_test_rig.py`).
