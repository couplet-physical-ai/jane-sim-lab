# table_centre: centre sample table

The plywood-topped table in the middle of the lab holding the TES media samples: the bag of Denstone 57
balls, 8 loose balls, a grey ceramic honeycomb disc, slag/stone bags, a finned heater ring.

| | |
|---|---|
| Frame | origin = footprint centre on the floor; **+X = front = the south long side (lab -y)**: lab-world yaw -90 deg at lab (0.245, 1.821) |
| Top | 3/4 in (19 mm) plywood board 0.586 x 1.41 m, top z = 0.777 m, colour #b59974 (scan median) |
| Frame | 4 legs + aprons, black powder-coated 25 x 25 x 1.5 mm steel square tube (generic, see below) |
| Mass | 17.3 kg (board 8.8 kg at 560 kg/m3 + frame 8.5 kg) |
| Joints | none (static furniture, one free rigid body resting on the floor) |
| Affordances | `aff_top_centre`, `aff_west_end` (place sites on the top) |

Sources: board size, height and colour measured from the scan (`tools/scanmeasure.py box
-0.6,1.45,0.70,1.05,2.2,0.79`: x -0.464..0.95, y 1.528..2.114, top 0.777). **The supports under the board
are not visible in the scan** (cardboard boxes stand under and around it; one black leg with a diagonal
brace shows at the east end), so the frame is a generic steel table frame (confidence: generic). A
photo of the table's underside would let us replace it with the real one.

## With the samples as scanned

`table_centre_with_samples.usda` (defaultPrim `/table_centre_with_samples`, same frame as the table)
references this table + `densetone_bag` + 8 loose `densetone` balls at their scan positions;
`scan_layout.json` lists the poses in the table frame and the lab frame. lab-world can reference the
composition instead of the bare table.

Custom-modelled. Files: `build_table_centre.py` -> `table_centre.usda`, `table_centre_with_samples.usda`,
`scan_layout.json`, `validation/`.
