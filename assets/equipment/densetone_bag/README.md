# densetone_bag: Ziploc bag of Denstone 57 balls

The clear zipper bag (pink zipper, "Ziploc" print) lying at the north-west corner of `table_centre`,
holding one layer of 1 in Denstone 57 balls (see `../densetone/README.md`).

| | |
|---|---|
| Body | single rigid body at the root `/densetone_bag` (prop), origin = centre of the ball layer on the table surface, +X = along the zipper (the empty end of the bag is +X) |
| Contents | 40 x 28 mm (1 in) Denstone 57 balls, hex layer 7 x 6 (pitch 28.5 x 24.7 mm), 26.0 g each = 1.041 kg |
| Bag | 1-gallon LDPE zipper freezer bag, ~9.5 g (estimate), outline 0.33 x 0.23 m as lying in the scan |
| Mass | 1.050 kg |
| Collision | the 40 spheres (compound) + 2 mm film pad; physics materials denstone57 / ldpe_bag |
| Affordance | `aff_flap`: pinch the empty end of the bag (2 film layers, grip width 2 mm) to lift it |

Sources and confidence: position, outline and layer size measured from the scan (top ortho of the table
at 4000 px/m: ball layer x -0.43..-0.236, y 1.88..2.03 in the lab frame); the ball count (40) is an
estimate (6 rows x 7 columns visible, some hidden under the label); bag mass is an estimate. The
contents are a rigid clump in this model: balls do not move inside the bag. To take a ball out the
robot uses the loose balls next to it (see `../table_centre/table_centre_with_samples.usda`).

Custom-modelled. Files: `build_densetone_bag.py` -> `densetone_bag.usda`, `validation/`.
