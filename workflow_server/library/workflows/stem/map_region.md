## When to use
To survey an area larger than one image and keep every tile with its place.

## Settings
- `width_m` and `height_m` give the area; the centre is the present position when `x_m` and `y_m` are empty.
- `fov_m` and `overlap` set the tiles. An overlap of 0.3 survives a stage that moves 20 percent too far.
- `calibrate` runs calibrate_stage first when there is more than one tile. Set it to false and give `turn` and `scale` to save three scans. Over an area with too little detail the calibration finds no match; the map then uses `turn` and `scale` and gives `calibrated` false.

## Pitfalls
- The stage reading of a tile is not its place. `x_m` and `y_m` of a tile come from matching it to its neighbours; `stage_x_m` and `stage_y_m` are the reading at that moment.
- A tile that matched nothing has quality 0 and keeps its expected place. The workflow then takes one bridging tile halfway back, so there can be more tiles than the grid asks for.
- To go back to something in a tile, start from that tile's stage reading and add the offset divided by `scale`.
- Large maps hold every image in memory. 2048 pixels and 100 tiles need about 1 GB.

## Verification
- `missed` should be 0, except over holes and bare areas.
- Neighbouring tiles should have a quality above 0.5.
- An object in the shared part of two tiles should get the same position from both.
