# Road-first restart (25 November 2026)

After the learned renderer was parked, the plan was restarted: make the road and the curb correct first, complete the road, then add the rest. This is the technical content of that plan. Only the first stage was ever started (a labelled baseline), none of the gates below were met.

| stage | build | gate on held-out Waymo drives, then the own drive |
|---|---|---|
| 1. observed road + curb | world-fixed tiled road height field, photographic texture, lane paint, sidewalk surface, learned curb boundary and step height | at least 95% of previously observed, still-visible road within 20 m kept through stop and start; road height MAE <= 0.10 m; median lane-edge error <= 3 px at 384 px width with marking recall >= 80%; curb F1 >= 0.80 within 0.25 m |
| 2. complete the road | predicted class, height, colour and uncertainty for occluded, side and rear texels; predicted texels never overwrite observed ones | on withheld regions later seen by a camera: road IoU >= 0.80, false road <= 5% |
| 3. static scene | separately budgeted splat bank for vegetation, poles and facades, depth-tested against the road | < 1% foreground leakage over road pixels |
| 4. actors + planned ribbon | appearance on learned actor slots; ribbon from the model's plan | residual vehicle pixels < 5% half a second after a parked car leaves |

Road layer: world-addressed tiles, a local window of about 40 x 24 m with at least 10 m behind the car, no eviction inside the window (so standing still cannot use up capacity). Geometry in 25 cm cells with the curb as a sub-cell boundary; appearance in a 5 cm RGB and paint atlas; observed and predicted texels stored separately.

Supervision (Waymo and BDD100K ground truth only): Huber on LiDAR returns labelled road, lane marker, sidewalk; curb boundary BCE plus boundary distance; cross-entropy and Dice against camera segmentation; masked L1 plus SSIM at withheld camera poses; completion by hiding whole regions and scoring only where another camera or a later frame shows the surface.

Data note: Waymo Perception v2.0.1 parquet has no map component; map features are in the v1.4.x TFRecords. Full shards hold no raw LiDAR points, so height and curb targets would be built from the raw LiDAR.
