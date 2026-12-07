"""Shared label constants and the batch dictionary every Hydra data source produces (BDD100K humans = stage 1,
pseudo_label.py shards = stage 2). No torch import here.

Coordinates: the student sees the WHOLE frame squashed to S x S (fcw_student.decode_rgb), so every normalised
coordinate (0..1 over the full frame) is also normalised over the student picture. Dense targets are stored at LABEL_RES
x LABEL_RES (a square squash of the full frame) and resized by the loss to whatever resolution a head outputs.

Batch dict (B = batch; "frame" = the LAST frame of the 16-frame clip, the one the per-frame heads read):
  video          float  B x 3 x 16 x S x S   (ImageNet-normalised; made by the loader, not stored in shards)
  risk           float  B                     existing collision label (0/1) or nan when this source has none
  has_risk       bool   B
  det_boxes      list of float [N_i, 4]       xyxy in 0..1 of the frame
  det_cls        list of long  [N_i]          0..9 = BDD100K ids 1..10 minus 1 (see DET_CLASSES)
  det_tl         list of long  [N_i]          traffic-light colour 0 none,1 red,2 green,3 yellow (-1 unknown)
  det_loom       list of float [N_i]          looming = d ln(box height)/dt in 1/s from the box's own track (+ = approaching,
                                              1/TTC for a head-on object); nan when unknown. Stage 2 can also write -vz/z.
  det_class_valid bool  B x 10                which of the 10 classes this source labels (MOT: first 8 only)
  has_det        bool   B                     the frame carries detection labels (keyframe rule below)
  lane           float  B x LABEL_RES x LABEL_RES   soft fraction of lane-marking pixels per cell (0..1)
  has_lane       bool   B
  drivable       long   B x R x R             0 direct, 1 alternative, 2 background, 255 ignore
  has_drivable   bool   B
  depth          float  B x R x R             metres (stage 2 only), 0 where invalid;  has_depth bool B
  corridor       float  B x R x R             ego-corridor mask (stage 2);               has_corridor bool B
  entry_cls      long   B                     0 none, 1 enters in (0,1] s, 2 (1,2], 3 (2,3], -1 ignore
  tags           long   B x 3                 weather, scene, timeofday indices (TAG_*), -1 unknown
KEYFRAME RULE: BDD100K labels one frame per clip (det/lane/drivable: the 10th-second frame of a 40 s video; MOT: every
frame at 5 fps). A clip is built so that its LAST frame is the labelled frame; every head whose label is absent gets
has_* = False and contributes no loss for that sample (mask, never zeros).
"""

LABEL_RES = 64
DET_CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle", "traffic light", "traffic sign"]
ROAD_CLASSES = list(range(8))              # the 8 road users (MOT/MOTS classes); 8 = light, 9 = sign
TL_COLOURS = {"none": 0, "red": 1, "green": 2, "green_": 2, "yellow": 3}
TAG_WEATHER = ["clear", "overcast", "partly cloudy", "rainy", "snowy", "foggy", "undefined"]
TAG_SCENE = ["city street", "residential", "highway", "tunnel", "parking lot", "gas stations", "undefined"]
TAG_TIME = ["daytime", "night", "dawn/dusk", "undefined"]
ENTRY_BINS_S = (1.0, 2.0, 3.0)             # corridor entry within (0,1], (1,2], (2,3] s
STUDENT_FPS, CLIP_FRAMES = 8, 16
