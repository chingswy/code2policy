# code2policy

Small, readable robot policies. Each task fits in one Python file.

## [JEPA](jepa_policy.py)

Arrange four colored letters with two arms. The policy fits silhouettes to RGB images, checks the two possible heights against the wrist views, and chooses one pick and placement at a time. It can uncover a letter, pass it between arms via the table, and revisit a slot after a disturbance.

### Try it

Install `numpy` and `opencv-python-headless`. Run this from the repository directory. A synthetic blue J moves 30 pixels during a reach. The first call picks J with the left arm. The second returns `True`, telling the caller to stop and look again.

```python
import cv2
import numpy as np
from jepa_policy import plan, track

head = np.zeros((480, 640, 3), np.uint8)
wrist = np.zeros_like(head)
blue = (40, 100, 225)
cv2.line(head, (293, 218), (309, 218), blue, 6)
cv2.line(head, (302, 218), (302, 241), blue, 6)
cv2.ellipse(head, (293, 241), (9, 8), 0, 0, 180, blue, 6)
move = plan([head, wrist, wrist])
print(move)
print(track(np.roll(head, 30, axis=1), move))
```

### Control loop

- Call `plan([head, left, right], k)` at rest. Each image is a 480 × 640 × 3 RGB array of type `uint8`. Start with `k=0`. Letters follow the order `JEPA`, arms the order `left, right`, both indexed from zero.
- A move gives the selected `piece`, `arm`, `pick` and `target` in metres and radians. The height is relative to a flat letter. Before closing, call `track(head, move)` on fresh frames. Interrupt and replan if it returns true.
- After a successful `place`, set `k = max(k, move["k"] + 1)`. After `clear`, `pass` or `turn`, reobserve with the same progress. For `turn`, the target is the intended final pose and the controller needs an intermediate regrasp. For `look`, append a second head image taken with the arms out of the way. Stop on `done` or `error`.

The calibration, colors and letter dimensions are specific to this setup. Internally, a complex number stores planar coordinates in millimetres. `MOUNT` gives both arm bases (x, y), head height in metres, then tilt and pan in degrees. Severe occlusion and glare can defeat the fit.

This is the perception and planning layer. Execution, motion control and simulation are external.
