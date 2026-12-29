from collections import namedtuple
import cv2
import numpy as np

MOUNT = (0, 0, 0, -.61, .9543, 60, 0)
Pose = namedtuple('Pose', 'xy yaw z loss part')  # mm, radians, mm
# Outer arcs (center, radius) and interior strokes, in letter order.
rims = [
    [(48+9j, 5), (48-33j, 5), (42-33j, 5), (-20+33j, 5), (-23+8j, 30)],
    [(48+33j, 5), (48-31j, 5), (-42-33j, 5), (-48-33j, 5), (-48+33j, 5)],
    [(48+33j, 5), (28-13j, 25), (17-13j, 25), (-48+27j, 5), (-48+33j, 5)],
    [(-48+33j, 5), (-48-33j, 5), (35+4.08j, 18), (35-4.08j, 18)]]
strokes = [
    [[45+7j, 45-31j], [45-14j, -23-14j, -39-8j, -45+8j, -39+24j, -21+30j]],
    [[45+30j, -45+30j], [45+30j, 45-29j], [30j, -21j], [-45+30j, -45-31j]],
    [[45+30j, -45+30j], [45+30j, 45-15j, 30-30j, 15-30j, -30j, 30j]],
    [[-45+30j, 42+14j, 42-14j, -45-30j], [-12+22j, -12-22j]]]
ink = [np.concatenate([np.linspace(a, b, int(np.ceil(abs(b-a)/3)), endpoint=False)
       for path in paths for a, b in zip(path, path[1:])]) for paths in strokes]
disk = np.arange(-45, 46, 3)[:, None] + 1j*np.arange(-45, 46, 3)
angles = np.arange(-360, 360) * (np.pi/360)
axes = np.exp(1j*np.arange(120)*np.pi/60)
directions = np.exp(1j*angles[:, None]) * axes.conj()

# Remove translation before comparing outlines at each candidate yaw.
def centered(profile):
    offset = 2 * (profile * axes).mean(axis=-1)
    return offset, profile - (offset[..., None] * axes.conj()).real
models = [centered(np.maximum.reduce([(p*directions).real + r for p, r in rim])) for rim in rims]

class View:
    def __init__(self, rgb, height, tilt, pan, origin=-166.49488-305j, fov=58):
        self.origin, self.d = origin, height*1000 + 9  # distance to mid-layer
        self.tilt, self.pan = np.exp(1j*np.radians([tilt, pan]))
        self.f = 240 / np.tan(np.radians(fov/2))
        r, g, b = rgb.transpose(2, 0, 1).astype(np.int16)
        self.paint = [(b-r > 38) & (b-g > 23), (g-r > 18) & (g-b > 18),
                      (r-g > 35) & (r-b > 35) & (20*(g-b) < 13*(r-g)),
                      (r-b > 38) & (g-b > 38) & (r-g >= -5) & (2*(r-g) < 3*(g-b))]
        self.weak = [(b-r > 8) & (b-g > 5), (g > r) & (g-b > 6), *self.paint[2:]]
        glare = (r > 210) & (r-b > 48) & (g-b > 22)
        self.hits = [*self.paint[:3], self.paint[3] | glare]
        for k in (0, 1):
            count = cv2.boxFilter(self.weak[k].astype('uint8'), -1, (3, 3), normalize=False)
            self.hits[k] = self.paint[k] | (count >= 3)

    def fit(self, k, levels=(0, 22)):
        mask = self.weak[k].astype('uint8')
        mask[[0, -1], :] = mask[:, [0, -1]] = 0
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        offsets, shapes = models[k]
        best = [None] * len(levels)
        area = stats[1:, cv2.CC_STAT_AREA]
        valid = (area >= round(740*(self.f/self.d)**2)) & (area <= 17496*(self.f/(self.d-33))**2)
        for i in 1 + np.flatnonzero(valid):
            x, y, w, h, _ = stats[i]
            v, u = np.where(labels[y:y+h, x:x+w] == i)
            u, v = u+x, v+y
            if not self.paint[k][v, u].any(): continue
            ray = (1 + 1j*(v-239.5)/self.f) * self.tilt
            if ray.imag.min() <= 0: continue
            points = (ray.real + 1j*(319.5-u)/self.f) * (self.d/ray.imag) * self.pan
            hull = cv2.convexHull(np.int32(np.c_[u, v]), returnPoints=False).ravel()
            profile = (points[hull, None] * axes.conj()).real.max(axis=0)
            for n, z in enumerate(levels):
                scale = 1 - z/self.d
                center, shape = centered(scale*profile - abs(profile)*11/self.d)
                errors = ((shapes-shape)**2).mean(axis=1)
                for j in np.argsort(errors, kind='stable'):
                    if errors[j] >= (best[n].loss if best[n] else 16): break
                    xy = center - offsets[j]
                    if k == 1:  # The E stem fills the gaps on the left.
                        local = (points*scale - xy) * np.exp(-1j*angles[j])
                        a, b = abs(local.real), abs(local.imag)
                        gap = (14 < a) & (a < 31) & (24 < b) & (b < 36)
                        if np.sign(local.imag[gap]).sum() <= 0: continue
                    best[n] = Pose(self.origin + xy, angles[j], z, errors[j], i)
                    break
        return best

    def project(self, p, samples):
        xy = (p.xy-self.origin + samples*np.exp(1j*p.yaw)) * self.pan.conjugate()
        ray = (xy.real + 1j*(self.d-11-p.z)) * self.tilt.conjugate()
        u, v = np.floor([320-xy.imag*self.f/ray.real, 240+ray.imag*self.f/ray.real])
        return np.where((u>=0) & (u<640) & (v>=0) & (v<480), v*640+u, -1).astype(int)

    def coverage(self, p, k, samples):
        ids = self.project(p, samples)
        return self.hits[k].flat[ids[ids >= 0]].sum() / len(samples)

    def covers(self, p, k, base):
        ids = np.unique(self.project(p._replace(z=0), disk[abs(disk)<=45]))
        ids = ids[(ids>=0) & (ids<640*479)]
        for j, q in enumerate(base):
            if j == k: continue
            if q and abs(q.xy-p.xy) < 75 and self.coverage(q, k, ink[j]) > .12: return True
            if not q:
                paint = self.paint[j].ravel()
                if (paint[ids] & paint[ids+1] & paint[ids+640]).sum() >= 8: return True
        return False

def locate(rgb, k, mount=MOUNT):
    return View(rgb, *mount[4:7]).fit(k, (0,))[0]

def observe(images, mount=MOUNT):
    head = View(images[0], *mount[4:7])
    wrists = [View(rgb, .26091, 77.13970429142047, 0, 288.49+1000*complex(*base), 80)
              for rgb, base in zip(images[1:3], (mount[:2], mount[2:4]))]
    base, high = zip(*(head.fit(k) for k in range(4)))
    visible = []
    for k, (p, top) in enumerate(zip(base, high)):
        isolated = p and all(q and abs(q.xy-p.xy) >= 110 for q in base if q is not p)
        if not isolated and top and head.coverage(top, k, ink[k]) >= .92:
            xy = head.origin + (top.xy-head.origin)*head.d/(head.d-22)
            low = p if p and p.part == top.part else top._replace(xy=xy, z=0)
            # Compare only strokes visible at both heights in each wrist.
            votes = np.zeros(2, int)
            count = 0
            for cam in wrists:
                ids = np.array([cam.project(q, ink[k]) for q in (low, top)])
                both = ids[:, (ids >= 0).all(axis=0)]
                votes += cam.paint[k].ravel()[both].sum(axis=1)
                count += both.shape[1]
            missed, delta = count - max(votes), votes[1] - votes[0]
            clear = count >= 10 and missed <= count*.2 and abs(delta) >= max(4, missed)
            plausible = not clear or not p or top.loss < p.loss
            if (clear and delta > 0) or (plausible and head.covers(top, k, base)): p = top
        if not p or (not p.z and head.coverage(p, k, ink[k]) < .92):
            p = None
            for cam in wrists:
                q = min(filter(None, cam.fit(k)), key=lambda q: q.loss, default=None)
                if q and q.loss < (p.loss if p else 4) and cam.coverage(q, k, ink[k]) >= .95:
                    if not q.z or cam.covers(q, k, base): p = q
        visible.append(p)
    tops = [p.xy for p in visible if p and p.z]
    return [None if p and not p.z and any(abs(p.xy-t)<75 for t in tops) else p for p in visible]

def pose(xy, yaw=0, z=0):
    return dict(x=float(xy.real/1000), y=float(xy.imag/1000), yaw=float(yaw), z=z/1000)

def plan(images, k=0, mount=MOUNT):
    """Choose one move from head and wrist RGB images. k counts completed slots."""
    pieces = observe(images, mount)
    looked = len(images) > 3 and images[3] is not None
    if looked:
        extra = observe([images[3], *images[1:3]], mount)
        pieces = [p or q for p, q in zip(pieces, extra)]
    slots = [265-120j, 265-244j, 265-366j, 265-490j]
    # An earlier slot may have been disturbed during a later move.
    k = next((i for i, p in enumerate(pieces[:k]) if not p or p.z
              or abs(p.xy - slots[i]) > 12 or abs(p.yaw) > .17), k)
    if k == 4: return dict(done=True)
    goal, source = slots[k], pieces[k]
    visible = [(i, p) for i, p in enumerate(pieces) if p]
    top = [(i, p) for i, p in visible if p.z and (not source or abs(p.xy - goal) < 115
           or (i != k and abs(p.xy - source.xy) < 115))]
    if not source and not top:
        return dict(error="missing", goal=pose(goal)) if looked else dict(action="look")
    blockers = top or [(i, p) for i, p in visible if i > k and abs(p.xy - goal) < 110]
    i, p = blockers[0] if blockers else (k, source)
    bases = [1000 * complex(*mount[j:j + 2]) for j in (0, 2)]

    def reach(a, xy):
        return abs(xy - bases[a]) if xy.real >= bases[a].real + 150 else float("inf")
    def move(a, action, target):
        return dict(k=k, piece=i, arm=a, action=action,
                    pick=pose(p.xy, p.yaw, p.z), target=pose(target))
    arm = min(range(2), key=lambda a: max(reach(a, p.xy), reach(a, goal)))
    # Clear an occupied slot or pass the letter through a shared point.
    if blockers or reach(arm, goal) > 510:
        mid = sum(bases).imag / 2
        columns = (390, 265, 325, 210) if blockers else (300, 370, 265, 390)
        occupied = [q.xy for j, q in visible if j != i or p.z] + ([goal] if blockers else [])
        spots = [complex(x, mid + dy) for x in columns for dy in (0, 55, -55)]
        if blockers:
            spots += [complex(x, s.imag) for x in (405, 460) for s in slots] + slots[k + 1:]
        for spot in spots:
            if not -560 <= spot.imag <= -50 or any(abs(spot-q) <= 115 for q in occupied): continue
            for a in sorted(range(2), key=lambda a: reach(a, p.xy)):
                if reach(a, p.xy) > 580 or reach(a, spot) > 510: continue
                if blockers or max(reach(1-a, spot), reach(1-a, goal)) <= 510:
                    return move(a, "clear" if blockers else "pass", spot)
    if blockers or max(reach(arm, p.xy), reach(arm, goal)) > 580:
        return dict(error="blocked" if blockers else "outside", goal=pose(goal))

    # Opposite wrist limits require a second grasp.
    def side(xy, yaw=0):
        d = (xy - bases[arm]) * np.exp(-1j * yaw)
        stroke = (d + 10 - 14j, 1j * d + 5, 1j * d + 5, 1j * (d - 12))[k]
        return stroke.real if abs(stroke.real) > -np.cos(2.04) * abs(stroke) else 0
    return move(arm, "turn" if side(p.xy, p.yaw) * side(goal) < 0 else "place", goal)

def track(rgb, decision, mount=MOUNT):
    """Interrupt a reach only when the selected letter visibly moves over 35 mm."""
    pick = decision.get("pick")
    seen = pick and locate(rgb, decision["piece"], mount)
    return bool(seen and abs(seen.xy - 1000 * complex(pick["x"], pick["y"])) > 35)
