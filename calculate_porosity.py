"""공극률 전용 계산: 입자 위치와 반경으로 내부영역 내 구 합집합 부피 계산.

Batch: python calculate_porosity.py --data-root /path/to/261202_DEM_outputs
       --config porosity_config.json --output DEM_porosity_results.json
각 벽에서 2*d50 제외, 바닥=0, 상태별 상단=max(Z+r).
표면적 계산 및 이전 계산 결과 파일에 대한 의존성이 없습니다.

CSV X,Y,Z,r and API/CLI bounds are metres; internal geometry uses micrometres.
Sphere caps and full pair lenses are analytic. Multiple-face cuts and common
intersections of three or more balls use deterministic adaptive integration
of analytic circular-arc cross sections. Inclusion-exclusion includes every
nonempty intersection order. Dependencies: numpy, pandas, scipy.
"""
from __future__ import annotations
import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.integrate import IntegrationWarning, quad
from scipy.spatial import cKDTree

# 사용자 지정 d50, 단위 µm. gsd2p1은 원본 입자 파일이 제공되지 않았습니다.
D50_UM = dict(lotA=1.1, gsd1p2=1.1, lotC=1.16, gsd1p78=1.11,
              gsd2p1=1.14, lotB=1.24, gsd3p0=1.26)


def roi_bounds(length_um, top_um, d50_um):
    """여섯 벽에서 2*d50를 제외한 직육면체 경계. 반환 단위: µm."""
    values = np.asarray([length_um, top_um, d50_um], float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('Finite positive dimensions and d50 required.')
    margin = 2*d50_um
    bounds = np.array([[-length_um/2+margin, length_um/2-margin],
                       [-length_um/2+margin, length_um/2-margin],
                       [margin, top_um-margin]])
    if np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError('The wall margins leave no positive ROI.')
    return bounds


def calculate_porosity(positions, radii, d50_um, length_um,
                       abs_tol_um3=1e-10, rel_tol=1e-8):
    """원본 전체 입자에서 상태별 ROI 및 공극률 계산. 입력 좌표/반경: m."""
    c, r = validate_particles(positions, radii)
    if not len(r):
        raise ValueError('At least one particle is required to infer max(Z+r).')
    top_um = float(np.max(c[:, 2]+r)*1e6)
    bounds_um = roi_bounds(length_um, top_um, d50_um)
    result = calculate_total_volume(c, r, bounds_um*1e-6, abs_tol_um3, rel_tol)
    formula = (length_um-4*d50_um)**2*(top_um-4*d50_um)
    np.testing.assert_allclose(result['roi_volume_um3'], formula, rtol=1e-14)
    np.testing.assert_allclose((1-result['porosity'])*result['roi_volume_um3'],
                               result['solid_volume_um3'], rtol=1e-13, atol=1e-10)
    return dict(d50_um=float(d50_um), margin_each_wall_um=float(2*d50_um),
                L_um=float(length_um), top_um=top_um, bounds_um=bounds_um.tolist(), **result)


def validate_particles(positions, radii):
    """Validate finite coordinates, shapes and strictly positive radii."""
    c, r = np.asarray(positions, float), np.asarray(radii, float)
    if r.ndim != 1 or c.shape != (len(r), 3):
        raise ValueError("Expected positions (N,3) and radii (N,).")
    if not np.isfinite(c).all() or not np.isfinite(r).all() or np.any(r <= 0):
        raise ValueError("Coordinates must be finite and radii finite and positive.")
    return c, r


def load_particles(csv_path):
    frame = pd.read_csv(csv_path, usecols=["X", "Y", "Z", "r"],
                        dtype=np.float64, encoding="utf-8-sig")
    return validate_particles(frame[["X", "Y", "Z"]].to_numpy(), frame["r"].to_numpy())


def sphere_volume(radius):
    return (4.0/3.0)*np.pi*np.asarray(radius)**3


def cap_volume(radius, height):
    """V=pi*h^2*(3R-h)/3; caps may exceed a hemisphere."""
    r, h = np.broadcast_arrays(np.asarray(radius, float), np.asarray(height, float))
    if not np.isfinite(r).all() or not np.isfinite(h).all() or np.any(r <= 0) or np.any(h < 0) or np.any(h > 2*r):
        raise ValueError("Require finite R>0 and 0<=h<=2R.")
    v = np.pi*h*h*(3*r-h)/3
    return float(v) if v.ndim == 0 else v


def lens_volume(r1, r2, distance):
    """Full two-ball intersection: two caps, containment, or zero."""
    if min(r1, r2) <= 0 or distance < 0 or not np.isfinite([r1, r2, distance]).all():
        raise ValueError("Invalid radii or center distance.")
    if distance >= r1+r2:
        return 0.0
    if distance <= abs(r1-r2):
        return float(sphere_volume(min(r1, r2)))
    a = (distance**2+(r1-r2)*(r1+r2))/(2*distance)
    return cap_volume(r1, np.clip(r1-a, 0, 2*r1))+cap_volume(r2, np.clip(r2-distance+a, 0, 2*r2))


def pair_bounds(c1, r1, c2, r2):
    """Tight Cartesian bounds of the common lens."""
    vec = c2-c1
    d = float(np.linalg.norm(vec))
    if d >= r1+r2:
        return None
    if d <= abs(r1-r2):
        c, r = (c1, r1) if r1 <= r2 else (c2, r2)
        return c-r, c+r
    u = vec/d
    a = (d*d+(r1-r2)*(r1+r2))/(2*d)
    mid = c1+a*u
    rho = math.sqrt(max(0, (r1-a)*(r1+a)))
    extent = rho*np.sqrt(np.maximum(0, 1-u*u))
    low, high = mid-extent, mid+extent
    # An extreme is a sphere pole inside the other sphere, or a circle pole.
    for axis in range(3):
        for sign in (-1, 1):
            for own, r, other, rr in [(c1, r1, c2, r2), (c2, r2, c1, r1)]:
                p = own.copy()
                p[axis] += sign*r
                if np.dot(p-other, p-other) <= rr*rr:
                    if sign < 0:
                        low[axis] = min(low[axis], p[axis])
                    else:
                        high[axis] = max(high[axis], p[axis])
    return low, high


def disk_intersection_area(centers, radii, low, high):
    """Intersect disks and a rectangle using oriented arc/edge integrals."""
    disks = [(float(c[0]), float(c[1]), float(r)) for c, r in zip(centers, radii)]
    if not disks or any(r <= 0 for _, _, r in disks):
        return 0.0
    # Remove containing disks; retain only one copy of identical disks.
    disks = [v for i, v in enumerate(disks) if not any(
        i != j and math.hypot(v[0]-w[0], v[1]-w[1])+w[2] <= v[2]
        and (v[2] > w[2] or i > j) for j, w in enumerate(disks))]
    xmin, ymin = low
    xmax, ymax = high
    twopi, area, tol = 2*math.pi, 0.0, 2e-13
    for i, (x, y, r) in enumerate(disks):
        angles = [0.0, twopi]
        for j, (xx, yy, rr) in enumerate(disks):
            if i == j:
                continue
            dx, dy = xx-x, yy-y
            d = math.hypot(dx, dy)
            if d >= r+rr:
                return 0.0
            if d > abs(r-rr):
                base = math.atan2(dy, dx)
                half = math.acos(max(-1, min(1, (d*d+r*r-rr*rr)/(2*d*r))))
                angles.extend(((base-half) % twopi, (base+half) % twopi))
        for wall in (xmin, xmax):
            q = (wall-x)/r
            if -1 < q < 1:
                a = math.acos(q)
                angles.extend((a, twopi-a))
        for wall in (ymin, ymax):
            q = (wall-y)/r
            if -1 < q < 1:
                a = math.asin(q)
                angles.extend((a % twopi, (math.pi-a) % twopi))
        angles.sort()
        for a, b in zip(angles[:-1], angles[1:]):
            mid = (a+b)/2
            px, py = x+r*math.cos(mid), y+r*math.sin(mid)
            if not (xmin-tol <= px <= xmax+tol and ymin-tol <= py <= ymax+tol):
                continue
            if any((px-xx)**2+(py-yy)**2 > rr*rr+tol for j, (xx, yy, rr) in enumerate(disks) if i != j):
                continue
            area += (r*r*(b-a)+r*x*(math.sin(b)-math.sin(a))+r*y*(math.cos(a)-math.cos(b)))/2
    # Rectangle edges, oriented counterclockwise.
    for axis, fixed, start, end, sign in [
        (0, ymin, xmin, xmax, 1), (1, xmax, ymin, ymax, 1),
        (0, ymax, xmin, xmax, -1), (1, xmin, ymin, ymax, -1)]:
        left, right = start, end
        for x, y, r in disks:
            variable, constant = (x, y) if axis == 0 else (y, x)
            square = r*r-(fixed-constant)**2
            if square <= 0:
                left = right
                break
            h = math.sqrt(square)
            left, right = max(left, variable-h), min(right, variable+h)
        if right > left:
            area += sign*fixed*(right-left)*(-1 if axis == 0 else 1)/2
    return max(0.0, area)


def circle_plane_points(c1, r1, c2, r2, axis, value):
    """Two-sphere surface intersection with a Cartesian plane."""
    axes = [k for k in range(3) if k != axis]
    q1, q2 = r1*r1-(value-c1[axis])**2, r2*r2-(value-c2[axis])**2
    if min(q1, q2) <= 0:
        return []
    a, b = c1[axes], c2[axes]
    v = b-a
    d = float(np.linalg.norm(v))
    if d == 0 or d >= math.sqrt(q1)+math.sqrt(q2) or d <= abs(math.sqrt(q1)-math.sqrt(q2)):
        return []
    u = v/d
    along = (d*d+q1-q2)/(2*d)
    h = math.sqrt(max(0, q1-along*along))
    mid, perp = a+along*u, np.array([-u[1], u[0]])
    output = []
    for sign in (-1, 1):
        p = np.empty(3)
        p[axis], p[axes] = value, mid+sign*h*perp
        output.append(p)
    return output


def triple_surface_points(centers, radii):
    """Points on all three surfaces, if centers are not collinear."""
    a, b, c = centers
    vec = b-a
    d = float(np.linalg.norm(vec))
    if d == 0:
        return []
    ex = vec/d
    w = c-a
    i = float(w@ex)
    transverse = w-i*ex
    j = float(np.linalg.norm(transverse))
    if j < 1e-13:
        return []
    ey = transverse/j
    ez = np.cross(ex, ey)
    x = (radii[0]**2-radii[1]**2+d*d)/(2*d)
    y = (radii[0]**2-radii[2]**2+i*i+j*j-2*i*x)/(2*j)
    h2 = radii[0]**2-x*x-y*y
    if h2 < 0:
        return []
    base = a+x*ex+y*ey
    return [base+math.sqrt(h2)*ez, base-math.sqrt(h2)*ez]


def intersection_volume(centers, radii, low, high, abs_tol=1e-10, rel_tol=1e-8, slice_axis=2):
    """Ball/box common volume and quadrature error estimate, in um^3.

    Split at geometric topology changes to expose narrow intersections.
    """
    centers, radii = np.asarray(centers, float), np.asarray(radii, float)
    shift, scale = centers.mean(axis=0), float(radii.max())
    axes = [k for k in range(3) if k != slice_axis]+[slice_axis]
    centers = ((centers-shift)/scale)[:, axes]
    radii = radii/scale
    low, high = ((np.asarray(low)-shift)/scale)[axes], ((np.asarray(high)-shift)/scale)[axes]
    low = np.maximum(low, (centers-radii[:, None]).max(axis=0))
    high = np.minimum(high, (centers+radii[:, None]).min(axis=0))
    for i, j in combinations(range(len(radii)), 2):
        bb = pair_bounds(centers[i], radii[i], centers[j], radii[j])
        if bb is None:
            return 0.0, 0.0
        low, high = np.maximum(low, bb[0]), np.minimum(high, bb[1])
    if np.any(high <= low):
        return 0.0, 0.0
    points = [low[2], high[2]]
    for c, r in zip(centers, radii):
        points.append(c[2])
        for axis in (0, 1):
            for wall in (low[axis], high[axis]):
                remain = r*r-(wall-c[axis])**2
                if remain > 0:
                    h = math.sqrt(remain)
                    points.extend((c[2]-h, c[2]+h))
        for x in (low[0], high[0]):
            for y in (low[1], high[1]):
                remain = r*r-(x-c[0])**2-(y-c[1])**2
                if remain > 0:
                    h = math.sqrt(remain)
                    points.extend((c[2]-h, c[2]+h))
    for i, j in combinations(range(len(radii)), 2):
        for axis in (0, 1):
            for wall in (low[axis], high[axis]):
                points.extend(p[2] for p in circle_plane_points(centers[i], radii[i], centers[j], radii[j], axis, wall))
    for ids in combinations(range(len(radii)), 3):
        ix = list(ids)
        points.extend(p[2] for p in triple_surface_points(centers[ix], radii[ix]))
    raw_points = sorted(set(float(x) for x in points if low[2] <= x <= high[2]))
    # Symmetry can produce the same geometric breakpoint through several
    # formulas, with a few ULPs of roundoff. Merge those *breakpoints*, while
    # retaining the full integration interval, to avoid zero-width panels.
    merge_tol = 128*np.finfo(float).eps*max(1.0, abs(low[2]), abs(high[2]))
    points = [float(low[2])]
    for point in raw_points:
        if point-points[-1] > merge_tol and high[2]-point > merge_tol:
            points.append(point)
    points.append(float(high[2]))

    def area(z):
        square = radii*radii-(z-centers[:, 2])**2
        if np.any(square <= 0):
            return 0.0
        return disk_intersection_area(centers[:, :2], np.sqrt(square), low[:2], high[:2])

    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        value, error = quad(area, low[2], high[2], points=points[1:-1],
                            epsabs=abs_tol/scale**3, epsrel=rel_tol, limit=max(150, len(points)*12))
    return value*scale**3, error*scale**3


def clipped_sphere_volume(center, radius, low, high, abs_tol=1e-10, rel_tol=1e-8):
    """Subtract disjoint outside caps analytically; integrate edge cuts."""
    distances = np.column_stack((center-low, high-center)).ravel()
    if np.any(distances <= -radius):
        return 0.0, 0.0, False
    cuts = np.flatnonzero(distances < radius)
    caps_overlap = any(a//2 != b//2 and max(0.0, distances[a])**2+max(0.0, distances[b])**2 < radius**2
                       for a, b in combinations(cuts, 2))
    if caps_overlap:
        value, error = intersection_volume([center], [radius], low, high, abs_tol, rel_tol)
        return value, error, True
    value = sphere_volume(radius)-sum(cap_volume(radius, radius-distances[k]) for k in cuts)
    return max(0.0, float(value)), 0.0, False


def triple_common_mask(centers, radii, triples):
    """Test common centers and nearest points of pair surface circles."""
    triples = np.asarray(triples, int).reshape(-1, 3)
    keep = np.zeros(len(triples), bool)
    if not len(triples):
        return keep
    c, r = centers[triples], radii[triples]
    tol = 1e-12*np.maximum(1, r.max(axis=1)**2)
    for i in range(3):
        others = [j for j in range(3) if i != j]
        ds = np.sum((c[:, others]-c[:, i, None])**2, axis=2)
        keep |= np.all(ds <= r[:, others]**2+tol[:, None], axis=1)
    for i, j, k in [(0, 1, 2), (0, 2, 1), (1, 2, 0)]:
        vec = c[:, j]-c[:, i]
        d = np.linalg.norm(vec, axis=1)
        valid = (d > np.abs(r[:, i]-r[:, j])) & (d <= r[:, i]+r[:, j])
        safe = np.where(valid, d, 1)
        u = vec/safe[:, None]
        along = (d*d+(r[:, i]-r[:, j])*(r[:, i]+r[:, j]))/(2*safe)
        rho = np.sqrt(np.maximum(0, r[:, i]**2-along**2))
        w = c[:, k]-(c[:, i]+along[:, None]*u)
        axial = np.sum(w*u, axis=1)
        transverse = np.sqrt(np.maximum(0, np.sum(w*w, axis=1)-axial**2))
        keep |= valid & (axial**2+(transverse-rho)**2 <= r[:, k]**2+tol)
    return keep


def calculate_total_volume(positions, radii, bounds, abs_tol_um3=1e-10, rel_tol=1e-8, max_higher_terms=100000):
    """Union volume in ROI; inputs metres, results m^3 and um^3.

    All source spheres intersecting the box participate, including centers
    outside it. Integration tolerances apply per numerical intersection.
    """
    positions, radii = validate_particles(positions, radii)
    bounds = np.asarray(bounds, float)
    if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("bounds must be finite (3,2), with lower < upper.")
    if not np.isfinite([abs_tol_um3, rel_tol]).all() or min(abs_tol_um3, rel_tol) <= 0:
        raise ValueError("Integration tolerances must be positive and finite.")
    c, r = positions*1e6, radii*1e6
    low, high = bounds[:, 0]*1e6, bounds[:, 1]*1e6
    center_inside = np.all((c >= low) & (c <= high), axis=1)
    intersects = np.sum((c-np.clip(c, low, high))**2, axis=1) < r*r
    nominal = float(sphere_volume(r[center_inside]).sum())
    source_count = len(r)
    c, r = c[intersects], r[intersects]
    fully_inside = np.all((c-r[:, None] >= low) & (c+r[:, None] <= high), axis=1)
    single_values = sphere_volume(r[fully_inside]).tolist()
    error_sum, edge_spheres = 0.0, 0
    for center, radius in zip(c[~fully_inside], r[~fully_inside]):
        value, error, edge = clipped_sphere_volume(center, radius, low, high, abs_tol_um3, rel_tol)
        single_values.append(value)
        error_sum += error
        edge_spheres += edge
    singles = math.fsum(single_values)
    pairs = []
    if len(r):
        tree = cKDTree(c)
        neighborhoods = tree.query_ball_point(c, r+r.max(), workers=-1)
        for i, neighbors in enumerate(neighborhoods):
            js = np.asarray(neighbors, int)
            js = js[js > i]
            js = js[np.sum((c[js]-c[i])**2, axis=1) < (r[i]+r[js])**2]
            pairs.extend((i, int(j)) for j in js)
        del neighborhoods
    adjacency = [set() for _ in r]
    pair_values, clipped_pairs = np.zeros(len(pairs)), 0
    # Most lenses lie wholly inside the ROI. Evaluate their two-cap formula
    # in one array operation; use tight bounds and integration at the boundary.
    if pairs:
        pair_array = np.asarray(pairs, int)
        ii, jj = pair_array.T
        delta = c[jj]-c[ii]
        distance = np.linalg.norm(delta, axis=1)
        r1, r2 = r[ii], r[jj]
        contained = distance <= np.abs(r1-r2)
        safe = np.where(contained, 1, distance)
        a = (distance**2+(r1-r2)*(r1+r2))/(2*safe)
        h1, h2 = np.clip(r1-a, 0, 2*r1), np.clip(r2-distance+a, 0, 2*r2)
        full_lenses = np.where(contained, sphere_volume(np.minimum(r1, r2)),
                               cap_volume(r1, h1)+cap_volume(r2, h2))
        bb_low = np.maximum(c[ii]-r1[:, None], c[jj]-r2[:, None])
        bb_high = np.minimum(c[ii]+r1[:, None], c[jj]+r2[:, None])
        inside_lens = np.all((bb_low >= low) & (bb_high <= high), axis=1)
        outside_lens = np.any((bb_high <= low) | (bb_low >= high), axis=1)
        pair_values[inside_lens] = full_lenses[inside_lens]
        boundary_ids = np.flatnonzero(~inside_lens & ~outside_lens)
    else:
        boundary_ids = []
    for i, j in pairs:
        adjacency[i].add(j)
    for pair_id in boundary_ids:
        i, j = pairs[pair_id]
        bb = pair_bounds(c[i], r[i], c[j], r[j])
        if bb is None or np.any(bb[1] <= low) or np.any(bb[0] >= high):
            continue
        elif np.all(bb[0] >= low) and np.all(bb[1] <= high):
            pair_values[pair_id] = full_lenses[pair_id]
        else:
            value, error = intersection_volume(c[[i, j]], r[[i, j]], low, high, abs_tol_um3, rel_tol)
            pair_values[pair_id] = value
            error_sum += error
            clipped_pairs += 1
    pair_sum = math.fsum(pair_values)
    triples = [(i, j, k) for i, j in pairs for k in sorted(adjacency[i] & adjacency[j])]
    mask = triple_common_mask(c, r, triples)
    candidates = [tuple(t) for t, keep in zip(triples, mask) if keep]
    triple_candidates = len(candidates)
    higher_counts, higher_sums = {}, {}
    k, term_count = 3, 0
    while candidates:
        term_count += len(candidates)
        if term_count > max_higher_terms:
            raise RuntimeError("Too many common intersections for inclusion-exclusion; no result emitted.")
        accepted, values = set(), []
        for ids in candidates:
            ix = list(ids)
            value, error = intersection_volume(c[ix], r[ix], low, high, abs_tol_um3, rel_tol)
            error_sum += error
            if value > 0:
                accepted.add(ids)
                values.append(value)
        higher_counts[str(k)], higher_sums[str(k)] = len(accepted), math.fsum(values)
        # A common k+1-fold region requires all its k-fold subsets.
        candidates = []
        for ids in sorted(accepted):
            for j in sorted(set.intersection(*(adjacency[i] for i in ids))):
                extended = ids+(j,)
                if all(sub in accepted for sub in combinations(extended, k)):
                    candidates.append(extended)
        k += 1
    higher_net = math.fsum((1 if int(k) % 2 else -1)*v for k, v in higher_sums.items())
    total, roi = singles-pair_sum+higher_net, float(np.prod(high-low))
    if total < -max(1e-8, error_sum*5) or total > roi+max(1e-8, error_sum*5):
        raise ArithmeticError("Computed union violates ROI volume bounds.")
    return dict(source_particle_count=source_count, center_inside_particle_count=int(center_inside.sum()),
                intersecting_particle_count=len(r), outside_center_intersecting_count=int((intersects & ~center_inside).sum()),
                roi_volume_um3=roi, nominal_center_selected_volume_um3=nominal,
                clipped_sphere_sum_um3=singles, overlap_pair_count=len(pairs), pair_overlap_in_roi_um3=pair_sum,
                candidate_overlap_triangle_count=len(triples), common_triple_candidates=triple_candidates,
                higher_intersection_counts=higher_counts, higher_intersection_volumes_um3=higher_sums,
                higher_order_net_correction_um3=higher_net, numerical_edge_sphere_count=edge_spheres,
                numerical_boundary_lens_count=clipped_pairs, solid_volume_um3=total, solid_volume_m3=total*1e-18,
                solid_fraction=total/roi, porosity=1-total/roi, porosity_pct=(1-total/roi)*100,
                quadrature_abs_error_estimate_um3=error_sum)


def run_batch(data_root, config_path, output_path, runs=None, abs_tol=1e-10, rel_tol=1e-8):
    """원본 전체 CSV를 사용해 공극률만 계산하고 JSON/CSV로 저장."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    records = []
    for run in config["runs"]:
        if runs and run["run"] not in runs:
            continue
        if run['run'] not in D50_UM:
            raise ValueError('No user-specified d50 for run: '+run['run'])
        for s in run["states"]:
            path = Path(data_root)/s['source_file']
            if 'source_sha256' in s and hashlib.sha256(path.read_bytes()).hexdigest() != s['source_sha256']:
                raise ValueError('Original particle CSV SHA256 mismatch: '+str(path))
            positions, radii = load_particles(path)
            length_um = s.get('L_um', 30.0 if run['run'] == 'gsd3p0' else 20.0)
            result = calculate_porosity(positions, radii, D50_UM[run['run']], length_um, abs_tol, rel_tol)
            record = dict(run=run["run"], stage=s["stage"], target_MPa=s["target_MPa"], source_file=s["source_file"], **result)
            records.append(record)
            print(json.dumps({k: record[k] for k in ["run", "stage", "solid_volume_um3", "porosity_pct", "higher_intersection_counts"]}), flush=True)
    if not records:
        raise ValueError('No matching particle states in the configuration.')
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    flat = [{k: json.dumps(v) if isinstance(v, dict) else v for k, v in r.items()} for r in records]
    pd.DataFrame(flat).to_csv(output.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?")
    parser.add_argument("--bounds", type=json.loads,
                        help='JSON [[xmin,xmax],[ymin,ymax],[zmin,zmax]], metres')
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("DEM_porosity_results.json"))
    parser.add_argument("--runs", nargs="*")
    parser.add_argument("--abs-tol", type=float, default=1e-10, help="Per-integral tolerance, um^3")
    parser.add_argument("--rel-tol", type=float, default=1e-8)
    args = parser.parse_args()
    if args.config:
        if args.data_root is None:
            parser.error("--data-root must point to full original particle CSVs.")
        run_batch(args.data_root, args.config, args.output, args.runs, args.abs_tol, args.rel_tol)
    else:
        if args.csv_path is None or args.bounds is None:
            parser.error("Supply CSV and --bounds, or --config and --data-root.")
        c, r = load_particles(args.csv_path)
        print(json.dumps(calculate_total_volume(c, r, args.bounds, args.abs_tol, args.rel_tol), indent=2))


if __name__ == "__main__":
    main()
