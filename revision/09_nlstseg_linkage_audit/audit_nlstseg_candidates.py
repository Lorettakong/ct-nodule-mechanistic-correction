"""Screen NLSTt trajectories against public IDC lesion masks; report aggregate evidence."""
import os

from concurrent.futures import ThreadPoolExecutor
from email import policy
from email.parser import BytesParser
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import requests

ROOT = Path(os.environ.get('BSPC_SHARED', Path(__file__).resolve().parents[3]))
IDC = ("https://proxy.imaging.datacommons.cancer.gov/current/"
       "viewer-only-no-downloads-see-tinyurl-dot-com-slash-3j3d9jyp/dicomWeb")
META = ("https://raw.githubusercontent.com/ImagingDataCommons/idc-nlst-plus/main/TechnicalValidation/"
        "consistencyChecks/nlstseg_ts_lesion_matching_with_volume.csv")


def fetch(path, accept):
    response = requests.get(IDC + path, headers={"Accept": accept}, timeout=35)
    response.raise_for_status()
    return response


def geometry(xyz_orientation):
    i, j = np.asarray(xyz_orientation, dtype=float).reshape(2, 3)
    return i, j, np.cross(i, j)


def check_pair(row):
    ct_path = f"/studies/{row.StudyInstanceUID}/series/{row.seriesId}"
    seg_path = f"/studies/{row.StudyInstanceUID}/series/{row.NLSTSeg_SeriesInstanceUID}"
    with ThreadPoolExecutor(max_workers=2) as pool:
        ct_req = pool.submit(fetch, ct_path + "/metadata", "application/dicom+json")
        seg_req = pool.submit(fetch, seg_path + "/instances", "application/dicom+json")
    ct = ct_req.result().json()
    tag = lambda item, name: item[name]["Value"]
    instances = seg_req.result().json()
    if len(instances) != 1:
        raise ValueError("Expected one segmentation object")
    uid = tag(instances[0], "00080018")[0]
    binary = fetch(f"{seg_path}/instances/{uid}", "multipart/related; type=application/dicom")
    message = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + binary.headers["Content-Type"].encode() + b"\r\n\r\n" + binary.content
    )
    parts = list(message.iter_parts())
    image = pydicom.dcmread(BytesIO(parts[0].get_payload(decode=True) if parts else binary.content))
    if image.ReferencedSeriesSequence[0].SeriesInstanceUID != row.segmented_SeriesInstanceUID:
        raise ValueError("SEG source CT reference mismatch")
    frame_uid = ct[0].get("00200052", {}).get("Value", [""])[0]
    if not frame_uid or str(image.FrameOfReferenceUID) != frame_uid:
        raise ValueError("CT and SEG frame-of-reference mismatch")

    # Compare the redundant original voxel and physical coordinates on the
    # source CT grid. The original table does not specify its slice ordering.
    i, j, n = geometry(tag(ct[0], "00200037"))
    spacing = np.asarray(tag(ct[0], "00280030"), dtype=float)
    raw_positions = np.asarray([tag(frame, "00200032") for frame in ct], dtype=float)
    order = np.argsort(raw_positions @ n)
    positions = raw_positions[order]
    xyz = np.asarray([row.cx_world, row.cy_world, row.cz_world], dtype=float)
    voxel = np.asarray([row.cx_voxel, row.cy_voxel, row.cz_voxel], dtype=float)
    raw_idx = np.arange(len(positions))
    frame_projections = positions @ n
    slice_spacing = np.median(np.diff(frame_projections))
    closest = int(np.argmin(np.abs((positions - xyz) @ n)))
    in_iso_plane = (xyz - positions[closest]) @ np.stack((i, j)).T
    world_voxel_xy = in_iso_plane / spacing[::-1]
    world_idx = np.interp(xyz @ n, frame_projections, raw_idx)
    residual_xy = np.linalg.norm((world_voxel_xy - voxel[:2]) * spacing[::-1])
    residual_z = min(abs(world_idx - voxel[2]), abs(len(positions) - 1 - world_idx - voxel[2])) * slice_spacing

    pixels = image.pixel_array
    shared = image.SharedFunctionalGroupsSequence[0]
    orientation = geometry(shared.PlaneOrientationSequence[0].ImageOrientationPatient)
    seg_spacing = np.asarray(shared.PixelMeasuresSequence[0].PixelSpacing, dtype=float)
    i_seg, j_seg, n_seg = orientation
    if not np.allclose(n_seg, n, atol=0.001):
        raise ValueError("Oblique reconstruction requires additional spatial verification")
    referenced_spacing = getattr(shared.PixelMeasuresSequence[0], "SpacingBetweenSlices", None)
    same_series = row.seriesId == row.segmented_SeriesInstanceUID
    if not same_series and referenced_spacing is None:
        raise ValueError("SEG slice spacing unavailable for alternate reconstruction")
    mask_slice_spacing = abs(float(referenced_spacing)) if referenced_spacing is not None else slice_spacing
    best_distance = np.inf
    has_center = False
    same_slice_segment = set()
    for index, frame in enumerate(image.PerFrameFunctionalGroupsSequence):
        location = np.asarray(frame.PlanePositionSequence[0].ImagePositionPatient, dtype=float)
        delta = xyz - location
        z_dist = abs(delta @ n_seg)
        yx = np.asarray([delta @ j_seg, delta @ i_seg]) / seg_spacing
        nearest = np.rint(yx).astype(int)
        mask = pixels[index] if pixels.ndim == 3 else pixels
        if z_dist <= mask_slice_spacing / 2 + 0.05 and np.all((nearest >= 0) & (nearest < mask.shape)):
            if mask[tuple(nearest)]:
                has_center = True
                same_slice_segment.add(int(frame.SegmentIdentificationSequence[0].ReferencedSegmentNumber))
        coords = np.argwhere(mask > 0)
        if len(coords):
            distance = np.sqrt(np.min(np.sum(((coords-yx)*seg_spacing)**2, axis=1)) + z_dist**2)
            best_distance = min(distance, best_distance)
    return {
        "trajectory_id": row.nodId, "slice_spacing_mm": slice_spacing,
        "same_dicom_source_series": same_series,
        "coordinate_xy_error_mm": residual_xy, "coordinate_z_error_mm": residual_z,
        "center_in_mask": has_center, "number_of_mask_labels_at_center": len(same_slice_segment),
        "nearest_mask_voxel_mm": best_distance,
        "at_center_descriptions": "|".join(
            str(segment.SegmentedPropertyTypeCodeSequence[0].CodeMeaning)
            for segment in image.SegmentSequence if int(segment.SegmentNumber) in same_slice_segment
        ),
    }


def main():
    base = ROOT / "STMixer/data"
    seg = pd.read_csv(META, dtype=str)
    reg = pd.read_csv(base / "registration coordinates/data.csv", dtype=str)
    original = pd.read_csv(base / "original coordinates/dataset_part_2301.csv", dtype=str)
    cohort = pd.read_csv(ROOT / "bayesian-pinn-lung-tumor-growth/outputs_nlstt_validation/holdout_results_all_patients.csv")
    reg = reg[reg.nodId.isin(cohort.patient_id) & reg.pId.isin(seg.PatientID)]
    keys = ["pId", "seriesId", "nodId", "study_year", "id"]
    same_series = reg.merge(seg, left_on=["pId", "seriesId"], right_on=["PatientID", "segmented_SeriesInstanceUID"])
    same_series = same_series.drop_duplicates(["nodId", "NLSTSeg_SeriesInstanceUID"])
    study_rows = seg[seg.PatientID.isin(reg.pId)][["PatientID", "StudyInstanceUID"]].drop_duplicates()

    def series_for_study(row):
        url = f"/studies/{row.StudyInstanceUID}/series"
        return [(row.PatientID, row.StudyInstanceUID, s["0020000E"]["Value"][0])
                for s in fetch(url, "application/dicom+json").json()]

    with ThreadPoolExecutor(max_workers=5) as pool:
        study_series = [s for rows in pool.map(series_for_study, study_rows.itertuples(index=False)) for s in rows]
    study_series = pd.DataFrame(study_series, columns=["pId", "StudyInstanceUID", "seriesId"])
    same_study = reg.merge(study_series, on=["pId", "seriesId"])
    alternate = same_study[~same_study.nodId.isin(same_series.nodId)].merge(
        seg, left_on=["pId", "StudyInstanceUID"], right_on=["PatientID", "StudyInstanceUID"],
    )
    fields = keys + ["StudyInstanceUID", "NLSTSeg_SeriesInstanceUID", "segmented_SeriesInstanceUID"]
    exact = pd.concat([same_series[fields], alternate[fields]], ignore_index=True).drop_duplicates().merge(original, on=keys)
    print("Candidates/same source series/unregistered center available:",
          reg.nodId.nunique(), same_series.nodId.nunique(), exact.nodId.nunique(), flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [(row, pool.submit(check_pair, row)) for row in exact.itertuples(index=False)]
        for row, future in futures:
            try:
                results.append(future.result())
            except Exception as exc:
                results.append({"trajectory_id": row.nodId, "error": str(exc)})
    path = Path("work/nlstseg_spatial_audit.csv")
    pd.DataFrame(results).to_csv(path, index=False)
    print(pd.DataFrame(results).drop(columns=["trajectory_id"]).to_string(index=False))


if __name__ == "__main__":
    main()
