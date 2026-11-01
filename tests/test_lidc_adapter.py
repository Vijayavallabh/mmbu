"""LIDC-IDRI adapter helpers on synthetic XML, synthetic reader marks and a tiny synthetic DICOM series."""
import struct
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError
from data_engine.adapters.custom import lidc_idri as m

NS = "http://www.nih.gov"
SHAPE = (32, 32)


def _roi(sop, z, pts, inclusion=True):
    edges = "".join(f"<edgeMap><xCoord>{x}</xCoord><yCoord>{y}</yCoord></edgeMap>" for x, y in pts)
    return (f"<roi><imageZposition>{z}</imageZposition><imageSOP_UID>{sop}</imageSOP_UID>"
            f"<inclusion>{'TRUE' if inclusion else 'FALSE'}</inclusion>{edges}</roi>")


def _square(x0, y0, x1, y1):
    """Closed 8-connected chain around the rectangle [x0, x1] x [y0, y1] (edgeMap order, first point repeated)."""
    top = [(x, y0) for x in range(x0, x1 + 1)]
    right = [(x1, y) for y in range(y0 + 1, y1 + 1)]
    bottom = [(x, y1) for x in range(x1 - 1, x0 - 1, -1)]
    left = [(x0, y) for y in range(y1 - 1, y0 - 1, -1)]
    return top + right + bottom + left


def _nodule(nid, rois, malignancy=None):
    chars = f"<characteristics><malignancy>{malignancy}</malignancy></characteristics>" if malignancy else ""
    return f"<unblindedReadNodule><noduleID>{nid}</noduleID>{chars}{''.join(rois)}</unblindedReadNodule>"


def _xml(series, sessions):
    body = "".join(f"<readingSession><servicingRadiologistID>r{k}</servicingRadiologistID>{s}</readingSession>"
                   for k, s in enumerate(sessions))
    return (f'<?xml version="1.0" encoding="UTF-8"?><LidcReadMessage xmlns="{NS}"><ResponseHeader>'
            f"<TaskDescription>Second unblinded read</TaskDescription><SeriesInstanceUid>{series}</SeriesInstanceUid>"
            f"</ResponseHeader>{body}</LidcReadMessage>")


def _non_nodule(sop, z, x, y):
    return (f"<nonNodule><nonNoduleID>nn</nonNoduleID><imageZposition>{z}</imageZposition><imageSOP_UID>{sop}"
            f"</imageSOP_UID><locus><xCoord>{x}</xCoord><yCoord>{y}</yCoord></locus></nonNodule>")


def test_parse_read_message_categories(tmp_path):
    p = tmp_path / "001.xml"
    big = _nodule("N1", [_roi("s1", -10.0, _square(4, 4, 9, 9)), _roi("s1", -10.0, _square(6, 6, 7, 7), False)], 4)
    small = _nodule("N2", [_roi("s2", -12.5, [(20, 20)])])
    p.write_text(_xml("1.2.3", [big + small + _non_nodule("s2", -12.5, 3, 5)]))
    out = m.parse_read_message(p)
    assert out["series"] == "1.2.3" and len(out["sessions"]) == 1
    nods = out["sessions"][0]["nodules"]
    assert [m.is_outlined(n) for n in nods] == [True, False]
    assert nods[0]["characteristics"] == {"malignancy": 4}
    assert [r["inclusion"] for r in nods[0]["rois"]] == [True, False]
    assert nods[0]["rois"][0]["z"] == -10.0 and nods[0]["rois"][0]["points"][0] == (4, 4)
    assert out["sessions"][0]["non_nodules"][0]["point"] == (3, 5)
    assert m.xml_header(p) == ("LidcReadMessage", "1.2.3")
    cxr = tmp_path / "cxr.xml"
    cxr.write_text('<IdriReadMessage xmlns="http://www.nih.gov/idri"><ResponseHeader><CTSeriesInstanceUid>1.2.3'
                   "</CTSeriesInstanceUid></ResponseHeader></IdriReadMessage>")
    assert m.xml_header(cxr) == ("IdriReadMessage", None)
    with pytest.raises(AdapterError):
        m.parse_read_message(cxr)


def test_select_xml_dedups_applies_corrections_and_drops_conflicts(tmp_path):
    (tmp_path / "x").mkdir()
    sess = _nodule("N1", [_roi("s1", 0, _square(2, 2, 6, 6))])
    files = {"x/a1.xml": _xml("A", [sess]), "x/a2.xml": _xml("A", [sess]),                      # identical duplicate
             "x/b.xml": _xml("B", [sess, sess]), "fix_b.xml": _xml("B", [sess]),                # correction pair
             "x/c1.xml": _xml("C", [sess]), "x/c2.xml": _xml("C", [sess, sess]),                # conflicting duplicate
             "x/cxr.xml": '<IdriReadMessage xmlns="http://www.nih.gov/idri"><ResponseHeader/></IdriReadMessage>'}
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    stats = Counter()
    chosen = m.select_xml(tmp_path, [tmp_path / n for n in files], {"fix_b.xml": "x/b.xml"}, stats)
    assert chosen == {"A": tmp_path / "x/a1.xml", "B": tmp_path / "fix_b.xml"}
    assert stats["xml_identical_duplicates_ignored"] == 1 and stats["xml_corrections_applied"] == 1
    assert stats["skip:series_with_conflicting_xml"] == 1 and stats["xml_skipped:IdriReadMessage"] == 1
    with pytest.raises(AdapterError):                     # a correction must pair with the file it supersedes
        m.select_xml(tmp_path, [tmp_path / "fix_b.xml", tmp_path / "x/a1.xml"], {"fix_b.xml": "x/a1.xml"}, Counter())


def test_contour_pixels_and_holes():
    w = SHAPE[1]
    area, chain = m.contour_pixels(_square(4, 4, 9, 9), SHAPE)
    assert area.size == 36 and chain.size == 20                  # 6 x 6 block including its 20 boundary pixels
    nodule = {"id": "N", "characteristics": {"malignancy": 3},
              "rois": [{"sop": "a", "z": 0.0, "inclusion": True, "points": _square(4, 4, 9, 9)},
                       {"sop": "a", "z": 0.0, "inclusion": False, "points": _square(5, 5, 8, 8)},
                       {"sop": "a", "z": 0.0, "inclusion": True, "points": [(20, 20)]}]}
    where = {id(r): 0 for r in nodule["rois"]}
    st = Counter()
    mk = m.build_mark(0, nodule, where, SHAPE, include_chain=False, stats=st)
    # interior 4 x 4 (x, y in 5..8) minus the hole interior 2 x 2 (6..7): the hole's own chain stays nodule
    expect = {y * w + x for y in range(5, 9) for x in range(5, 9)} - {y * w + x for y in (6, 7) for x in (6, 7)}
    assert set(mk.mask[0].tolist()) == expect
    assert set(mk.outline[0].tolist()) == {y * w + x for y in range(4, 10) for x in range(4, 10)}
    assert mk.malignancy == 3 and st["single_point_rois_of_outlined_nodules_ignored"] == 1
    inc = m.build_mark(0, {**nodule, "rois": nodule["rois"][:1]}, where, SHAPE, include_chain=True, stats=Counter())
    assert inc.mask[0].size == 36


def test_locate_sessions_by_sop_then_z_and_drops_other_scans():
    slices = [{"sop": f"s{i}", "z": -10.0 - 2.5 * i} for i in range(4)]
    roi = lambda sop, z: {"sop": sop, "z": z, "inclusion": True, "points": [(1, 1), (2, 2)]}     # noqa: E731
    own = {"nodules": [{"rois": [roi("s1", -12.5), roi("stale", -15.0)]}], "non_nodules": []}
    stale = {"nodules": [{"rois": [roi("x1", -10.0), roi("x2", -17.5)]}], "non_nodules": []}
    other = {"nodules": [{"rois": [roi("y1", -10.0), roi("y2", -40.0)]}], "non_nodules": []}
    empty = {"nodules": [], "non_nodules": []}
    st = Counter()
    out = m.locate_sessions([own, stale, other, empty], slices, 0.05, st)
    assert [out[0][id(r)] for r in own["nodules"][0]["rois"]] == [1, 2]
    assert [out[1][id(r)] for r in stale["nodules"][0]["rois"]] == [0, 3]
    assert out[2] is None and out[3] == {}
    assert st["marks_placed_by_z"] == 3 and st["sessions_placed_by_z:no_sop_uid_in_series"] == 1
    assert st["sessions_dropped:read_of_another_scan"] == 1


def _mark(reader, x0, y0, side, slices, rating=None, nid="n"):
    w = SHAPE[1]
    ids = np.array(sorted(y * w + x for y in range(y0, y0 + side) for x in range(x0, x0 + side)), np.int64)
    return m.Mark(reader, nid, rating, {z: ids for z in slices}, {z: ids for z in slices})


Z_MM = np.arange(8) * 1.0


def test_cluster_marks_one_mark_per_reader_and_separate_nodules():
    marks = [_mark(0, 4, 4, 6, [2, 3]), _mark(1, 5, 4, 6, [2, 3]), _mark(2, 4, 5, 6, [2, 3, 4]),   # nodule A
             _mark(2, 4, 4, 6, [2, 3]),                                                         # reader 2 again
             _mark(0, 22, 22, 5, [5, 6]), _mark(3, 22, 23, 5, [5, 6]),                          # nodule B
             _mark(1, 22, 4, 4, [1])]                                                           # single reader
    clusters = m.cluster_marks(marks, SHAPE, (0.7, 0.7), Z_MM, 0.1, 1.0)
    assert sorted(map(tuple, clusters)) == [(0, 1, 2), (3,), (4, 5), (6,)] or \
        sorted(map(tuple, clusters)) == [(0, 1, 3), (2,), (4, 5), (6,)]
    for c in clusters:
        assert len({marks[k].reader for k in c}) == len(c)


def test_cluster_marks_complete_linkage_blocks_chains():
    # r0 and r2 are far apart but both overlap r1: single linkage would chain all three into one nodule
    marks = [_mark(0, 2, 10, 6, [3]), _mark(1, 6, 10, 6, [3]), _mark(2, 10, 10, 6, [3])]
    clusters = m.cluster_marks(marks, SHAPE, (0.7, 0.7), Z_MM, 0.1, 0.0)
    assert len(clusters) == 2 and sorted(len(c) for c in clusters) == [1, 2]


def test_consensus_mask_agreement_levels():
    w = SHAPE[1]
    a, b = _mark(0, 4, 4, 4, [1]), _mark(1, 6, 4, 4, [1])
    two = m.consensus_mask([a, b], 2, 0.5)                       # 2 readers: intersection
    assert set(two[1].tolist()) == {y * w + x for y in range(4, 8) for x in (6, 7)}
    c = _mark(2, 8, 4, 4, [1, 2])
    three = m.consensus_mask([a, b, c], 2, 0.5)                  # 3 readers: >= 2 of them
    assert set(three[1].tolist()) == {y * w + x for y in range(4, 8) for x in (6, 7, 8, 9)} and 2 not in three
    union = m.consensus_mask([a, b], 1, 0.5)                     # mask_min_readers 1 + 50%: union
    assert union[1].size == 24


def test_sample_slices_and_median_rating():
    assert m.sample_slices(list(range(10, 20)), 5) == [11, 13, 15, 17, 19]
    assert m.sample_slices([4, 5, 6], 5) == [4, 5, 6]
    assert m.median_rating([3, 3], 2) == (3, "ok")
    assert m.median_rating([3, 4], 2) == (None, "ambiguous_median")
    assert m.median_rating([2, 3, 5], 2) == (3, "ok")
    assert m.median_rating([5, 3, 4, 4], 2) == (4, "ok")
    assert m.median_rating([1, 2, 3, 4], 2) == (None, "ambiguous_median")
    assert m.median_rating([None, 4], 2) == (None, "too_few_ratings")
    assert m.median_rating([0, 6, 3, 3], 2) == (3, "ok")         # out-of-range ratings are ignored


def test_biff_helpers():
    assert m.rk_value((3 << 2) | 2) == 3.0
    assert m.rk_value((1234 << 2) | 3) == pytest.approx(12.34)
    hi = struct.unpack("<Q", struct.pack("<d", 1.5))[0] >> 32
    assert m.rk_value(hi) == 1.5
    assert m._Segments([b"ab", b"\x00cd"]).chars(4, 0) == "abcd"                 # continued, still 8-bit
    assert m._Segments([b"ab", b"\x01c\x00d\x00"]).chars(4, 0) == "abcd"         # continued as UTF-16
    head = ("Nodule 1\nDiagnosis at the Nodule Level \n0=Unknown\n1=benign or non-malignant disease\n"
            "2= malignant, primary lung cancer\n3 = malignant metastatic)\n")
    assert m.legend(head) == {"0": "Unknown", "1": "benign or non-malignant disease",
                              "2": "malignant, primary lung cancer", "3": "malignant metastatic"}


def _write_series(d, iop, n=6):
    """n 32x32 CT slices (z = -20 - 2.5 i) with a 6x6 block of +40 HU in lung (-800 HU) on slices 2-3."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian
    d.mkdir(parents=True)
    sops = []
    for i in range(n):
        sop = f"1.2.826.0.1.3680043.8.498.{i + 1}"
        sops.append(sop)
        hu = np.full(SHAPE, -800, np.int16)
        if i in (2, 3):
            hu[10:16, 4:10] = 40
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = CTImageStorage, sop
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset()
        ds.file_meta = meta
        ds.SOPClassUID, ds.SOPInstanceUID, ds.Modality = CTImageStorage, sop, "CT"
        ds.ImagePositionPatient, ds.ImageOrientationPatient = [0, 0, -20 - 2.5 * i], iop
        ds.PixelSpacing, ds.Rows, ds.Columns, ds.InstanceNumber = [0.7, 0.7], SHAPE[0], SHAPE[1], i + 1
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        ds.PixelData = (hu + 1024).astype(np.int16).tobytes()
        ds.save_as(d / f"{i + 1:08d}.dcm", enforce_file_format=True)
    return sops


PARAMS = {"min_readers": 2, "link_min_iou": 0.1, "link_dist_factor": 1.0, "mask_min_readers": 2, "mask_agreement": 0.5,
          "contour_pixels": "exclude", "z_tol_mm": 0.05, "min_area_px": 9, "max_slices_per_nodule": 5,
          "ct_windows": [[-600.0, 1500.0]], "ct_windows_mediastinal": [], "mediastinal_prob": 0.0,
          "mediastinal_min_hu": -50.0, "seed_key": "lidc_idri"}


@pytest.mark.parametrize("prone", [False, True])
def test_process_series_end_to_end(tmp_path, prone):
    iop = [-1, 0, 0, 0, -1, 0] if prone else [1, 0, 0, 0, 1, 0]
    sdir = tmp_path / "raw" / "LIDC-IDRI-0001" / "1.2.3"
    sops = _write_series(sdir, iop)
    chain = _square(3, 9, 10, 16)                                  # just outside the 6x6 block (x 4-9, y 10-15)
    r = lambda i: _roi(sops[i], -20 - 2.5 * i, chain)              # noqa: E731
    lone = _nodule("L", [_roi(sops[4], -30.0, _square(20, 20, 26, 26))], 5)     # one reader only: not consensus
    sessions = [_nodule("A", [r(2), r(3)], 4), _nodule("B", [r(2), r(3)], 4) + lone, _nodule("C", [r(3)], 2), ""]
    xml = tmp_path / "001.xml"
    xml.write_text(_xml("1.2.3", sessions))
    job = {"patient": "LIDC-IDRI-0001", "series": "1.2.3", "series_dir": str(sdir), "xml": str(xml),
           "params": PARAMS, "out_dir": str(tmp_path / "slices"), "mask_dir": str(tmp_path / "masks")}
    res, st = m.process_series(job)
    assert st["consensus_nodules"] == 1 and st["clusters_with_readers:3"] == 1 and st["clusters_with_readers:1"] == 1
    (nod,) = res["nodules"]
    assert nod["readers"] == 3 and sorted(nod["ratings"]) == [2, 4, 4] and nod["picks"] == [2, 3]
    assert m.median_rating(nod["ratings"], 2) == (4, "ok")
    x0 = 32 - 10 if prone else 4                                     # the block x 4-9 / y 10-15, rotated when prone
    y0 = 32 - 16 if prone else 10
    for z in (2, 3):
        sl = res["slices"][z]
        assert sl["complete"] and sl["boxes"] == {"n01": [float(x0), float(y0), 6.0, 6.0]}
        img = np.asarray(Image.open(sl["image"]))
        lm = np.asarray(Image.open(sl["mask"]))
        assert img.shape == SHAPE and lm.sum() == 36
        assert img[y0:y0 + 6, x0:x0 + 6].min() > img[0, 0]          # the dense block is where the label is
        assert ("_rot180" in sl["image"]) == prone
    assert st["unused:non-nodule > or =3 mm (point-only marks)"] == 0 and st["series_readers:4"] == 1
