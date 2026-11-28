"""偽のDICOMでタグ抽出を確認する（実データは使わない）。"""

import csv

from pydicom.dataset import FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from rsna_aneurysm.dataio.dicom_tags import extract


def _write_fake_dicom(path, series_uid, study_uid, patient_id):
    from pydicom.dataset import FileDataset

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SeriesInstanceUID = series_uid
    ds.StudyInstanceUID = study_uid
    ds.PatientID = patient_id
    ds.save_as(path, enforce_file_format=True)


def test_extract_reads_ids_and_records_errors(tmp_path):
    root = tmp_path / "series"
    s1 = generate_uid()
    (root / s1).mkdir(parents=True)
    _write_fake_dicom(root / s1 / "a.dcm", s1, generate_uid(), "P1")
    (root / "broken").mkdir()
    (root / "broken" / "a.dcm").write_bytes(b"not a dicom")

    out = tmp_path / "tags.csv"
    n_err = extract(root, out)
    rows = {r["series_dir"]: r for r in csv.DictReader(out.open())}
    assert rows[s1]["SeriesInstanceUID"] == s1
    assert rows[s1]["PatientID"] == "P1"
    assert rows["broken"]["error"] != ""
    assert n_err == 1
