"""Validate one axial DICOM and return windowed pixels without header data."""
from io import BytesIO

import numpy as np
import pydicom


def read_axial(data):
    ct = pydicom.dcmread(BytesIO(data))
    if (ct.Modality != "CT" or int(getattr(ct,"NumberOfFrames",1)) != 1
        or "LOCALIZER" in getattr(ct,"ImageType",[]) or getattr(ct,"BurnedInAnnotation","")=="YES"
        or not (64 <= ct.Rows <= 2048 and 64 <= ct.Columns <= 2048)):
        raise ValueError("Expected one axial CT slice")
    body = str(getattr(ct, "BodyPartExamined", "")).upper().strip()
    if body and body not in {"CHEST", "THORAX", "LUNG", "LUNGS"}:
        raise ValueError("Expected chest CT")
    orientation = np.asarray(ct.ImageOrientationPatient,dtype=float).reshape(2,3)
    if not np.isfinite(orientation).all() or np.max(abs(orientation[:,2])) >= .15:
        raise ValueError("Expected axial orientation")
    if not np.allclose(orientation @ orientation.T,np.eye(2),atol=.01):
        raise ValueError("Invalid orientation")
    if not np.isfinite([float(ct.RescaleSlope),float(ct.RescaleIntercept)]).all() or not float(ct.RescaleSlope):
        raise ValueError("Missing CT rescale information")
    return window_ct(ct)


def window_ct(ct):
    if ct.Modality!="CT" or ct.PhotometricInterpretation!="MONOCHROME2" or ct.pixel_array.ndim!=2:
        raise ValueError("Expected one MONOCHROME2 CT slice")
    hu = ct.pixel_array.astype("float32")*float(ct.RescaleSlope)+float(ct.RescaleIntercept)
    return np.clip((hu+1350)*255/1500,0,255).astype("uint8")
