"""Central configuration for endoscopic reconstruction."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_ROOT = PROJECT_ROOT.parent / "0-data"

ESS_IO_PATH = DATA_ROOT / "ESS-IO"

OUTPUT_ROOT = PROJECT_ROOT / "outputs"

# Endoscopic field-of-view parameters (pixels)
FOV_CENTER = (980, 555)
FOV_RADIUS = 465
FOV_MARGIN = 60

ANATOMY_DIR = (Path(__file__).resolve().parent.parent/"0-data"/"ESS-IO"/"02_anatomy")

CT_DIR = (ANATOMY_DIR/"00_ct"/"R. Seq.2 L-Spine 0,20 Br84 Q3")

ANATOMY_POSE_DIR = ANATOMY_DIR / "01_anatomy_poses"

ENDOSCOPE_DIR = ANATOMY_DIR.parent / "01_endoscope"

ENDOSCOPE_POSE_DIR = (
    ENDOSCOPE_DIR / "02_endoscope_gt_poses"
)

ENDOSCOPE_CALIBRATION_DIR = (
    ENDOSCOPE_DIR / "01_endoscope_calibration"
)