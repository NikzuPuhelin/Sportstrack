"""sportstrack: multi-camera 3D motion & equipment tracking (MVP skeleton).

Package layout mirrors the five pipeline stages in the MVP specification:

    ingest/       Stage 1  ingestion, temporal sync, dual-resolution preprocessing
    calibration/  Stage 2  intrinsic (calibrateCamera) + extrinsic (solvePnP) calibration
    detection/    Stage 3  Stream A (pose + tracker IDs), Stream B (equipment), Re-ID features
    fusion/       Stage 4  cross-camera association, global IDs, DLT triangulation
    filtering/    Stage 4  One-Euro (keypoints) and Kalman (equipment) filtering
    kinematics/   Stage 5  joint angles, velocities, player-to-equipment events
    export/       Stage 5  JSON / CSV serialisation
    viz/          Stage 5  2D debug overlays and the 3D viewport
    live/         Live capture from connected cameras: sync, overlay, recording, text log
    clip.py       Offline tracking of a video file (people + ball) into text / CSV / video
"""

__version__ = "0.14.0"
