"""Tracking data for video-generating AI models, and replays made from it.

The tracker knows where every player's body and the ball are, frame by frame.  A video model that is asked for
"a replay of this play" knows nothing of that; it needs the tracking turned into what it takes as input:

* **control videos** - the skeleton in the OpenPose palette (pose-conditioned models), depth, layout boxes,
  ball and player trails (:mod:`.render`), seen from the source camera, a follow-camera crop or a virtual 3D
  camera (:mod:`.views`);
* **prompts** written from the data (:mod:`.captions`) and the **clip length, frame rate and size** each model
  wants (:mod:`.profiles`);
* all of it cut into clips and written as a **pack** with a manifest, or as a training dataset (:mod:`.pack`);
* a command-template **runner** that calls any generator once per clip, chains the clips and stitches the
  replay (:mod:`.runner`), and a **verifier** that checks a generated video against the tracking
  (:mod:`.verify`).

``sportstrack aivideo ...`` is the command line; ``docs/ai-replay.md`` explains how each family of video models
can use the pack.  Nothing here needs a GPU, a model or the internet.
"""

from .scene import ReplayScene, SceneError, clean_scene, load_scene

__all__ = ["ReplayScene", "SceneError", "clean_scene", "load_scene"]
