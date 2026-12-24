// thesis/sup-visual: error-state dimension, for headers that do not include use-ikfom.hpp.
// 27 = his state (FAST-LIO2 + DVL bias + pressure bias). 33 adds the cloned camera-frame pose
// for the tight (reprojection) camera update; only in builds configured with -DUWFL_TIGHT=ON.
#pragma once
#ifdef UWFL_HAS_CLONE_STATE
#define UWFL_STATE_DOF 33
#else
#define UWFL_STATE_DOF 27
#endif
