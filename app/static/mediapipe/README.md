# MediaPipe Holistic files (served by our own server)

These are the browser files of `@mediapipe/holistic@0.5.1675471629` and
`@mediapipe/drawing_utils@0.3.1675466124` from npm (Apache-2.0 licence, Google).
They are the SAME version the page used before from cdn.jsdelivr.net, so the
landmarks (and therefore the sign model's features) are unchanged.

We serve them ourselves because loading them from the CDN was very slow on
some connections. app/main.py tells the browser to keep them in its cache.

Only the files the page needs are here (modelComplexity 1 = pose_landmark_full).
