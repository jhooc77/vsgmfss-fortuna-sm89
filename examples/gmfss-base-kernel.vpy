from vsgmfss_fortuna.realtime.player import desktop_clip

# PotPlayer + VapourSynth 1080p GMFSS Base pure SM89 CUDA filter (Zero TensorRT, Zero Triton).
# Default: 2x (23.976 -> 47.952 fps)
desktop_clip(VpsFilterSource, profile="native-kernel").set_output()

# Optional multi-factor / arbitrary FPS examples (uncomment one line instead of the default above):
# desktop_clip(VpsFilterSource, profile="native-kernel", factor_num=3).set_output()            # 3x (71.928 fps)
# desktop_clip(VpsFilterSource, profile="native-kernel", factor_num=4).set_output()            # 4x (95.904 fps)
# desktop_clip(VpsFilterSource, profile="native-kernel", fps_num=60, fps_den=1).set_output()   # 60 fps rational
