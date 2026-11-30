from vsgmfss_fortuna.realtime.player import desktop_clip

# PotPlayer + VapourSynth 1080p 2x (23.976 -> 47.952 fps) GMFSS Base lossless real-time filter.
# Uses the hybrid SM89 CUDA + TensorRT IPluginV3 pipeline (`profile="native-kernel"`).
desktop_clip(VpsFilterSource, profile="native-kernel").set_output()
