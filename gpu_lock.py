
import threading

# Both MobileNetV2 and CLIP must use this same lock
# whenever they execute operations on the GPU.
GPU_INFERENCE_LOCK = threading.RLock()
