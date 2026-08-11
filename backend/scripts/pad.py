import paddle
import paddleocr

print("Paddle:", paddle.__version__)
print("PaddleOCR:", paddleocr.__version__)
print("Compiled with CUDA:", paddle.is_compiled_with_cuda())
print("GPU count:", paddle.device.cuda.device_count())
print("Current device:", paddle.device.get_device())

if not paddle.is_compiled_with_cuda():
    raise RuntimeError("Paddle chưa nhận GPU. Hãy kiểm tra runtime và cài lại từ runtime sạch.")

paddle.set_device("gpu:0")
paddle.utils.run_check()
