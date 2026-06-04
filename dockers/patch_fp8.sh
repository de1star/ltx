cd /mnt/data04/144632/xinchi.huang@videorebirth.com/workspace/ltx

uv pip install \
  --python /workspace/.venv/bin/python \
  --index-url https://pypi.nvidia.com/ \
  --extra-index-url https://pypi.org/simple \
  'tensorrt-llm==1.0.0' \
  'onnx>=1.16.0,<1.20.0' \
  openmpi

uv pip install \
  --python /workspace/.venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu129 \
  --extra-index-url https://pypi.org/simple \
  'torch==2.7.1' \
  'torchaudio==2.7.1'