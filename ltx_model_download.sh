# 检查是否存在huggingface-cli
if ! command -v huggingface-cli &> /dev/null; then
    # 安装huggingface-cli
    pip install -U "huggingface_hub[cli]"
fi

# 下载ltx-2.3 base model
huggingface-cli download Lightricks/LTX-2.3 --repo-type model --local-dir ./ltx_deps/ltx_models

# 下载gemma-3-12b-it-qat-q4_0-unquantized
huggingface-cli download google/gemma-3-12b-it-qat-q4_0-unquantized --repo-type model --local-dir ./ltx_deps/gemma-3-12b-it-qat-q4_0-unquantized

# 下载ltx-2.3 fp8 base model
huggingface-cli download Lightricks/LTX-2.3-fp8 --repo-type model --local-dir ./ltx_deps/ltx_fp8_models

# 下载gemma-4-12B
huggingface-cli download google/gemma-4-12B --repo-type model --local-dir ./ltx_deps/gemma-4-12B