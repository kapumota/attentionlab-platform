# Versiones fijadas de los motores

Toda corrida L2 o L3 usa exactamente estas versiones. Cambiar una exige repetir la campaña completa.

| Motor | Versión | Instalación |
|---|---|---|
| vLLM | 0.11.2 | `python -m pip install -r validation/requirements-vllm.txt` |
| llama.cpp | build b7200 (la del piloto en `evidence/v3/llamacpp-cpu/`) | `git clone https://github.com/ggml-org/llama.cpp && git -C llama.cpp checkout b7200 && cmake -S llama.cpp -B build -DGGML_CUDA=ON && cmake --build build -j` |
| NVML | nvidia-ml-py 13.590.48 | incluido en `validation/requirements-vllm.txt` |

Registra también la versión del driver NVIDIA y de CUDA en el manifiesto de cada corrida (el arnés lo hace automáticamente).
