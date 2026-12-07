# GKE benchmark image: torch (CUDA) + DeepSpeed + transformers
# Build:  gcloud builds submit --tag $IMAGE .
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel

# deepspeed / transformers are pinned to the versions used in the DeepSpeed
# maintainer's ZeRO-3 leaf-module reproduction
# (https://github.com/tohtana/qwen-zero3-fsdp2-bench), on this same base image.
# The `leaf_module` config key needs DeepSpeed >= 0.18.0.
RUN pip install --no-cache-dir \
      "deepspeed==0.19.6" \
      "transformers==4.57.6" \
      accelerate nvidia-ml-py sentencepiece protobuf google-cloud-storage

WORKDIR /bench
COPY common.py bench_zero_stages.py bench_fsdp.py summarize.py ./
COPY ds_configs ./ds_configs
COPY gke/upload_results.py ./upload_results.py
