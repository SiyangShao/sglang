# lmsysorg/sglang:v1.0.0 plus this branch's python/sglang on top of its editable
# install (/sgl-workspace/sglang/python). The image's tree is v1.0.0; the only
# source difference is the eagle_worker_v2 backport of upstream #46210 (share
# the target embedding with the MTP draft before KV pool sizing), which frees
# ~1.27 GB for the KV/mamba pools when MTP is on. Build context: python/.
FROM lmsysorg/sglang:v1.0.0
COPY sglang /sgl-workspace/sglang/python/sglang
