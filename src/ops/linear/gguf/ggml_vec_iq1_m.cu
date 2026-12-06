// The vector products for one block type, in their own unit so they build in parallel with the others.
#include "ggml_bridge_vec.cuh"

NINFER_GGUF_VECTOR_INSTANCE(GGML_TYPE_IQ1_M);
// Volta's routed experts as well: a block decodes into eight FP16 fragments the same way the dense
// kernels' operands would, so the m8n8k4 route takes it here instead of the vector one.
NINFER_GGUF_SM70_MATRIX_INSTANCE(GGML_TYPE_IQ1_M);
