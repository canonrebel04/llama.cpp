#include "ggml-cpp.h"
#include "ggml-cuda.h"

#include <array>
#include <cstdio>

int main() {
    if (ggml_backend_cuda_get_device_count() == 0) {
        return 77;
    }

    const ggml_init_params params = {ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(8, false), nullptr, true};
    ggml_context_ptr ctx(ggml_init(params));
    ggml_backend_ptr backend(ggml_backend_cuda_init(0));
    GGML_ASSERT(ctx && backend);

    auto * lhs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    auto * old_rhs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    auto * new_rhs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    auto * sum = ggml_add(ctx.get(), lhs, old_rhs);
    auto * graph = ggml_new_graph_custom(ctx.get(), 8, false);
    ggml_build_forward_expand(graph, sum);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    GGML_ASSERT(buffer);

    const std::array<float, 4> lhs_values = {1, 2, 3, 4};
    const std::array<float, 4> old_values = {10, 20, 30, 40};
    const std::array<float, 4> new_values = {100, 200, 300, 400};
    ggml_backend_tensor_set(lhs, lhs_values.data(), 0, sizeof(lhs_values));
    ggml_backend_tensor_set(old_rhs, old_values.data(), 0, sizeof(old_values));
    ggml_backend_tensor_set(new_rhs, new_values.data(), 0, sizeof(new_values));

    const auto check = [&](const std::array<float, 4> & expected) {
        GGML_ASSERT(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS);
        std::array<float, 4> actual;
        ggml_backend_tensor_get(sum, actual.data(), 0, sizeof(actual));
        if (actual != expected) {
            std::fprintf(stderr, "CUDA graph reused a stale input: expected %g, got %g\n", expected[0], actual[0]);
            return false;
        }
        return true;
    };

    for (int pass = 0; pass < 3; ++pass) {
        if (!check({11, 22, 33, 44})) {
            return 1;
        }
    }
    // Keep the graph and node shapes fixed while rebinding one captured input.
    sum->src[1] = new_rhs;
    for (int pass = 0; pass < 3; ++pass) {
        if (!check({101, 202, 303, 404})) {
            return 1;
        }
    }
}
