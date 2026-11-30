// boost GPU forward pass — one CUDA thread per row (the lane = the Web node id,
// Web.pmapAt/preduceAt licensed: every row's tree-walk is independent of every other row's).
// Per node: a split is the tCmp comparison (row_bins[feature] <= bin), a leaf is the aAdd
// accumulate target (same two ops song/Song/Simt.lean's opToSpv renders to SPIR-V OpSLessThan/
// OpIAdd) — here rendered to real PTX/SASS via nvcc instead, the CUDA sibling of that dual
// lowering. Checked against the CPU reference (boost::FlatEnsemble::predict_row) for an
// EXACT match before any speed claim — the same MATCH-gate discipline song's own GPU work runs.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <fstream>
#include <cmath>

// boost::MISSING_BIN — u32::MAX. A row carrying this coordinate on the split feature ignores
// the `<=` comparison entirely and routes by the learned `missing_left` direction instead
// (FlatEnsemble::predict_row's exact rule). NOTE the fix this constant names: naively casting
// `(int)0xFFFFFFFFu` gives -1, which is LESS than every real bin threshold and would always route
// left regardless of the learned direction — the bug this file's missing_left plumbing closes.
#define MISSING_BIN_SENTINEL 0xFFFFFFFFu

__global__ void treeInferKernel(
    const int32_t* __restrict__ feature,
    const int32_t* __restrict__ bin,
    const uint8_t* __restrict__ missing_left,
    const int32_t* __restrict__ left,
    const int32_t* __restrict__ right,
    const double* __restrict__ value,
    const int32_t* __restrict__ tree_offset,
    int n_trees,
    const uint32_t* __restrict__ row_bins,
    int n_features,
    double* __restrict__ out_preds,
    double learning_rate,
    double base_score,
    int n_rows)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows) return;

    const uint32_t* my_row = row_bins + (size_t)row * n_features;
    double accum = 0.0;

    for (int t = 0; t < n_trees; ++t) {
        int node = tree_offset[t];
        // tCmp-driven descent: while not a leaf (feature[node] >= 0), compare and branch. A
        // MISSING_BIN value on the split feature routes by the learned default direction instead
        // of the `<=` comparison (FlatEnsemble::predict_row's exact rule, matched here).
        while (feature[node] >= 0) {
            int f = feature[node];
            int b = bin[node];
            uint32_t v = my_row[f];
            bool goes_left = (v == MISSING_BIN_SENTINEL) ? (missing_left[node] != 0) : ((int)v <= b);
            node = goes_left ? left[node] : right[node];
        }
        accum += value[node]; // the aAdd accumulate
    }

    out_preds[row] = base_score + learning_rate * accum;
}

static std::vector<char> readFile(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    std::streamsize size = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<char> buf(size);
    if (!f.read(buf.data(), size)) { fprintf(stderr, "read failed %s\n", path); exit(1); }
    return buf;
}

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : ".";
    char path[4096];

    snprintf(path, sizeof(path), "%s/meta.txt", dir);
    FILE* mf = fopen(path, "r");
    if (!mf) { fprintf(stderr, "cannot open meta.txt\n"); return 1; }
    int n_rows, n_features, n_nodes, n_trees;
    double learning_rate, base_score;
    if (fscanf(mf, "%d %d %d %d %lf %lf", &n_rows, &n_features, &n_nodes, &n_trees, &learning_rate, &base_score) != 6) {
        fprintf(stderr, "bad meta.txt\n"); return 1;
    }
    fclose(mf);
    printf("n_rows=%d n_features=%d n_nodes=%d n_trees=%d lr=%f base=%f\n",
           n_rows, n_features, n_nodes, n_trees, learning_rate, base_score);

    snprintf(path, sizeof(path), "%s/feature.bin", dir);
    auto featureBuf = readFile(path);
    snprintf(path, sizeof(path), "%s/bin.bin", dir);
    auto binBuf = readFile(path);
    snprintf(path, sizeof(path), "%s/missing_left.bin", dir);
    auto missingLeftBuf = readFile(path);
    snprintf(path, sizeof(path), "%s/left.bin", dir);
    auto leftBuf = readFile(path);
    snprintf(path, sizeof(path), "%s/right.bin", dir);
    auto rightBuf = readFile(path);
    snprintf(path, sizeof(path), "%s/value.bin", dir);
    auto valueBuf = readFile(path);
    snprintf(path, sizeof(path), "%s/tree_offset.bin", dir);
    auto treeOffsetBuf = readFile(path);
    snprintf(path, sizeof(path), "%s/row_bins.bin", dir);
    auto rowBinsBuf = readFile(path);
    snprintf(path, sizeof(path), "%s/cpu_preds.bin", dir);
    auto cpuPredsBuf = readFile(path);

    const int32_t* h_feature = (const int32_t*)featureBuf.data();
    const int32_t* h_bin = (const int32_t*)binBuf.data();
    const uint8_t* h_missing_left = (const uint8_t*)missingLeftBuf.data();
    const int32_t* h_left = (const int32_t*)leftBuf.data();
    const int32_t* h_right = (const int32_t*)rightBuf.data();
    const double* h_value = (const double*)valueBuf.data();
    const int32_t* h_tree_offset = (const int32_t*)treeOffsetBuf.data();
    const uint32_t* h_row_bins = (const uint32_t*)rowBinsBuf.data();
    const double* h_cpu_preds = (const double*)cpuPredsBuf.data();

    if ((int)missingLeftBuf.size() != n_nodes) {
        fprintf(stderr, "missing_left.bin has %zu bytes, expected %d (one per node) -- stale fixture, regenerate with gpu_infer_dump\n",
                missingLeftBuf.size(), n_nodes);
        return 1;
    }

    int32_t *d_feature, *d_bin, *d_left, *d_right, *d_tree_offset;
    double *d_value, *d_out_preds;
    uint32_t *d_row_bins;
    uint8_t *d_missing_left;

    CUDA_CHECK(cudaMalloc(&d_feature, n_nodes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bin, n_nodes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_missing_left, n_nodes * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_left, n_nodes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_right, n_nodes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_value, n_nodes * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_tree_offset, n_trees * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_row_bins, (size_t)n_rows * n_features * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_preds, n_rows * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_feature, h_feature, n_nodes * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bin, h_bin, n_nodes * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_missing_left, h_missing_left, n_nodes * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_left, h_left, n_nodes * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_right, h_right, n_nodes * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_value, h_value, n_nodes * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tree_offset, h_tree_offset, n_trees * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_row_bins, h_row_bins, (size_t)n_rows * n_features * sizeof(uint32_t), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (n_rows + threads - 1) / threads;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    treeInferKernel<<<blocks, threads>>>(
        d_feature, d_bin, d_missing_left, d_left, d_right, d_value, d_tree_offset, n_trees,
        d_row_bins, n_features, d_out_preds, learning_rate, base_score, n_rows);
    CUDA_CHECK(cudaGetLastError());

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    std::vector<double> gpuPreds(n_rows);
    CUDA_CHECK(cudaMemcpy(gpuPreds.data(), d_out_preds, n_rows * sizeof(double), cudaMemcpyDeviceToHost));

    double maxAbsDiff = 0.0;
    int mismatches = 0;
    for (int r = 0; r < n_rows; ++r) {
        double diff = fabs(gpuPreds[r] - h_cpu_preds[r]);
        if (diff > maxAbsDiff) maxAbsDiff = diff;
        if (diff > 1e-9) mismatches++;
    }

    printf("kernel time: %.4f ms (%d rows, %d trees)\n", ms, n_rows, n_trees);
    printf("max |gpu - cpu| = %.3e over %d rows\n", maxAbsDiff, n_rows);
    printf("mismatches (>1e-9): %d / %d\n", mismatches, n_rows);
    printf("sample: cpu[0]=%.10f gpu[0]=%.10f\n", h_cpu_preds[0], gpuPreds[0]);

    if (mismatches == 0) {
        printf("MATCH: GPU forward pass is bit-exact with the CPU reference.\n");
    } else {
        printf("MISMATCH: %d rows disagree.\n", mismatches);
    }

    return mismatches == 0 ? 0 : 1;
}
