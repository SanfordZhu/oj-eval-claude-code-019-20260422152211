#pragma once
#include "simulator.hpp"
namespace sjtu {

void Calculate(std::vector<Matrix *> keys, std::vector<Matrix *> values,
               Rater &rater, GpuSimulator &gpu_sim,
               MatrixMemoryAllocator matrix_memory_allocator) {
  assert(keys.size() == values.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    auto current_query = rater.GetNextQuery();

    // Build K and V matrices by concatenating first i+1 keys/values
    Matrix* K_concat = matrix_memory_allocator.Allocate("K_concat");
    Matrix* V_concat = matrix_memory_allocator.Allocate("V_concat");

    // Start with first key and value
    gpu_sim.Copy(keys[0], K_concat, Position::kInGpuHbm);
    gpu_sim.Copy(values[0], V_concat, Position::kInGpuHbm);

    // Concatenate remaining keys and values
    for (size_t j = 1; j <= i; ++j) {
      Matrix* temp_K = matrix_memory_allocator.Allocate("temp_K");
      Matrix* temp_V = matrix_memory_allocator.Allocate("temp_V");

      gpu_sim.Concat(K_concat, keys[j], temp_K, 0, Position::kInGpuHbm);
      gpu_sim.Concat(V_concat, values[j], temp_V, 0, Position::kInGpuHbm);

      gpu_sim.ReleaseMatrix(K_concat);
      gpu_sim.ReleaseMatrix(V_concat);

      K_concat = temp_K;
      V_concat = temp_V;
    }

    // Move to SRAM for computation
    gpu_sim.MoveMatrixToSharedMem(current_query);
    gpu_sim.MoveMatrixToSharedMem(K_concat);
    gpu_sim.MoveMatrixToSharedMem(V_concat);

    // Step 1: Transpose K
    Matrix* K_transposed = matrix_memory_allocator.Allocate("K_transposed");
    gpu_sim.Copy(K_concat, K_transposed, Position::kInSharedMemory);
    gpu_sim.Transpose(K_transposed, Position::kInSharedMemory);

    // Step 2: Compute Q * K^T
    Matrix* QKt = matrix_memory_allocator.Allocate("QKt");
    gpu_sim.MatMul(current_query, K_transposed, QKt);

    // Step 3: Apply softmax row-wise
    Matrix* softmax_out = matrix_memory_allocator.Allocate("softmax_out");

    for (size_t row = 0; row <= i; ++row) {
      Matrix* row_matrix = matrix_memory_allocator.Allocate("row_matrix");
      Matrix* exp_row = matrix_memory_allocator.Allocate("exp_row");
      Matrix* sum_exp = matrix_memory_allocator.Allocate("sum_exp");
      Matrix* softmax_row = matrix_memory_allocator.Allocate("softmax_row");

      gpu_sim.GetRow(QKt, row, row_matrix, Position::kInSharedMemory);
      gpu_sim.MatExp(row_matrix, exp_row);
      gpu_sim.Sum(exp_row, sum_exp);
      gpu_sim.MatDiv(exp_row, sum_exp, softmax_row);

      // Build softmax_out matrix row by row
      if (row == 0) {
        gpu_sim.Copy(softmax_row, softmax_out, Position::kInSharedMemory);
      } else {
        Matrix* temp_concat = matrix_memory_allocator.Allocate("temp_concat");
        gpu_sim.Concat(softmax_out, softmax_row, temp_concat, 0, Position::kInSharedMemory);
        gpu_sim.ReleaseMatrix(softmax_out);
        softmax_out = temp_concat;
      }

      gpu_sim.ReleaseMatrix(row_matrix);
      gpu_sim.ReleaseMatrix(exp_row);
      gpu_sim.ReleaseMatrix(sum_exp);
      gpu_sim.ReleaseMatrix(softmax_row);
    }

    // Step 4: Compute Softmax * V
    Matrix* attention_result = matrix_memory_allocator.Allocate("attention_result");
    gpu_sim.MatMul(softmax_out, V_concat, attention_result);

    // Step 5: Sum all rows
    Matrix* final_result = matrix_memory_allocator.Allocate("final_result");
    Matrix* row_0_attn = matrix_memory_allocator.Allocate("row_0_attn");
    gpu_sim.GetRow(attention_result, 0, row_0_attn, Position::kInSharedMemory);
    gpu_sim.Copy(row_0_attn, final_result, Position::kInSharedMemory);
    gpu_sim.ReleaseMatrix(row_0_attn);

    for (size_t row = 1; row <= i; ++row) {
      Matrix* row_attn = matrix_memory_allocator.Allocate("row_attn");
      Matrix* temp_sum = matrix_memory_allocator.Allocate("temp_sum");
      gpu_sim.GetRow(attention_result, row, row_attn, Position::kInSharedMemory);
      gpu_sim.MatAdd(final_result, row_attn, temp_sum);
      gpu_sim.ReleaseMatrix(final_result);
      gpu_sim.ReleaseMatrix(row_attn);
      final_result = temp_sum;
    }

    // Move to HBM and commit
    gpu_sim.MoveMatrixToGpuHbm(final_result);

    /*
     *
     *
     *
     *
     *
     *
     * YOUR CODE HERE
     *
     *
     *
     *
     *
     *
     */
    //rater.CommitAnswer(YOUR_ANSWER_MATRIX)(Commit after running the simulator.)
    /*********************  End of your code *********************/

    rater.CommitAnswer(*final_result);

    // Clean up
    gpu_sim.ReleaseMatrix(K_concat);
    gpu_sim.ReleaseMatrix(V_concat);
    gpu_sim.ReleaseMatrix(K_transposed);
    gpu_sim.ReleaseMatrix(QKt);
    gpu_sim.ReleaseMatrix(softmax_out);
    gpu_sim.ReleaseMatrix(attention_result);
    gpu_sim.ReleaseMatrix(final_result);
  }
}

void Test(Rater &rater, GpuSimulator &gpu_sim,
          MatrixMemoryAllocator &matrix_memory_allocator) {
  Calculate(rater.keys_, rater.values_, rater, gpu_sim,
            matrix_memory_allocator);
  rater.PrintResult(gpu_sim);
}

} // namespace sjtu