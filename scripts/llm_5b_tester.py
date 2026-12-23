from pysoftaccel import SoftAccelNPU
import time

def run_llm_simulation():
    print("================================================================")
    print("      🚀 SoftAccelNPU: LLM-sized Layer Timing (random weights) ")
    print("================================================================")
    
    try:
        npu = SoftAccelNPU()
    except Exception as e:
        print(f"Error: {e}")
        return

    # Dimensions for a 5B-7B class Model (e.g., Llama-2 / Mistral)
    # Hidden size: 4096, Intermediate size: 11008
    M = 1      # Batch size 1 (Inference)
    K = 4096   # Hidden dimension
    N = 11008  # FFN Intermediate dimension
    
    print(f"\n[Config] Parameters: one feed-forward layer of a 5B-7B class model")
    print(f"[Config] Layer Dim: {M} x {K} x {N}")
    print(f"[Config] Technology: INT4 path (quantizes the weights on every call)")

    # Allocate Tensors
    A = npu.create_tensor(M, K)
    B = npu.create_tensor(K, N)
    C = npu.create_tensor(M, N)

    print("\n[Action] Timing the layer...")
    
    start_time = time.perf_counter()
    
    iterations = 10
    for _ in range(iterations):
        npu.execute_gemm(A, B, C)
        
    end_time = time.perf_counter()
    total_time = end_time - start_time
    
    if total_time == 0: total_time = 0.0001 # Prevent division by zero

    print(f"\n[Results]")
    print(f"- Total time ({iterations} runs): {total_time:.4f} seconds")
    print(f"- Time per layer: {total_time / iterations * 1000:.1f} ms")
    
    print("\n[Telemetry]")
    npu.print_report()

    print("\nThis times one layer, not a full model, so it is not a tokens/sec figure.")
    
    # Cleanup
    npu.delete_tensor(A)
    npu.delete_tensor(B)
    npu.delete_tensor(C)

if __name__ == "__main__":
    run_llm_simulation()
