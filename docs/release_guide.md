# SoftAccelNPU: running the prebuilt tools

This guide explains how to use the NPU as a professional, standalone product—no VSCode, terminal, or coding required.

## 🛠️ How to use WITHOUT VSCode

Your build is now self-contained. You can interact with the entire system through the **Interactive Profiler**.

### 1. Launching the System

1. Go to the project root directory in Windows Explorer.
2. Double-click the file named **`run_profiler.bat`**.
3. A clean, professional management window will appear.

### 2. Available Standalone Tools

- **Peak Performance Hub**: Stress-test your Ryzen 5 3600 and measure FP32, INT8 and INT4 throughput with verified outputs (see benchmarks.md).
- **Llama-2 Real-World Bench**: Verify how the NPU handles massive Transformer workloads.
- **Vision Benchmark**: Test MobileNet-style depthwise-separable convolutions.
- **Telemetry Dashboard**: View modelled power, energy and temperature estimates. These are not sensor readings.

## 📚 Advanced Documentation

For a deep dive into the technology we built:

- 🗺️ **[Architecture Deep-Dive](architecture.md)**: How tiling works, and what the 4D-V cache simulation does.
- ⚡ **[Benchmark Report](benchmarks.md)**: Measured results, including Ryzen 5 3600.
- 📁 **[Project Map](project_structure.md)**: Detailed file-by-file breakdown for future developers.

## 🚀 Future Possibilities

With this NPU, you can now:

- **Simulate AI Hardware**: Prototype NPU behavior before buying silicon.
- **Quantization Research**: Test the accuracy impact of INT8 and INT4 on your models.
- **Energy Optimization**: Learn how to write "green" AI code by comparing modelled energy estimates.

---
*Developed by the SoftAccel Research Team. 2026.*
