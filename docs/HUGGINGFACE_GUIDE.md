# 🤗 Hugging Face Integration Guide for SoftAccelNPU

This guide explains how to download a GGUF model file from Hugging Face and read its header with SoftAccelNPU.

---

## Step 1: Find a GGUF Model

SoftAccelNPU works with the **GGUF** format (the industry standard for local LLMs). You can find thousands of these on Hugging Face.

1. Go to [Hugging Face](https://huggingface.co/models?search=gguf).
2. Search for models from users like **"bartowski"** or **"TheBloke"**.
3. Choose a small model for testing, such as **Llama-3.2-1B-Instruct-GGUF**.
4. Go to the **"Files and versions"** tab and download a specific quantization file (e.g., `Llama-3.2-1B-Instruct-Q4_K_M.gguf`).

---

## Step 2: Prepare the Model

Once you have the `.gguf` file downloaded:

1. Copy the file into your `build` folder (where the `.exe` files are).
2. Or simply remember the full path to the file.

---

## Step 3: Run the Production Test

Open your terminal in the project directory and run:

```powershell
# Navigate to the build folder
cd build

# Run the production loader with your real model file
.\bin\production_model_load.exe "C:\Path\To\Your\Model.gguf"
```

---

## What happens during the test?

1. **Header check**: It reads the GGUF version and the number of tensors and metadata entries from your file.
2. **Placeholder layers**: It does not read layer names, sizes or weights yet. It uses three placeholder 4096 x 4096 layers instead.
3. **Timing demo**: It runs FP32 multiplications at that size with random weights and prints a modelled energy estimate.

So this is a demo of the header reader and the GEMM kernels. It does not run your model. You need to pass a model file: without one, the program currently crashes.
