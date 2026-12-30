# Quantized weights

Weights can stay quantized in device memory, which fits larger models and speeds up decoding. Caches and all other math keep the model's dtype, and by default so do activations. We load GGUF files, and the FP8 and NVFP4 experts of Qwen 4 and Inkling 2 Mini.

```mermaid
flowchart LR
    File[GGUF file] --> Reader
    Reader -->|raw blocks| Decoders[Block decoders]
    Map[Model tensor map] --> Loader
    Decoders -->|codes, scales, offsets| Loader
    Loader -->|QuantizedWeight| Layers[QuantizedLinear, QuantizedEmbedding]
    Layers --> Kernel[quantized_linear kernel]
```

## Loading

`load_model(model_id, device, dtype, gguf=...)` takes a local path or `owner/repo/file.gguf`. `model_id` still supplies the Hugging Face config, and callers its tokenizer; GGUF metadata is only used to check the architecture. Architectures without a native model run through the [Hugging Face adapter](index.md#adding-a-model), with the same packed layers and kernels. Split files are not supported.

| Module | Owns |
| --- | --- |
| [`gguf/reader.py`](../src/smol_infer/model/gguf/reader.py) | Metadata, the tensor table, and raw bytes from a memory map. |
| [`gguf/blocks.py`](../src/smol_infer/model/gguf/blocks.py) | Tensor types, and decoding their blocks to codes, scales, and offsets. |
| [`gguf/loader.py`](../src/smol_infer/model/gguf/loader.py) | Checking types, reordering, packing, and replacing layers. |
| [`hf/gguf.py`](../src/smol_infer/model/hf/gguf.py) | Building Hugging Face models without their original weights. |
| [`hf/gguf_sources.py`](../src/smol_infer/model/hf/gguf_sources.py) | Tensor maps for Hugging Face models, derived from Transformers. |
| [`qwen35/gguf.py`](../src/smol_infer/model/qwen35/gguf.py) | Where each Qwen3.5 parameter comes from. |

Supported types are F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, and Q6_K. A label such as `Q4_K_M` names a recipe that mixes types: published Q4_K_M files also use Q5_K and Q6_K, and Q4_0 files use Q4_1. Matrices whose width is not a multiple of 256 fall back from Q4_K and Q5_K to Q5_0 and Q5_1. The loader therefore checks each tensor and rejects a file before allocating anything, rather than unpacking types it does not know.

A native model supports GGUF by overriding `BaseModel.gguf_sources`, which returns a `GGUFSource` per parameter. For Hugging Face models we derive the sources from Transformers, so architectures it adds need no code here. Its own loaders do not fit: they unpack most architectures and otherwise keep ggml's layout, which our kernel cannot read. We only reuse what they know about each architecture:

- Newer ones declare renamings and conversions in `GGUF_ARCHS`.
- Others combine the `gguf` package's names with a `TensorProcessor` that converts arrays.

Dense tensors go through these conversions as they are. Quantized ones must stay packed, so we convert a matrix of row indices and one of column indices instead, and read the new order from the results. A conversion that does anything but reorder is an error. So are parameters that merge several tensors, as in most mixture-of-experts models, tensors that join several parameters, as in newer Qwen3.5 files (which our native model does load), and quantized weights of layers with their own forward. `QuantizedEmbedding` can scale its lookups, as Gemma needs. The adapter's own limits still apply.

Gemma 4's experts are the exception: files store them merged, like the model does. A `QuantizedStack` packs all experts of a layer as one tall matrix, and the [`moe_experts`](backends.md) kernel reads an expert's rows from it. Such a stack replaces the parameter itself, so the module must run our kernel from the moment it is loaded.

Only the text part of a multimodal model is built, and the file decides whether the output head is tied.

A tensor map must undo what llama.cpp's converter did. For Qwen3.5 that is `1 +` on most norm scales, `-exp` on `A_log`, value heads interleaved across key heads, and, in newer files, projections joined along their rows. For Llama and Mistral it is a different order of query and key rows. A wrong order still loads and only degrades output, so check a BF16 file against the original weights first.

## Packed weights

[`QuantizedWeight`](../src/smol_infer/kernels/quantized/weight.py) is the one format that decoders produce and kernels read: `(code - zero_point) * scale + offset`, with a scale per 16 or 32 columns. It differs from ggml's layout in three ways, all for the kernel:

- Superblocks are gone. Each group has its own float16 scale and offset, so groups can be reordered freely. This adds up to 0.5 bits per weight, and rounds the scale products that ggml computes in float32.
- Column groups come before rows, so a program working on neighboring rows reads contiguous memory. Row-major storage decoded 5-bit weights at about 60% of this speed.
- Bits above the fourth are in separate words, so 4, 5, and 6-bit weights share one code path.

`QuantizedLinear` and `QuantizedEmbedding` hold a packed weight as a plain attribute, not a parameter, so `.to()` does not move it. Code that needs a layer's dtype must read it from an unquantized parameter. Linear layers with fewer than 64 outputs are unpacked, since they hold almost no memory.

## Layers and kernels

Models contain no quantization logic. They create ordinary linear and embedding layers, and [`install_weight`](../src/smol_infer/components/quantized.py) replaces those whose tensors are quantized, whichever file format they come from. Native models with tied weights call `embed_tokens.project`, which [`TokenEmbedding`](../src/smol_infer/components/embedding.py) and `QuantizedEmbedding` share.

`QuantizedLinear` looks up `quantized_linear` in the [kernel registry](backends.md#kernel-registry-and-extension-boundary) by device and dtype. `load_model(..., quantized_linear=...)` names a variant instead:

| Variant | Use |
| --- | --- |
| [`torch`](../src/smol_infer/kernels/quantized/linear.py) | Reference, and the default on CPU and in float32. |
| [`triton`](../src/smol_infer/kernels/quantized/linear_triton.py) | Default on CUDA. As exact as a matmul with unpacked weights. |
| [`triton_int8`](../src/smol_infer/kernels/quantized/linear_int8.py) | Also rounds activations to int8 in long forwards, for faster prefill. Never a default, because it loses precision. |

What limits the speed depends on the number of tokens, so `triton` has three paths:

- **One token** is limited by memory bandwidth. Products accumulate elementwise, without shared memory, so that more programs can wait for loads. Codes become floats by placing their bits in a mantissa, because converting integers was slow enough to matter.
- **Up to 256 tokens** go through tensor cores, with weights unpacked in registers for each block of tokens.
- **Longer forwards** unpack the matrix once to scratch memory and use PyTorch's matmul. Unpacking per block took over twice as long at 4096 tokens.

Matrices with few rows also divide their columns among programs, for more loads in flight, and a second launch adds the parts.

`triton_int8` is `triton` below 192 tokens. Above, it rounds activations and unpacked weights to int8, with a scale per row and 256 columns so that outlier channels only affect their neighbors. Tensor cores multiply int8 about twice as fast as bfloat16. On three texts and four models this added about 10% to the KL divergence that Q4_K_M already causes. For Q8_0 it tripled a much smaller one, so it suits 4-bit files best. A token's logits can then depend slightly on how its prompt was divided into forwards.

On an RTX 3070 Laptop, `triton` decodes one token in under half the time of a BF16 matmul and matches it for long forwards, where `triton_int8` takes about half.

## Block-scaled floats

FP8, MXFP8, and NVFP4 weights are small floats with a scale per block, so they need a format of their own: [`BlockFloatWeight`](../src/smol_infer/kernels/quantized/block_float.py) holds E4M3 or E2M1 codes with scales in the checkpoint's dtype, for one matrix or a stack of experts. GPUs before SM89 cannot convert these types, so the [Triton kernels](../src/smol_infer/kernels/quantized/block_float_triton.py) build float32 values from the bits, in registers. They move a code's bits into the fields of a float32 without correcting the exponent, and multiply the finished sums by the missing power of two and the matrix's factor. Arithmetic per weight limits these kernels, not memory. Scales must stay below 2^27. `block_float_linear` multiplies by one matrix, and `moe_experts` by a stack.

Transformers can only load these checkpoints unpacked. [`load_qwen4`](../src/smol_infer/model/hf/qwen4/weights.py) and [`load_inkling2`](../src/smol_infer/model/hf/inkling2/weights.py) build the model on the meta device and read one tensor at a time, so memory stays near the size of the checkpoint. `load_qwen4` also leaves the n-gram table, which is larger than the rest of the model in some formats, in pinned host memory. GPU kernels read its rows from there without involving the host.

## Adding a tensor type

Add a decoder to `BLOCK_TYPES` if the type fits the formula above. Types with a lookup table, such as IQ4_XS, also need a kernel change. Extend the encoder in [`tests/model/test_gguf.py`](../tests/model/test_gguf.py), which writes blocks independently of the decoder.
