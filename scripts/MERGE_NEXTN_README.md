# Merge NextN/MTP Draft Head into Main Model

This script provides a simple way to merge external NextN/MTP draft head tensors into a main model GGUF file before loading with rustllama.

## Quick Usage (Python + gguf-py)

If you have `gguf-py` installed:

```bash
python3 scripts/merge_nextn.py \
    /path/to/main-model.gguf \
    /path/to/nextn-head.gguf \
    /path/to/output-merged.gguf
```

## Alternative: Use Strata's Tools

Strata already has tools for working with MTP tensors. You can use their `mtp_pack.py` tool if you have the original BF16 checkpoint, or manually extract and merge tensors using their utilities.

## Why Preprocessing?

The external NextN head loading infrastructure in rustllama works correctly for reading tensors, but attaching them to an already-constructed engine hits a Rust ownership challenge (Arc sharing prevents mutation). 

Preprocessing avoids this by:
1. Merging all tensors into a single GGUF file **before** loading
2. Loading the merged file normally (no post-construction mutation needed)
3. The model loader finds the NextN tensors in-place and uses them automatically

## Manual Merge (If gguf-py Not Available)

You can also use low-level tools like `gguf_dump` or write a simple script using numpy to:
1. Read tensor metadata from both files
2. Copy tensor data byte-by-byte
3. Write a new GGUF with combined tensors

See `.claude/EXTERNAL_NEXTN_COMPLETE.md` for more details on the architectural challenge and alternative solutions.