# Strata S_K Quantization Format — Complete Technical Specification

## 1. Overview

The S_K quantization format is Strata's proprietary superblock-based weight compression scheme for MoE (Mixture of Experts) models. It stores expert weights in a highly compact binary format with per-subgroup scaling, designed for efficient decode on GPU/CPU hardware. The format is used in `.strata` v1.1/v1.2 container files and is the foundation of Strata's ~26-35 tok/s decode performance on Qwen4-35B-A3B Compact.

**Key characteristics:**
- **Superblock granularity**: 256 weights per superblock (kSuperblockWeights = 256)
- **Subgroup scaling**: 4 subgroups of 64 weights each per superblock
- **Codec variants**: 8 S_K codecs (S2_K through S8_K) plus special codes S1.5 and S2_E8P
- **Activation pipeline**: FWHT-128 transform + SwiGLU activation + S_xd normalization

---

## 2. Codec Identifiers and Sizes

### 2.1 Codec ID Mapping

| Code | Name      | Bytes/256w | Bits per Weight | Description                          |
|------|-----------|------------|-----------------|--------------------------------------|
| 0    | NONE      | -          | -               | No quantization                       |
| 1    | S1.5      | 58         | 1.8125          | Ternary base-3 (legacy)              |
| 2    | S2_K      | 70         | 2.1875          | 2-bit unsigned                       |
| 3    | S3_K      | 102        | 3.1875          | 3-bit unsigned                       |
| 4    | S4_K      | 134        | 4.1875          | 4-bit unsigned                       |
| 5    | S5_K      | 166        | 5.1875          | 5-bit unsigned                       |
| 6    | S6_K      | 198        | 6.1875          | 6-bit unsigned                       |
| 7    | S2_E8P    | 70         | 2.1875          | 8D Gosset lattice (E8P)              |
| 8    | S8_K      | 262        | 8.1875          | Signed int8                          |
| 9    | MXFP4     | 136        | 4.25            | OCP MXFP4 (E2M1 + UE8M0)             |
| 16   | BF16      | 512        | 16              | BFloat16                             |
| 17   | F32       | 1024       | 32              | Float32                              |

**Formula**: `codec_bytes_per_256(code)` returns the superblock size in bytes.

### 2.2 Superblock Structure (All S_K Codes)

Every S_K superblock has a **6-byte header** followed by payload:

```
Offset  Size  Field
------  ----  -----------------------------------------------
0       2     D_scale: FP16 scale factor (IEEE binary16)
2       4     u[0..3]: Subgroup scales (4 x uint8, one per 64-weight subgroup)
6       ...   Payload: codec-specific encoded weights (variable size)
```

**Effective scale formula**:
```
eff[g] = D_scale * (u[g] / 255.0)    for g in 0..3
```

Where:
- `D_scale` is decoded from FP16 at bytes 0-1
- `u[g]` is the raw uint8 scale for subgroup g
- Division by 255 normalizes to [0, 1] range

---

## 3. S_K Codec Variants — Detailed Specifications

### 3.1 S2_K (Code 2, 70 bytes)

**Payload**: 64 bytes (bytes 6..69)

**Encoding**: 2-bit unsigned integers, 4 values per byte

```
Byte layout: pl[0..63] where pl = payload pointer
For weight index i in 0..255:
  byte_idx = i / 4
  bit_offset = (i % 4) * 2
  q = (pl[byte_idx] >> bit_offset) & 0x3
  
Decoded value: (q - 1.5) * eff[i / 64]
```

**Half-integer offset**: `sk_half(2) = 1.5`

---

### 3.2 S3_K (Code 3, 102 bytes)

**Payload**: 96 bytes (bytes 6..101)

**Split representation**: Low 2 bits + High 1 bit

```
Low plane: pl_lo[0..63]   (bytes 6..69)
High plane: pl_hi[0..31]  (bytes 70..101)

For weight index i in 0..255:
  // Extract low 2 bits
  lo_byte_idx = i / 4
  lo_bit_shift = (i % 4) * 2
  lo = (pl_lo[lo_byte_idx] >> lo_bit_shift) & 0x3
  
  // Extract high 1 bit
  hi_byte_idx = i / 8
  hi_bit_shift = i % 8
  hi = (pl_hi[hi_byte_idx] >> hi_bit_shift) & 0x1
  
  // Combine: q = lo | (hi << 2)
  q = lo | (hi << 2)
  
Decoded value: (q - 3.5) * eff[i / 64]
```

**Half-integer offset**: `sk_half(3) = 3.5`

---

### 3.3 S4_K (Code 4, 134 bytes)

**Payload**: 128 bytes (bytes 6..133)

**Encoding**: 4-bit unsigned, nibble-packed

```
For weight index i in 0..255:
  byte_idx = i / 2
  is_high = i % 2
  
  if is_high == 0:
    q = pl[byte_idx] & 0xF        // low nibble
  else:
    q = (pl[byte_idx] >> 4) & 0xF // high nibble
  
Decoded value: (q - 7.5) * eff[i / 64]
```

**Half-integer offset**: `sk_half(4) = 7.5`

---

### 3.4 S5_K (Code 5, 166 bytes)

**Payload**: 160 bytes (bytes 6..165)

**Split representation**: Low 4 bits + High 1 bit

```
Low plane: pl_lo[0..127]   (bytes 6..133)
High plane: pl_hi[0..31]   (bytes 134..165)

For weight index i in 0..255:
  // Extract low 4 bits
  byte_idx = i / 2
  is_high = i % 2
  
  if is_high == 0:
    lo = pl_lo[byte_idx] & 0xF
  else:
    lo = (pl_lo[byte_idx] >> 4) & 0xF
  
  // Extract high 1 bit
  hi_byte_idx = i / 8
  hi_bit_shift = i % 8
  hi = (pl_hi[hi_byte_idx] >> hi_bit_shift) & 0x1
  
  // Combine: q = lo | (hi << 4)
  q = lo | (hi << 4)
  
Decoded value: (q - 15.5) * eff[i / 64]
```

**Half-integer offset**: `sk_half(5) = 15.5`

---

### 3.5 S6_K (Code 6, 198 bytes)

**Payload**: 192 bytes (bytes 6..197)

**Split representation**: Low 4 bits + High 2 bits

```
Low plane: pl_lo[0..127]   (bytes 6..133)
High plane: pl_hi[0..63]   (bytes 134..197)

For weight index i in 0..255:
  // Extract low 4 bits
  byte_idx = i / 2
  is_high = i % 2
  
  if is_high == 0:
    lo = pl_lo[byte_idx] & 0xF
  else:
    lo = (pl_lo[byte_idx] >> 4) & 0xF
  
  // Extract high 2 bits
  hi_byte_idx = i / 4
  hi_bit_shift = (i % 4) * 2
  hi = (pl_hi[hi_byte_idx] >> hi_bit_shift) & 0x3
  
  // Combine: q = lo | (hi << 4)
  q = lo | (hi << 4)
  
Decoded value: (q - 31.5) * eff[i / 64]
```

**Half-integer offset**: `sk_half(6) = 31.5`

---

### 3.6 S8_K (Code 8, 262 bytes)

**Payload**: 256 bytes (bytes 6..261)

**Encoding**: Direct signed int8 values

```
For weight index i in 0..255:
  q = (int8_t)pl[i]   // signed byte interpretation
  
Decoded value: q * eff[i / 64]
```

**No half-integer offset**: `sk_half(8) = 0.0` (signed codes use direct integer values)

---

### 3.7 S2_E8P (Code 7, 70 bytes) — Gosset Lattice Codec

**Payload**: 64 bytes (bytes 6..69), structured as 32 u16 entries

Each u16 encodes 8 weights using a codebook index and sign bits:

```
For superblock with 32 entries (l = 0..31):
  entry_idx = l
  idx_byte = pl[2 * entry_idx]        // codebook index (0..255)
  sign_byte = pl[2 * entry_idx + 1]   // 8-bit sign mask
  
  For weight j in 0..7 within this entry:
    global_weight_idx = l * 8 + j
    
    // Magnitude from codebook
    magnitude = E8P_TABLE[idx_byte][j]
    
    // Sign from bit j of sign_byte (1 = negative)
    sign_bit = (sign_byte >> j) & 1
    sign = sign_bit ? -1 : +1
    
    // Final value
    value = sign * magnitude * eff[global_weight_idx / 64]
```

**E8P Codebook**: 256×8 table of non-negative integers (Gosset E8 lattice shell)

---

### 3.8 S1.5 (Code 1, 58 bytes) — Ternary Base-3

**Payload**: 52 bytes (bytes 6..57)

**Encoding**: Base-3 ternary representation, 5 trits per byte

```
For weight index i in 0..255:
  // Each byte encodes 5 trits (values -1, 0, +1)
  byte_idx = i / 5
  trit_pos = i % 5
  
  // Extract trit j from byte b: (b / 3^j) % 3 - 1
  temp = pl[byte_idx]
  trit = (temp / (3 ** trit_pos)) % 3 - 1
  
Decoded value: trit * eff[i / 64]
```

**Note**: Only 260 trits are used out of 325 possible (5 trits × 52 bytes = 260), so the last 4 trits of the final byte are unused.

---

## 4. Gosset E8 Shell Codebook Construction

The E8P codec uses a deterministic 256-entry codebook of 8-dimensional vectors with non-negative integer components. The table is built as follows:

### 4.1 Construction Algorithm

```cpp
void build_e8p_codebook(uint8_t out[2048]) {
    int n = 0;
    auto put = [&](const int v[8]) {
        for (int j = 0; j < 8; ++j) out[n * 8 + j] = v[j];
        ++n;
    };
    
    // 1. Origin: all zeros (1 entry)
    put({0, 0, 0, 0, 0, 0, 0, 0});
    
    // 2. Norm²=8: Two 2's, six 0's → C(8,2) = 28 entries
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b) {
            int v[8] = {0}; v[a] = 2; v[b] = 2; put(v);
        }
    
    // 3. Norm²=8: All ones (1 entry)
    put({1, 1, 1, 1, 1, 1, 1, 1});
    
    // 4. Norm²=16: Single 4, seven 0's (8 entries)
    for (int p = 0; p < 8; ++p) {
        int v[8] = {0}; v[p] = 4; put(v);
    }
    
    // 5. Norm²=16: Four 2's, four 0's → C(8,4) = 70 entries
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b)
            for (int c = b + 1; c < 8; ++c)
                for (int d = c + 1; d < 8; ++d) {
                    int v[8] = {0}; 
                    v[a]=v[b]=v[c]=v[d]=2; 
                    put(v);
                }
    
    // 6. Norm²=16: One 3, seven 1's (8 entries)
    for (int p = 0; p < 8; ++p) {
        int v[8] = {1}; v[p] = 3; put(v);
    }
    
    // 7. Norm²=24: Six 2's, two 0's → C(8,6) = 28 entries
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b)
            for (int c = b + 1; c < 8; ++c)
                for (int d = c + 1; d < 8; ++d)
                    for (int e = d + 1; e < 8; ++e)
                        for (int f = e + 1; f < 8; ++f) {
                            int v[8] = {0};
                            v[a]=v[b]=v[c]=v[d]=v[e]=v[f]=2;
                            put(v);
                        }
    
    // 8. Norm²=24: Two 3's, six 1's → C(8,2) = 28 entries
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b) {
            int v[8] = {1}; v[a]=3; v[b]=3; put(v);
        }
    
    // 9. Norm²=24: One 4, two 2's, balanced parity (84 entries)
    for (int p4 = 0; p4 < 8; ++p4) {
        int rem[7], k = 0;
        for (int i = 0; i < 8; ++i)
            if (i != p4) rem[k++] = i;
        
        for (int i = 0; i < 7; ++i)
            for (int j = i + 1; j < 7; ++j)
                if (((p4 + rem[i] + rem[j]) & 1) == 0) {
                    int v[8] = {0};
                    v[p4] = 4; v[rem[i]] = 2; v[rem[j]] = 2;
                    put(v);
                }
    }
}
```

**Total entries**: 1 + 28 + 1 + 8 + 70 + 8 + 28 + 28 + 84 = **256 entries**

Each entry is 8 bytes (one per dimension), stored as `uint8_t[256][8]`.

---

## 5. SWAR Signed8_E8P Decode Primitive

The `signed8_e8p` function converts Gosset shell codes to signed int8 values using SIMD-within-a-register (SWAR) techniques:

```cpp
uint32_t signed8_e8p(uint32_t gx, uint32_t s4) {
    const uint32_t sp = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t nz = ((gx + 0x03030303u) >> 2) & 0x01010101u;
    const uint32_t c  = sp & nz;
    return (gx ^ (c * 0xFFu)) + c;
}
```

**Parameters**:
- `gx`: Packed 4×8-bit magnitude values from codebook
- `s4`: Packed 4×4-bit sign bits (from sign byte)

**Returns**: Packed 4×8-bit signed int8 values

**Algorithm breakdown**:
1. `sp = (s4 * 0x00204081) & 0x01010101`: Broadcast each 4-bit sign to all 8 bits of its byte
2. `nz = ((gx + 0x03030303) >> 2) & 0x01010101`: Detect non-zero magnitudes
3. `c = sp & nz`: Only apply sign where magnitude is non-zero
4. `(gx ^ (c * 0xFF)) + c`: Conditional negation via XOR and addition

**Usage in S2_E8P decode**:
```cpp
// For each 8-weight group:
uint32_t gx_lo = ld32_u16(&codebook[idx][0]);  // First 4 magnitudes
uint32_t gx_hi = ld32_u16(&codebook[idx][4]);  // Last 4 magnitudes

uint32_t sx_lo = signed8_e8p(gx_lo, sign_byte & 0x0F);
uint32_t sx_hi = signed8_e8p(gx_hi, sign_byte >> 4);

// Extract individual int8 values and scale by eff
for (int k = 0; k < 4; ++k) {
    int8_t q_lo = (int8_t)((sx_lo >> (8*k)) & 0xFF);
    int8_t q_hi = (int8_t)((sx_hi >> (8*k)) & 0xFF);
    out[base + k]     = q_lo * eff;
    out[base + 4 + k] = q_hi * eff;
}
```

---

## 6. FWHT-128 Transform

The Fast Walsh-Hadamard Transform (FWHT) is applied to activations before the down projection:

### 6.1 Algorithm

```cpp
void fwht128_inplace(float* x, size_t total_elems) {
    const float inv_sqrt128 = 1.0f / sqrt(128.0f);  // ≈ 0.08838834764831845
    
    for (size_t b = 0; b < total_elems / 128; ++b) {
        float* blk = x + b * 128;
        
        // Butterfly passes: len = 1, 2, 4, ..., 64
        for (size_t len = 1; len < 128; len <<= 1) {
            size_t step = len << 1;
            for (size_t i = 0; i < 128; i += step) {
                for (size_t j = 0; j < len; ++j) {
                    float u = blk[i + j];
                    float v = blk[i + j + len];
                    blk[i + j]       = u + v;
                    blk[i + j + len] = u - v;
                }
            }
        }
        
        // Normalize by 1/sqrt(128)
        for (size_t i = 0; i < 128; ++i) {
            blk[i] *= inv_sqrt128;
        }
    }
}
```

**Properties**:
- **Self-inverse**: FWHT(FWHT(x)) = x (up to numerical precision)
- **Orthogonal**: Preserves inner products
- **Complexity**: O(N log N) instead of O(N²) for naive DFT
- **Normalization**: Divides by √128 ≈ 11.3137 to maintain unit variance

**Constant**: `kNorm128 = 0.08838834764831845f` (= 1/√128)

---

## 7. Q4sBlobHeader Structure (256 bytes)

Each expert blob in VRAM has a 256-byte header prepended:

```cpp
struct alignas(64) Q4sBlobHeader {
    uint32_t magic = 0x31533451;     // "Q4S1" little-endian
    uint8_t  gu_code = 0;            // S_K code for W_gu [2*n_ff, n_embd]
    uint8_t  dn_code = 0;            // S_K code for W_dn [n_embd, n_ff]
    uint16_t flags = 0;              // bit 0: has S_xd prefix
    uint32_t dn_off = 0;             // byte offset of W_dn from body start
    uint32_t body_bytes = 0;         // total body size in bytes
    int32_t  sxd_off = 0;            // byte offset of fp16 S_xd[n_ff], -1 if absent
    uint32_t gu_off = 0;             // byte offset of W_gu from body start
    uint32_t layer = 0;              // layer index
    uint32_t expert = 0;             // expert index
    uint8_t  reserved[224] = {};     // zero-padded to 256 bytes
};
static_assert(sizeof(Q4sBlobHeader) == 256);
```

**Field semantics**:
- `magic`: Always `0x31533451` ("Q4S1") for validation
- `gu_code`: Codec ID (1-8) for gate/up matrix
- `dn_code`: Codec ID (1-8) for down matrix
- `flags`: Bit 0 set = body starts with FP16 S_xd normalization scales
- `dn_off`: Offset to W_dn within the body (relative to blob+256)
- `body_bytes`: Total size of Section 4 slab body
- `sxd_off`: Offset to S_xd array; typically 0 for trunk layers, -1 for MTP.strata
- `gu_off`: Offset to W_gu; equals `2 * n_ff` when sxd_off >= 0, else 0

---

## 8. Expert Body Layout (.strata Section 4)

The expert body follows this layout (16 KiB aligned):

```
Offset  Size        Content
------  ----------  ----------------------------------------
0       2*n_ff      FP16 S_xd[n_ff] normalization scales
                    (only present if flags & kQ4sFlagHasSxd)
                    
2*n_ff  ...         W_gu [2*n_ff, n_embd] in gu_code format
                    Gate rows: 0..n_ff-1
                    Up rows:   n_ff..2*n_ff-1
                    
dn_off  ...         W_dn [n_embd, n_ff] in dn_code format
```

**Gate/Up Interleaving**: 
- Rows are stored **interleaved**: gate row i and up row i are adjacent
- Row 0 = gate[0], Row 1 = up[0], Row 2 = gate[1], Row 3 = up[1], ...
- This allows efficient paired access during SwiGLU computation

**S_xd Normalization**:
- Array of `n_ff` FP16 values
- Used to normalize activations: `act[i] = swiglu(gate[i], up[i]) / S_xd[i]`
- Prevents activation explosion in deep networks

---

## 9. Expert Forward Pass Pipeline

The complete expert computation for one token:

```cpp
void expert_forward(const ExpertSlab& e, int D, int I, 
                   const float* x_rot, float lim, bool post_silu, 
                   bool q8, float* ye, const uint8_t* e8p) {
    // Stage 1: Gate/Up projection
    // gu[2I] = W_gu . x_rot
    std::vector<float> gu(2 * I);
    expert_gu(e, D, I, x_rot, q8, gu.data(), e8p);
    
    // Stage 2: Activation + Normalization + FWHT
    // act[I] = FWHT(swiglu(gu) / S_xd)
    std::vector<float> act(I);
    expert_act(e, I, gu.data(), lim, post_silu, act.data());
    
    // Stage 3: Down projection
    // ye[D] = W_dn . act
    expert_dn(e, D, I, act.data(), q8, ye, e8p);
}
```

### 9.1 Stage 1: Gate/Up Projection (`expert_gu`)

```cpp
void expert_gu(const ExpertSlab& e, int D, int I, 
              const float* x_rot, bool q8, float* gu, 
              const uint8_t* e8p) {
    const int sbb = sb_bytes(e.gu_code);  // superblock bytes
    const uint8_t* W = e.body + 2 * I;    // Skip S_xd
    
    // Optionally quantize input to Q8_1
    std::vector<Q8Block> xq;
    if (q8) {
        xq.resize(D / 64);
        quant_q8(x_rot, xq.data(), D);
    }
    
    // Compute dot product for each row
    for (int r = 0; r < 2 * I; ++r) {
        const uint8_t* row = W + r * (D / 256) * sbb;
        
        if (q8) {
            gu[r] = dot_row_q8(e.gu_code, row, D, xq.data(), e8p);
        } else {
            gu[r] = dot_row(e.gu_code, row, D, x_rot, e8p);
        }
    }
}
```

### 9.2 Stage 2: Activation + Normalization (`expert_act`)

```cpp
void expert_act(const ExpertSlab& e, int I, 
               const float* gu, float lim, bool post_silu, 
               float* act) {
    // Read S_xd normalization scales (FP16 at body start)
    const __half* sxd = reinterpret_cast<const __half*>(e.body);
    
    // Apply SwiGLU and normalize
    for (int i = 0; i < I; ++i) {
        uint16_t h = e.body[2*i] | (e.body[2*i+1] << 8);
        float scale = half_to_float(h);
        
        // SwiGLU: silu(gate) * up (with optional clamping)
        float g = gu[i];
        float u = gu[I + i];
        float swiglu_val = q4_swiglu(g, u, lim, post_silu ? 1 : 0);
        
        // Normalize by S_xd
        act[i] = swiglu_val / scale;
    }
    
    // Apply FWHT-128 transform
    fwht128(act, act, I);
}
```

**SwiGLU Function**:
```cpp
float q4_swiglu(float g, float u, float lim, int post_silu) {
    if (lim > 0.0f) {
        // Clamped variant (Ling-style)
        float gg = post_silu ? fminf(q4_silu(g), lim) : q4_silu(fminf(g, lim));
        return gg * fmaxf(-lim, fminf(u, lim));
    }
    // Plain SiLU * up (Qwen4 style)
    return q4_silu(g) * u;
}

float q4_silu(float x) {
    return x / (1.0f + q4_expf(-x));
}
```

### 9.3 Stage 3: Down Projection (`expert_dn`)

```cpp
void expert_dn(const ExpertSlab& e, int D, int I, 
              const float* act, bool q8, float* ye, 
              const uint8_t* e8p) {
    const int sbb = sb_bytes(e.dn_code);
    const uint8_t* W = e.body + e.dn_off;  // Offset to W_dn
    
    // Optionally quantize activations
    std::vector<Q8Block> aq;
    if (q8) {
        aq.resize(I / 64);
        quant_q8(act, aq.data(), I);
    }
    
    // Compute dot product for each output row
    for (int r = 0; r < D; ++r) {
        const uint8_t* row = W + r * (I / 256) * sbb;
        
        if (q8) {
            ye[r] = dot_row_q8(e.dn_code, row, I, aq.data(), e8p);
        } else {
            ye[r] = dot_row(e.dn_code, row, I, act, e8p);
        }
    }
}
```

---

## 10. Q8_1 Quantization (Optional Fast Path)

For integer-acceleration paths, activations are quantized to Q8_1 format:

### 10.1 Block Structure

```cpp
struct Q8Block {  // 72 bytes total
    int8_t qs[64];   // 64 quantized values
    float d;         // Scale factor (amax / 127)
    float s;         // Sum of quantized values (for bias correction)
};
```

### 10.2 Quantization Algorithm

```cpp
void quant_q8(const float* x, Q8Block* out, int K) {
    // K must be divisible by 64
    const int n_blocks = K / 64;
    
    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = x + b * 64;
        
        // Find absolute maximum
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            amax = max(amax, fabs(xb[i]));
        }
        
        // Compute scale
        float d = amax / 127.0f;
        float inv_d = (d > 0.0f) ? 1.0f / d : 0.0f;
        
        // Quantize with rounding
        int sum = 0;
        for (int i = 0; i < 64; ++i) {
            int q = nearbyint(xb[i] * inv_d);
            q = clamp(q, -127, 127);
            out[b].qs[i] = (int8_t)q;
            sum += q;
        }
        
        out[b].d = d;
        out[b].s = (float)sum;
    }
}
```

### 10.3 Dot Product with Q8_1

```cpp
// For signed codes (1, 7, 8):
// acc += eff * d_x * sum(qw_j * qx_j)

// For unsigned S2..S6_K codes:
// acc += eff * (d_x * sum(qw_j * qx_j) - half * 0.125 * s_x)
```

---

## 11. GPU Kernel Implementation Details

### 11.1 Warp-Level Parallelism

The GPU kernels use warp-level parallelism for efficient decode:

```cpp
// Each warp computes one output row
// Lane l owns weights 8l..8l+7 of each 256-weight superblock

__global__ void k_act(...) {
    int p = blockIdx.x;           // Token/pair index
    int lane = threadIdx.x & 31;  // Lane ID (0..31)
    int b = threadIdx.x >> 5;     // Warp/block index
    
    // Each lane processes 4 consecutive weights
    float v[4];
    for (int i = 0; i < 4; ++i) {
        int e = b * 128 + lane * 4 + i;
        v[i] = swiglu(gu[e], gu[I+e]) / sxd[e];
    }
    
    // FWHT-128 within warp using butterfly reduction
    dk::fwht128_warp(v, lane);
    
    // Store result
    *reinterpret_cast<float4*>(out + p*I + b*128 + lane*4) = 
        make_float4(v[0], v[1], v[2], v[3]);
}
```

### 11.2 Accumulation Order

To ensure bit-exact reproducibility between CPU and GPU:

```cpp
// Per-lane accumulation over superblocks:
float acc = 0.0f;
for (int sb = 0; sb < n_superblocks; ++sb) {
    // Decode 8 weights for this lane
    int8_t q[8] = decode_weights(sb, lane);
    
    // FMA chain: s = fma(q_j, x_j, s)
    float s = 0.0f;
    for (int j = 0; j < 8; ++j) {
        s = fmaf((float)q[j], x[sb*256 + lane*8 + j], s);
    }
    
    // Scale by effective scale and accumulate
    acc = fmaf(eff[lane / 8], s, acc);
}

// Warp-level reduction via XOR butterfly
for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_xor_sync(0xffffffff, acc, offset);
}
```

---

## 12. File Format Summary

### 12.1 .strata Container Structure

```
Offset  Size     Content
------  -------  ----------------------------------------
0       8        Magic: "STRATA\0\x01"
8       4        Flags (v1.2 = 16K pages + mixed codecs)
12      2        Profile ID
14      2        Number of sections (always 6)
16      2        Tile layout ID
18      2        Part index (multi-part files)
20      2        Part count
22      10       Padding
32      384      Section table (6 × 64-byte entries)
416     32       Companion SHA256
448     ...      Zero padding to 16 KiB
```

### 12.2 Section Table Entry (64 bytes)

```cpp
struct StrataSectionEntryV12 {
    uint64_t file_offset;   // 16 KiB-aligned offset
    uint64_t byte_length;   // 16 KiB-aligned length
    uint8_t  sha256[32];    // SHA-256 digest
    uint32_t section_id;    // 0..5
    uint32_t flags;         // Section-specific flags
    uint64_t reserved;      // Unpadded payload size or 0
};
```

### 12.3 Expert Directory Entry (32 bytes)

```cpp
struct StrataExpertEntryV11 {
    uint16_t expert_id;     // 0..n_experts-1
    uint8_t  w1_code_id;    // Codec for W_gu
    uint8_t  w2_code_id;    // Codec for W_dn
    uint16_t cluster_id;    // Page count band
    uint16_t flags;         // bit 0: w1_fwht128, bit 1: w2_fwht128
    uint64_t body_offset;   // Offset relative to Section 4 start
    uint32_t body_bytes;    // Total slab size (16 KiB aligned)
    uint32_t w2_offset;     // 256 B-aligned offset of W_dn inside slab
    uint32_t aux0;          // Megatron physical layer ID
    uint32_t aux1;          // Empirical p_hit (float32 bits)
};
```

---

## 13. Implementation Notes for rustllama

### 13.1 Existing Partial Implementation

The current `rustllama-strata` crate provides:
- ✅ `.strata` file parsing (header, sections, expert directory)
- ✅ S_K codec enum with correct sizes
- ✅ Basic S2_K, S3_K, S4_K, S5_K, S6_K, S8_K decoders
- ✅ S2_E8P decoder with E8P codebook lookup
- ⚠️  S1.5 ternary decoder (placeholder)
- ❌  FWHT-128 transform
- ❌  SwiGLU activation pipeline
- ❌  S_xd normalization
- ❌  Q8_1 quantization path

### 13.2 Required Additions

1. **FWHT-128 implementation** (scalar + SIMD optimized)
2. **SwiGLU activation** with optional clamping
3. **S_xd normalization** reading FP16 scales from expert body
4. **Complete expert forward pass** orchestrating all stages
5. **Q8_1 quantization** for integer acceleration paths
6. **Gate/up de-interleaving** if needed (currently stored interleaved)

### 13.3 Performance Targets

- **Decode throughput**: Match Strata's ~26-35 tok/s on Qwen4-35B-A3B Compact
- **Bit-exactness**: GPU kernels must match CPU reference bit-for-bit
- **Memory efficiency**: Maintain 2-8 bits per weight compression ratios

---

## 14. References

- Source: `C:\Users\mcs\strata-src\engine\include\strata\nemochonk\nemochonk_codecs.hpp`
- Codec ABI: `C:\Users\mcs\strata-src\engine\include\strata\nemochonk\nemochonk_abi.hpp`
- Expert kernels: `C:\Users\mcs\strata-src\engine\src\q4lite\q4_moe.cu`
- CPU reference: `C:\Users\mcs\strata-src\engine\src\q4lite\q4_moe_cpu.cpp`
- Header format: `C:\Users\mcs\strata-src\engine\include\strata\core\q4s_header.hpp`

---

**Document Version**: 1.0  
**Date**: December 29, 2026  
**Author**: Hermes Agent (technical analysis)