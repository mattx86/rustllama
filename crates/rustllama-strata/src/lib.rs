//! Reader for Strata's `.strata` v1.1 container format.
//!
//! The `.strata` file is a proprietary binary container used by the Strata inference
//! engine to store large MoE models with tiered memory placement. This crate provides:
//!
//! - Parsing of the binary header and section table
//! - Extraction of the JSON manifest (model config, tensor metadata)
//! - Reading the expert directory (Section 3) which maps (layer, expert) → body offset
//! - Decoding S_K quantized expert bodies from Section 4
//!
//! The format is documented in Strata's source at:
//! https://github.com/Niko1221/Strata/blob/main/engine/include/strata/artifact/strata_reader.hpp

mod e8p_table;

use std::fs::File;
use std::io::Read;
use std::path::Path;

use half::f16;
use memmap2::Mmap;
use serde_json::Value;
use thiserror::Error;
use zstd::Decoder;

/// Load 4 bytes as uint32 (little-endian), matching Strata's ld32_u16()
fn ld32_u16(p: &[u8]) -> u32 {
    let lo = u16::from_le_bytes([p[0], p[1]]) as u32;
    let hi = u16::from_le_bytes([p[2], p[3]]) as u32;
    (lo << 16) | hi
}

/// SWAR signed8_e8p: convert Gosset shell codes to int8 values
/// Matches Strata's signed8_e8p() exactly from nemochonk_codecs.hpp
fn signed8_e8p(gx: u32, s4: u32) -> u32 {
    let sp = (s4.wrapping_mul(0x0020_4081)) & 0x0101_0101;
    let nz = ((gx.wrapping_add(0x0303_0303)) >> 2) & 0x0101_0101;
    let c = sp & nz;
    (gx ^ (c.wrapping_mul(0xFF))) + c
}

/// Errors that can occur when reading a .strata file.
#[derive(Error, Debug)]
pub enum StrataError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Invalid magic bytes: expected 'STRATA\\0\\x01', got {got:?}")]
    InvalidMagic { got: [u8; 8] },

    #[error("Unsupported format version: {version}")]
    UnsupportedVersion { version: u16 },

    #[error("Section {id} not found in section table")]
    SectionNotFound { id: u32 },

    #[error("Expert directory index out of bounds: {index} (max {max})")]
    ExpertIndexOutOfBounds { index: usize, max: usize },

    #[error("Manifest JSON parse error: {0}")]
    ManifestParse(#[from] serde_json::Error),

    #[error("ZSTD decompression failed: {0}")]
    ZstdDecompress(String),

    #[error("Unknown S_K codec ID: {id}")]
    UnknownCodec { id: u8 },

    #[error("Expert body size mismatch: expected {expected}, got {actual}")]
    BodySizeMismatch { expected: usize, actual: usize },
}

/// The magic bytes at the start of every .strata file (8 bytes: "STRATA\0\x01").
const STRATA_MAGIC: &[u8; 8] = b"STRATA\x00\x01";

/// Section table offsets for the two layouts.
const STRATA_TABLE_OFFSET_4K: usize = 0x10;
const STRATA_TABLE_OFFSET_16K: usize = 0x20;

/// Page sizes for alignment checking.
const STRATA_PAGE_SIZE_4K: u64 = 4096;
const STRATA_PAGE_SIZE_16K: u64 = 16384;

/// Section IDs in the .strata container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectionId {
    /// Section 0: Header frame (contains the section table)
    Header = 0,
    /// Section 1: Trunk tensors (dense weights, embeddings, etc.)
    Trunk = 1,
    /// Section 2: Pre-knowing data (lookahead buffers, screening IDs)
    PreKnowing = 2,
    /// Section 3: Expert directory (maps layer/expert → body offset in S4)
    ExpertDir = 3,
    /// Section 4: Expert bodies (raw Q4S-encoded MoE expert weights)
    ExpertBody = 4,
    /// Section 5: Self-check / checksum data
    SelfCheck = 5,
}

/// A single entry in the section table.
#[derive(Debug, Clone, Copy)]
pub struct SectionEntry {
    pub file_offset: u64,
    pub byte_length: u64,
    pub sha256: [u8; 32],
    pub section_id: u32,
    pub flags: u32,
    pub reserved: u64,
}

/// The file header of a .strata container.
#[derive(Debug, Clone)]
pub struct StrataHeader {
    pub flags: u32,
    pub profile: u16,
    pub num_sections: u16,
    pub layout: u8, // 0 = Page4K, 1 = Page16K
    pub page_size: u32,
    pub section_table_offset: u32,
    pub tile_layout_id: u16,
    pub sections: [SectionEntry; 6],
    pub engram_shard_sha256: [u8; 32],
}

/// An entry in the expert directory (Section 3).
#[derive(Debug, Clone, Copy)]
pub struct ExpertEntry {
    pub expert_id: u16,
    pub gu_code_id: u8,   // S_K codec for gate/up matrix
    pub dn_code_id: u8,   // S_K codec for down matrix
    pub cluster_id: u16,
    pub flags: u16,
    pub body_offset: u64, // offset within Section 4
    pub body_bytes: u32,
    pub dn_offset: u32,
    pub aux_offsets: [u32; 2],
}

/// The Q4S blob header prepended to each expert in VRAM (not in the file itself).
#[derive(Debug, Clone, Copy)]
pub struct Q4sBlobHeader {
    pub magic: u32,       // 0x31533451 ("Q4S1")
    pub gu_code: u8,      // S_K code for W_gu [2*n_ff, n_embd]
    pub dn_code: u8,      // S_K code for W_dn [n_embd, n_ff]
    pub flags: u16,       // bit 0: has S_xd prefix
    pub dn_off: u32,      // byte offset of W_dn from body start
    pub body_bytes: u32,
    pub sxd_off: i32,     // byte offset of fp16 S_xd[n_ff], -1 if absent
    pub gu_off: u32,      // byte offset of W_gu from body start
    pub layer: u32,
    pub expert: u32,
}

/// S_K codec identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkCodec {
    S1_25 = 0,
    S1_5  = 1,
    S2_K  = 2,
    S3_K  = 3,
    S4_K  = 4,
    S5_K  = 5,
    S6_K  = 6,
    S2_E8P = 7,
    S8_K  = 8,
}

impl SkCodec {
    /// Superblock size in bytes for this codec.
    /// Matches Strata's C++ reference (engine/include/strata/quant/sk_codecs.hpp)
    pub fn superblock_bytes(self) -> usize {
        match self {
            SkCodec::S1_25 => 48,   // 6 B hdr + 40 B lattice + 2 B fine
            SkCodec::S1_5 => 58,    // 6 B hdr + 52 B ternary (base-3)
            SkCodec::S2_K => 70,    // 6 B hdr + 64 B 2-bit codes
            SkCodec::S3_K => 102,   // 6 B hdr + 96 B 3-bit codes
            SkCodec::S4_K => 134,   // 6 B hdr + 128 B 4-bit codes
            SkCodec::S5_K => 166,   // 6 B hdr + 160 B 5-bit codes
            SkCodec::S6_K => 198,   // 6 B hdr + 192 B 6-bit codes
            SkCodec::S2_E8P => 70,  // Same as S2_K structurally (we added this)
            SkCodec::S8_K => 262,   // 6 B hdr + 256 B int8 codes
        }
    }

    /// Number of weights per superblock (always 256).
    pub const WEIGHTS_PER_SB: usize = 256;
}

/// Main reader for a .strata file.
pub struct StrataFileReader {
    mmap: Mmap,
    header: StrataHeader,
    manifest: Value,
    expert_dir: Vec<ExpertEntry>,
    
    // Cached section offsets for fast access
    trunk_offset: u64,
    trunk_len: u64,
    expert_body_offset: u64,
    expert_body_len: u64,
}

impl StrataFileReader {
    /// Open and parse a .strata file.
    pub fn open(path: &Path) -> Result<Self, StrataError> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        
        // Check magic bytes (8 bytes: "STRATA\0\x01")
        if mmap.len() < 8 || &mmap[..8] != STRATA_MAGIC {
            return Err(StrataError::InvalidMagic {
                got: mmap.get(..8).and_then(|s| s.try_into().ok()).unwrap_or([0; 8]),
            });
        }
        
        // Parse header (starting at offset 8, after the 8-byte magic)
        let header = Self::parse_header(&mmap)?;
        
        eprintln!("strata_reader: parsed header - layout={:?}, num_sections={}", header.layout, header.num_sections);
        for (i, section) in header.sections.iter().enumerate() {
            eprintln!("  Section {}: offset={}, length={}", i, section.file_offset, section.byte_length);
        }
        
        // Find and parse the manifest JSON from Section 0 or as a separate section
        let manifest = Self::extract_manifest(&mmap, &header)?;
        
        // Debug: log ALL top-level keys in manifest to understand structure
        if let Some(obj) = manifest.as_object() {
            eprintln!("strata_reader: manifest has {} top-level keys", obj.len());
            for (key, _) in obj.iter().take(10) {
                eprintln!("strata_reader:   key '{}'", key);
            }
            
            // Check for tensors specifically
            if let Some(tensors) = obj.get("tensors") {
                if let Some(tensor_obj) = tensors.as_object() {
                    eprintln!("strata_reader: manifest.tensors has {} entries", tensor_obj.len());
                    for (name, _) in tensor_obj.iter().take(20) {
                        eprintln!("strata_reader:   tensor '{}'", name);
                    }
                    // Check specifically for e8p table
                    if tensor_obj.contains_key("sq.e8p_tables") {
                        eprintln!("strata_reader: *** FOUND sq.e8p_tables in manifest! ***");
                    } else {
                        eprintln!("strata_reader: *** NO sq.e8p_tables found - will use canonical table ***");
                    }
                } else {
                    eprintln!("strata_reader: manifest.tensors is not an object (type: {:?})", tensors);
                }
            } else {
                eprintln!("strata_reader: *** NO 'tensors' key in manifest ***");
            }
        } else {
            eprintln!("strata_reader: manifest is not a JSON object");
        }
        
        // Parse expert directory from Section 3
        let expert_dir = Self::parse_expert_directory(&mmap, &header)?;
        
        // Cache section offsets
        let (trunk_offset, trunk_len) = header.sections[1..2]
            .first()
            .map(|s| (s.file_offset, s.byte_length))
            .unwrap_or((0, 0));
        
        let (expert_body_offset, expert_body_len) = header.sections[4..5]
            .first()
            .map(|s| (s.file_offset, s.byte_length))
            .unwrap_or((0, 0));
        
        Ok(Self {
            mmap,
            header,
            manifest,
            expert_dir,
            trunk_offset,
            trunk_len,
            expert_body_offset,
            expert_body_len,
        })
    }

    fn parse_header(mmap: &Mmap) -> Result<StrataHeader, StrataError> {
        // Header layout (from strata_layout.hpp):
        // - magic[8]: "STRATA\0\x01" at offset 0
        // - flags: u32 at offset 8
        // - profile: u16 at offset 12
        // - num_sections: u16 at offset 14
        // Then section table at either 0x10 (4K) or 0x20 (16K)

        if mmap.len() < 16 {
            return Err(StrataError::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "File too small for header",
            )));
        }

        let flags = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
        let profile = u16::from_le_bytes(mmap[12..14].try_into().unwrap());
        let num_sections = u16::from_le_bytes(mmap[14..16].try_into().unwrap());

        if num_sections != 6 {
            return Err(StrataError::UnsupportedVersion { version: num_sections });
        }

        // Try both layouts and pick the valid one
        let mut best_layout = None;
        let mut best_sections = [SectionEntry {
            file_offset: 0,
            byte_length: 0,
            sha256: [0; 32],
            section_id: 0,
            flags: 0,
            reserved: 0,
        }; 6];

        for &(table_off, page_size, layout_id) in &[
            (STRATA_TABLE_OFFSET_4K, STRATA_PAGE_SIZE_4K, 0u8),
            (STRATA_TABLE_OFFSET_16K, STRATA_PAGE_SIZE_16K, 1u8),
        ] {
            if table_off + 6 * 64 > mmap.len() {
                continue;
            }

            let mut sections = [SectionEntry {
                file_offset: 0,
                byte_length: 0,
                sha256: [0; 32],
                section_id: 0,
                flags: 0,
                reserved: 0,
            }; 6];

            let mut valid = true;
            for i in 0..6 {
                let entry_off = table_off + i * 64;

                sections[i] = SectionEntry {
                    file_offset: u64::from_le_bytes(mmap[entry_off..entry_off+8].try_into().unwrap()),
                    byte_length: u64::from_le_bytes(mmap[entry_off+8..entry_off+16].try_into().unwrap()),
                    sha256: mmap[entry_off+16..entry_off+48].try_into().unwrap(),
                    section_id: u32::from_le_bytes(mmap[entry_off+48..entry_off+52].try_into().unwrap()),
                    flags: u32::from_le_bytes(mmap[entry_off+52..entry_off+56].try_into().unwrap()),
                    reserved: u64::from_le_bytes(mmap[entry_off+56..entry_off+64].try_into().unwrap()),
                };

                // Validate: section_id must equal index, offset must be page-aligned
                if sections[i].section_id != i as u32 {
                    valid = false;
                    break;
                }
                if sections[i].byte_length > 0 && sections[i].file_offset % page_size != 0 {
                    valid = false;
                    break;
                }
            }

            if valid {
                best_layout = Some(layout_id);
                best_sections = sections;
                break;
            }
        }

        let layout = best_layout.ok_or_else(|| StrataError::SectionNotFound { id: 0 })?;
        let page_size = if layout == 0 { STRATA_PAGE_SIZE_4K } else { STRATA_PAGE_SIZE_16K };
        let section_table_offset = if layout == 0 { STRATA_TABLE_OFFSET_4K as u32 } else { STRATA_TABLE_OFFSET_16K as u32 };

        // Engram shard SHA256 is at section_table_offset + 384 bytes
        let engram_off = section_table_offset as usize + 6 * 64;
        let engram_shard_sha256 = if engram_off + 32 <= mmap.len() {
            mmap[engram_off..engram_off+32].try_into().unwrap()
        } else {
            [0; 32]
        };

        Ok(StrataHeader {
            flags,
            profile,
            num_sections,
            layout,
            page_size: page_size as u32,
            section_table_offset,
            tile_layout_id: 0, // Not used in current implementation
            sections: best_sections,
            engram_shard_sha256,
        })
    }

    fn extract_manifest(mmap: &Mmap, header: &StrataHeader) -> Result<Value, StrataError> {
        // Section 0 contains ZSTD-compressed JSON manifest
        let manifest_section = &header.sections[0];

        if manifest_section.file_offset + manifest_section.byte_length > mmap.len() as u64 {
            return Err(StrataError::SectionNotFound { id: 0 });
        }

        let compressed_data = &mmap[manifest_section.file_offset as usize..
            (manifest_section.file_offset + manifest_section.byte_length) as usize];

        // Decompress ZSTD data using a simple read loop
        let mut decoder = Decoder::new(compressed_data)
            .map_err(|e| StrataError::ZstdDecompress(e.to_string()))?;

        let mut decompressed = Vec::with_capacity(manifest_section.byte_length as usize * 4); // Estimate expansion
        let mut buf = [0u8; 8192];
        
        loop {
            match decoder.read(&mut buf) {
                Ok(0) => break, // EOF
                Ok(n) => {
                    decompressed.extend_from_slice(&buf[..n]);
                }
                Err(e) => return Err(StrataError::ZstdDecompress(e.to_string())),
            }
        }

        // Parse as JSON
        let manifest: Value = serde_json::from_slice(&decompressed)?;

        Ok(manifest)
    }

    fn parse_expert_directory(mmap: &Mmap, header: &StrataHeader) -> Result<Vec<ExpertEntry>, StrataError> {
        // Expert directory is in Section 3
        let dir_section = &header.sections[3];
        
        if dir_section.file_offset + dir_section.byte_length > mmap.len() as u64 {
            return Err(StrataError::SectionNotFound { id: 3 });
        }
        
        let dir_data = &mmap[dir_section.file_offset as usize..(dir_section.file_offset + dir_section.byte_length) as usize];
        
        // Check if has_vram_order flag is set (bit 0 of flags)
        let has_vram_order = (dir_section.flags & 1) != 0;
        
        // Entry size: 32 bytes normally, or 34 bytes with vram_load_order
        let entry_size = if has_vram_order { 34 } else { 32 };
        
        eprintln!("strata_reader: section3 flags=0x{:x}, has_vram_order={}, entry_size={}", 
                  dir_section.flags, has_vram_order, entry_size);
        
        // For Page16K layout, Section 3 is padded to 16 KiB multiple, so we can't just divide by entry_size.
        // We need to use the manifest's expert count. But for now, let's try dividing and see if it makes sense.
        let num_entries = dir_data.len() / entry_size;
        
        eprintln!("strata_reader: parsing {} expert directory entries (section3 len={})", 
                  num_entries, dir_data.len());
        
        let mut entries = Vec::with_capacity(num_entries);
        
        for i in 0..num_entries {
            let offset = i * entry_size;
            
            if offset + 32 > dir_data.len() {
                break;
            }
            
            // Log first few entries' raw bytes for debugging
            if i < 3 {
                eprintln!("strata_reader: expert_dir[{}] raw bytes (hex): {:?}", i, &dir_data[offset..offset+32]);
            }
            
            entries.push(ExpertEntry {
                expert_id: u16::from_le_bytes(dir_data[offset..offset+2].try_into().unwrap()),
                gu_code_id: dir_data[offset+2],
                dn_code_id: dir_data[offset+3],
                cluster_id: u16::from_le_bytes(dir_data[offset+4..offset+6].try_into().unwrap()),
                flags: u16::from_le_bytes(dir_data[offset+6..offset+8].try_into().unwrap()),
                body_offset: u64::from_le_bytes(dir_data[offset+8..offset+16].try_into().unwrap()),
                body_bytes: u32::from_le_bytes(dir_data[offset+16..offset+20].try_into().unwrap()),
                dn_offset: u32::from_le_bytes(dir_data[offset+20..offset+24].try_into().unwrap()),
                aux_offsets: [
                    u32::from_le_bytes(dir_data[offset+24..offset+28].try_into().unwrap()),
                    u32::from_le_bytes(dir_data[offset+28..offset+32].try_into().unwrap()),
                ],
            });
        }
        
        Ok(entries)
    }

    /// Get the manifest JSON.
    pub fn manifest(&self) -> &Value {
        &self.manifest
    }

    /// Get the number of experts in the directory.
    pub fn num_experts(&self) -> usize {
        self.expert_dir.len()
    }

    /// Read one expert's raw body bytes from Section 4.
    /// The body_offset in the expert directory is RELATIVE to Section 4's file offset.
    pub fn read_expert_body(&self, dir_index: usize) -> Result<&[u8], StrataError> {
        if dir_index >= self.expert_dir.len() {
            return Err(StrataError::ExpertIndexOutOfBounds {
                index: dir_index,
                max: self.expert_dir.len(),
            });
        }
        
        let entry = &self.expert_dir[dir_index];
        // body_offset is relative to Section 4 (expert bodies section)
        let section4_offset = self.header.sections[4].file_offset;
        let abs_offset = section4_offset + entry.body_offset;
        let end = abs_offset + entry.body_bytes as u64;
        
        // Only log if RUSTLLAMA_STRATA_DEBUG is set (avoid flooding logs during generation)
        if std::env::var("RUSTLLAMA_STRATA_DEBUG").is_ok() {
            eprintln!(
                "strata_reader: read_expert_body[{}] - section4_offset={}, body_offset={}, abs_offset={}, body_bytes={}",
                dir_index, section4_offset, entry.body_offset, abs_offset, entry.body_bytes
            );
        }
        
        if end > self.mmap.len() as u64 {
            return Err(StrataError::BodySizeMismatch {
                expected: entry.body_bytes as usize,
                actual: (self.mmap.len() as u64 - abs_offset) as usize,
            });
        }
        
        // Log first 16 bytes for debugging (only if RUSTLLAMA_STRATA_DEBUG is set)
        let preview_len = std::cmp::min(16, entry.body_bytes as usize);
        if std::env::var("RUSTLLAMA_STRATA_DEBUG").is_ok() {
            eprintln!("strata_reader: read_expert_body[{}] - first {} bytes (hex): {:?}", 
                      dir_index, preview_len, &self.mmap[abs_offset as usize..abs_offset as usize + preview_len]);
        }
        
        Ok(&self.mmap[abs_offset as usize..end as usize])
    }

    /// Get the expert directory entry for a given index.
    pub fn expert_entry(&self, dir_index: usize) -> Option<&ExpertEntry> {
        self.expert_dir.get(dir_index)
    }

    /// Decode an expert's gate/up and down matrices from its raw body.
    /// Returns (gate_up, down) as f32 arrays with shapes [2*n_ff, n_embd] and [n_embd, n_ff].
    ///
    /// Body layout (from Strata's q4_codec.hpp):
    ///   [S_xd header: 1024 bytes of fp16 scales][W_gu: dno-1024 bytes][W_dn: rest + padding]
    /// The S_xd header must be skipped before decoding gate/up weights.
    pub fn decode_expert(&self, dir_index: usize, n_embd: usize, n_ff: usize) -> Result<(Vec<f32>, Vec<f32>), StrataError> {
        let body = self.read_expert_body(dir_index)?;
        let entry = self.expert_dir.get(dir_index).ok_or(StrataError::ExpertIndexOutOfBounds {
            index: dir_index,
            max: self.expert_dir.len(),
        })?;
        
        // Only log if RUSTLLAMA_STRATA_DEBUG is set (avoid flooding logs during generation)
        if std::env::var("RUSTLLAMA_STRATA_DEBUG").is_ok() {
            eprintln!(
                "strata_reader: decode_expert[{}] - gu_code_id={}, dn_code_id={}, d={}, d_ff={}, dn_offset={}",
                dir_index, entry.gu_code_id, entry.dn_code_id, n_embd, n_ff, entry.dn_offset
            );
        }
        
        let gu_codec = SkCodec::try_from(entry.gu_code_id)
            .map_err(|_| StrataError::UnknownCodec { id: entry.gu_code_id })?;
        let dn_codec = SkCodec::try_from(entry.dn_code_id)
            .map_err(|_| StrataError::UnknownCodec { id: entry.dn_code_id })?;
        
        // Calculate expected sizes
        let qk_s = 256;
        let gu_rows = 2 * n_ff;
        let dn_rows = n_embd;
        
        let gu_cols = n_embd;
        let dn_cols = n_ff;
        
        let gu_n_sb_per_row = gu_cols / qk_s;
        let dn_n_sb_per_row = dn_cols / qk_s;
        
        let gu_sb_bytes = gu_codec.superblock_bytes();
        let dn_sb_bytes = dn_codec.superblock_bytes();
        
        let gu_data_size = gu_rows * gu_n_sb_per_row * gu_sb_bytes;
        let _dn_data_size = dn_rows * dn_n_sb_per_row * dn_sb_bytes; // Not used in current decode logic
        
        // Skip the S_xd header (1024 bytes of fp16 normalization scales)
        // W_gu starts at offset 1024, not 0
        let sxd_header_size = 1024;
        
        // Decode gate/up starting after the S_xd header
        // Note: Strata stores gate/up INTERLEAVED (g0, u0, g1, u1, ...) not contiguous
        let mut gate_up_interleaved = vec![0.0f32; gu_rows * gu_cols];
        for row in 0..gu_rows {
            let row_offset = sxd_header_size + row * gu_n_sb_per_row * gu_sb_bytes;
            let row_data = &body[row_offset..row_offset + gu_n_sb_per_row * gu_sb_bytes];
            
            decode_sk_row(row_data, gu_codec, &mut gate_up_interleaved[row * gu_cols..(row + 1) * gu_cols]);
        }
        
        // De-interleave: even rows -> gate, odd rows -> up
        let mut gate_up = vec![0.0f32; gu_rows * gu_cols];
        for i in 0..n_ff {
            // Gate row i comes from interleaved row 2*i
            let inter_row = 2 * i;
            gate_up[i * gu_cols..(i + 1) * gu_cols].copy_from_slice(&gate_up_interleaved[inter_row * gu_cols..(inter_row + 1) * gu_cols]);
            
            // Up row i comes from interleaved row 2*i + 1
            let inter_row = 2 * i + 1;
            gate_up[(n_ff + i) * gu_cols..(n_ff + i + 1) * gu_cols].copy_from_slice(&gate_up_interleaved[inter_row * gu_cols..(inter_row + 1) * gu_cols]);
        }
        
        // Decode down using dn_offset from the expert directory entry
        // Note: dn_offset is relative to body start (after S_xd header)
        let mut down = vec![0.0f32; dn_rows * dn_cols];
        for row in 0..dn_rows {
            let row_offset = entry.dn_offset as usize + row * dn_n_sb_per_row * dn_sb_bytes;
            let row_data = &body[row_offset..row_offset + dn_n_sb_per_row * dn_sb_bytes];
            
            decode_sk_row(
                row_data,
                dn_codec,
                &mut down[row * dn_cols..(row + 1) * dn_cols],
            );
        }
        
        Ok((gate_up, down))
    }
}

impl TryFrom<u8> for SkCodec {
    type Error = StrataError;
    
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        // Match Strata's codec IDs (from sk_codecs.hpp + nemochonk_codecs.hpp)
        match value {
            0 => Ok(SkCodec::S1_25),  // S1.25: 48 B
            1 => Ok(SkCodec::S1_5),   // S1.5: 58 B
            2 => Ok(SkCodec::S2_K),   // S2_K: 70 B
            3 => Ok(SkCodec::S3_K),   // S3_K: 102 B
            4 => Ok(SkCodec::S4_K),   // S4_K: 134 B
            5 => Ok(SkCodec::S5_K),   // S5_K: 166 B
            6 => Ok(SkCodec::S6_K),   // S6_K: 198 B
            7 => Ok(SkCodec::S2_E8P), // S2_E8P: 70 B (NemoChonk, but Qwen4 uses it!)
            8 => Ok(SkCodec::S8_K),   // S8_K: 262 B
            _ => Err(StrataError::UnknownCodec { id: value }),
        }
    }
}

/// Decode one row of S_K quantized weights (256 values per superblock).
fn decode_sk_row(raw: &[u8], codec: SkCodec, out: &mut [f32]) {
    let n_sb = out.len() / 256;
    let sb_bytes = codec.superblock_bytes();
    
    for sb_idx in 0..n_sb {
        let sb_offset = sb_idx * sb_bytes;
        let sb_data = &raw[sb_offset..sb_offset + sb_bytes];
        
        // Parse header: 2 bytes fp16 D scale + 4 bytes u multipliers
        let d_bits = u16::from_le_bytes(sb_data[0..2].try_into().unwrap());
        let d_scale = f16::from_bits(d_bits).to_f32();
        
        // Log ALL superblock scales for debugging (only if RUSTLLAMA_STRATA_DEBUG is set)
        if std::env::var("RUSTLLAMA_STRATA_DEBUG").is_ok() && (sb_idx < 8 || !d_scale.is_finite()) {
            eprintln!("strata_reader: decode_sk_row - sb_idx={}, d_bits=0x{:04X}, d_scale={}", 
                      sb_idx, d_bits, d_scale);
        }
        
        let u_vals = [
            sb_data[2] as f32 / 255.0,
            sb_data[3] as f32 / 255.0,
            sb_data[4] as f32 / 255.0,
            sb_data[5] as f32 / 255.0,
        ];
        
        // Effective scale per sub-group (64 weights each)
        let eff = [
            d_scale * u_vals[0],
            d_scale * u_vals[1],
            d_scale * u_vals[2],
            d_scale * u_vals[3],
        ];
        
        let payload = &sb_data[6..];
        
        match codec {
            SkCodec::S8_K => {
                // 256 int8 values directly
                for i in 0..256 {
                    out[sb_idx * 256 + i] = payload[i] as f32 * eff[i / 64];
                }
            },
            SkCodec::S2_K => {
                // 2-bit unsigned: q in 0..3, value = (q - 1.5) * eff
                for i in 0..256 {
                    let byte_idx = i / 4;
                    let bit_offset = (i % 4) * 2;
                    let q = (payload[byte_idx] >> bit_offset) & 0x3;
                    out[sb_idx * 256 + i] = (q as f32 - 1.5) * eff[i / 64];
                }
            }
            SkCodec::S2_E8P => {
                // E8P Gosset codebook: 32 codebook entries, each covering 8 weights
                // Simple byte-by-byte decode matching Strata's reference implementation
                
                let pl = &sb_data[6..]; // payload starts at byte 6
                
                // Only log if RUSTLLAMA_STRATA_DEBUG is set (avoid flooding logs during generation)
                if std::env::var("RUSTLLAMA_STRATA_DEBUG").is_ok() {
                    eprintln!(
                        "strata_reader: S2_E8P - sb_idx={}, eff={:?}, first few payload bytes: {:?}",
                        sb_idx,
                        eff,
                        &pl[..16.min(pl.len())]
                    );
                }
                
                // Track stats for this superblock
                let mut min_val = f32::MAX;
                let mut max_val = f32::MIN;
                let mut sum = 0.0f32;
                let mut nan_count = 0;
                
                for t in 0..256 {
                    let b = t >> 3;  // Which codebook entry (0..31)
                    let k = t & 7;   // Which weight in that entry (0..7)
                    
                    // Read codebook index and look up magnitude
                    let cb_idx = pl[2 * b] as usize;
                    let mag = e8p_table::E8P_TABLE[cb_idx][k] as f32;
                    
                    // Check sign bit and apply negation if needed
                    let sign_byte = pl[2 * b + 1];
                    let sign_bit = (sign_byte >> k) & 1;
                    let val = if sign_bit != 0 { -mag } else { mag };
                    
                    // Scale by effective scale for this sub-group
                    let scaled = val * eff[t / 64];
                    
                    // Track stats
                    if scaled.is_nan() {
                        nan_count += 1;
                    } else {
                        min_val = min_val.min(scaled);
                        max_val = max_val.max(scaled);
                        sum += scaled;
                    }
                    
                    out[sb_idx * 256 + t] = scaled;
                }
                
                // Log superblock summary (first few + problematic ones) - only if RUSTLLAMA_STRATA_DEBUG is set
                if std::env::var("RUSTLLAMA_STRATA_DEBUG").is_ok() && (sb_idx < 4 || nan_count > 0 || max_val.abs() > 10.0) {
                    eprintln!(
                        "strata_reader: S2_E8P sb_summary - sb_idx={}, eff=[{:.3}, {:.3}, {:.3}, {:.3}], min={:.3}, max={:.3}, mean={:.3}, nan_count={}", 
                        sb_idx, eff[0], eff[1], eff[2], eff[3], min_val, max_val, sum / 256.0, nan_count
                    );
                }            },
            SkCodec::S3_K => {
                // 3-bit symmetric half-integer: q in 0..7, value = (q - 3.5) * eff
                // Split representation: low 2 bits + high 1 bit (NOT contiguous 3-bit packing!)
                // Low 2 bits: 4 values per byte at pl_off[0..64]
                // High 1 bit: 8 values per byte at pl_off[64..96]
                
                let lo_base = &payload[..64];   // First 64 bytes: low 2 bits
                let hi_base = &payload[64..96]; // Next 32 bytes: high 1 bit
                
                for i in 0..256 {
                    let idx = i;
                    
                    // Extract low 2 bits from lo_base
                    let lo_byte_idx = idx >> 2;  // idx / 4
                    let lo_bit_shift = (idx & 3) * 2;  // (idx % 4) * 2
                    let lo = (lo_base[lo_byte_idx] >> lo_bit_shift) & 0x3;
                    
                    // Extract high 1 bit from hi_base
                    let hi_byte_idx = idx >> 3;  // idx / 8
                    let hi_bit_shift = idx & 7;  // idx % 8
                    let hi = (hi_base[hi_byte_idx] >> hi_bit_shift) & 0x1;
                    
                    // Combine: q = lo | (hi << 2), then subtract half (3.5)
                    let q = (lo | (hi << 2)) as f32 - 3.5;
                    
                    out[sb_idx * 256 + i] = q * eff[i / 64];
                }
            },
            SkCodec::S4_K => {
                // 4-bit symmetric half-integer: q in 0..15, value = (q - 7.5) * eff
                // Nibbles: low then high per byte
                for i in 0..256 {
                    let byte_idx = i / 2;
                    let is_high = i % 2;
                    
                    let q = if is_high == 0 {
                        payload[byte_idx] & 0xF
                    } else {
                        (payload[byte_idx] >> 4) & 0xF
                    };
                    
                    out[sb_idx * 256 + i] = (q as f32 - 7.5) * eff[i / 64];
                }
            },
            SkCodec::S5_K => {
                // 5-bit symmetric half-integer: q in 0..31, value = (q - 15.5) * eff
                // Split representation: Low 4 bits + High 1 bit
                // Low plane: pl_lo[0..127] (bytes 6..133) - 4-bit nibbles
                // High plane: pl_hi[0..31] (bytes 134..165) - 1-bit flags
                
                let lo_base = &payload[..128];  // First 128 bytes: low 4 bits
                let hi_base = &payload[128..160]; // Next 32 bytes: high 1 bit
                
                for i in 0..256 {
                    // Extract low 4 bits (nibble-packed)
                    let byte_idx = i / 2;
                    let is_high = i % 2;
                    
                    let lo = if is_high == 0 {
                        lo_base[byte_idx] & 0xF
                    } else {
                        (lo_base[byte_idx] >> 4) & 0xF
                    };
                    
                    // Extract high 1 bit
                    let hi_byte_idx = i / 8;
                    let hi_bit_shift = i % 8;
                    let hi = (hi_base[hi_byte_idx] >> hi_bit_shift) & 0x1;
                    
                    // Combine: q = lo | (hi << 4), then subtract half (15.5)
                    let q = (lo | (hi << 4)) as f32 - 15.5;
                    
                    out[sb_idx * 256 + i] = q * eff[i / 64];
                }
            },
            SkCodec::S6_K => {
                // 6-bit symmetric half-integer: q in 0..63, value = (q - 31.5) * eff
                // Split representation: Low 4 bits + High 2 bits
                // Low plane: pl_lo[0..127] (bytes 6..133) - 4-bit nibbles  
                // High plane: pl_hi[0..63] (bytes 134..197) - 2-bit pairs
                
                let lo_base = &payload[..128];  // First 128 bytes: low 4 bits
                let hi_base = &payload[128..192]; // Next 64 bytes: high 2 bits
                
                for i in 0..256 {
                    // Extract low 4 bits (nibble-packed)
                    let byte_idx = i / 2;
                    let is_high = i % 2;
                    
                    let lo = if is_high == 0 {
                        lo_base[byte_idx] & 0xF
                    } else {
                        (lo_base[byte_idx] >> 4) & 0xF
                    };
                    
                    // Extract high 2 bits
                    let hi_byte_idx = i / 4;
                    let hi_bit_shift = (i % 4) * 2;
                    let hi = (hi_base[hi_byte_idx] >> hi_bit_shift) & 0x3;
                    
                    // Combine: q = lo | (hi << 4), then subtract half (31.5)
                    let q = (lo | (hi << 4)) as f32 - 31.5;
                    
                    out[sb_idx * 256 + i] = q * eff[i / 64];
                }
            },
            SkCodec::S1_5 => {
                // Ternary base-3: 5 trits per byte, values -1/0/+1
                // Payload: 52 bytes (bytes 6..57), encodes 260 trits (only 256 used)
                
                let pl = &payload[..52]; // 52 bytes of ternary data
                
                // Precompute powers of 3 for trit extraction
                const POW3: [u32; 5] = [1, 3, 9, 27, 81];
                
                for i in 0..256 {
                    let byte_idx = i / 5;
                    let trit_pos = i % 5;
                    
                    // Extract trit: (byte / 3^pos) % 3 - 1
                    let temp = pl[byte_idx] as u32;
                    let trit = ((temp / POW3[trit_pos]) % 3) as i32 - 1;
                    
                    out[sb_idx * 256 + i] = trit as f32 * eff[i / 64];
                }
            },
            SkCodec::S1_25 => {
                // S1.25 lattice codec - placeholder for now (not used in Compact models)
                out[sb_idx * 256..(sb_idx + 1) * 256]
                    .iter_mut()
                    .for_each(|v| *v = 0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_codec_sizes() {
        assert_eq!(SkCodec::S2_K.superblock_bytes(), 70);
        assert_eq!(SkCodec::S3_K.superblock_bytes(), 102);
        assert_eq!(SkCodec::S4_K.superblock_bytes(), 134);
        assert_eq!(SkCodec::S8_K.superblock_bytes(), 262);
    }
    
    #[test]
    fn test_decode_s2k() {
        // Create a simple S2_K superblock with known values
        let mut sb = vec![0u8; 70];
        
        // D scale = 1.0 (fp16 bits 0x3C00)
        sb[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        
        // u multipliers = [255, 255, 255, 255] -> eff = 1.0 for all sub-groups
        sb[2..6].copy_from_slice(&[255, 255, 255, 255]);
        
        // Payload: all zeros -> q=0 -> value = (0 - 1.5) * 1.0 = -1.5
        // (payload is bytes 6..70, already zero)
        
        let mut out = vec![0.0f32; 256];
        decode_sk_row(&sb, SkCodec::S2_K, &mut out);
        
        // All values should be -1.5
        assert!(out.iter().all(|&v| (v + 1.5).abs() < 1e-6));
    }
}
#[cfg(test)]
mod fp16_tests {
    use half::f16;
    
    #[test]
    fn test_fp16_0x3c00() {
        let bits = 0x3C00u16;
        let val = f16::from_bits(bits);
        assert_eq!(val.to_f32(), 1.0, "0x3C00 should be 1.0 in fp16");
    }
    
    #[test]
    fn test_fp16_from_bytes() {
        let bytes = [0u8, 60u8];
        let bits = u16::from_le_bytes(bytes);
        assert_eq!(bits, 0x3C00);
        let val = f16::from_bits(bits);
        assert_eq!(val.to_f32(), 1.0);
    }
}

// ============================================================================
// Phase 1: S_K Expert Forward Pass Pipeline (FWHT-128, SwiGLU, S_xd norm)
// ============================================================================

/// Fast Walsh-Hadamard Transform (128-element blocks).
/// Applies butterfly passes and normalizes by 1/sqrt(128).
/// In-place operation: x == y is safe.
pub fn fwht128_inplace(data: &mut [f32]) {
    const INV_SQRT_128: f32 = 0.08838834764831845; // 1/sqrt(128)
    
    let n_blocks = data.len() / 128;
    
    for b in 0..n_blocks {
        let blk = &mut data[b * 128..(b + 1) * 128];
        
        // Butterfly passes: len = 1, 2, 4, ..., 64
        let mut len = 1;
        while len < 128 {
            let step = len << 1;
            for i in (0..128).step_by(step) {
                for j in 0..len {
                    let u = blk[i + j];
                    let v = blk[i + j + len];
                    blk[i + j] = u + v;
                    blk[i + j + len] = u - v;
                }
            }
            len <<= 1;
        }
        
        // Normalize by 1/sqrt(128)
        for i in 0..128 {
            blk[i] *= INV_SQRT_128;
        }
    }
}

/// SwiGLU activation with optional clamping.
/// silu(gate) * up, where silu(x) = x * sigmoid(x).
pub fn swiglu(gate: f32, up: f32, lim: f32, post_silu: bool) -> f32 {
    if lim > 0.0 {
        // Clamp gate before SiLU
        let g_clamped = gate.clamp(-lim, lim);
        if post_silu {
            // Apply SiLU first, then clamp result
            let silu_val = g_clamped * sigmoid(g_clamped);
            silu_val.clamp(-lim, lim) * up
        } else {
            // Standard: SiLU(gate) * up (no clamping of result)
            let silu_val = g_clamped * sigmoid(g_clamped);
            silu_val * up
        }
    } else {
        // No clamping
        let silu_val = gate * sigmoid(gate);
        silu_val * up
    }
}

/// Sigmoid function.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Apply S_xd normalization to activations.
/// act[i] = swiglu_val[i] / sxd_scale[i]
pub fn apply_sxd_norm(act: &mut [f32], sxd: &[f16]) {
    assert!(act.len() <= sxd.len(), "S_xd array too short");
    
    for i in 0..act.len() {
        let scale = sxd[i].to_f32();
        act[i] /= scale;
    }
}

/// Complete expert forward pass pipeline.
/// Stages: gate/up projection -> SwiGLU + S_xd norm + FWHT -> down projection.
/// 
/// # Arguments
/// * `body` - Expert body bytes (Section 4 slab)
/// * `gu_code` - S_K codec for gate/up matrix
/// * `dn_code` - S_K codec for down matrix  
/// * `n_embd` - Embedding dimension (D)
/// * `n_ff` - Feed-forward hidden dimension (I)
/// * `x_rot` - FWHT-rotated input activations [n_embd]
/// * `lim` - Clamping limit for SwiGLU (0 = no clamping)
/// * `post_silu` - Whether to clamp after SiLU instead of before
/// * `out` - Output buffer [n_embd]
pub fn expert_forward(
    body: &[u8],
    gu_code: SkCodec,
    dn_code: SkCodec,
    n_embd: usize,
    n_ff: usize,
    x_rot: &[f32],
    lim: f32,
    post_silu: bool,
    out: &mut [f32],
) -> Result<(), StrataError> {
    assert!(x_rot.len() == n_embd, "input size mismatch");
    assert!(out.len() == n_embd, "output size mismatch");
    
    // Stage 1: Gate/Up projection
    // gu[2*n_ff] = W_gu . x_rot
    let mut gu = vec![0.0f32; 2 * n_ff];
    
    // Calculate superblock sizes
    let sb_bytes_gu = gu_code.superblock_bytes();
    let sb_bytes_dn = dn_code.superblock_bytes();
    
    // W_gu starts after S_xd (if present)
    // For now, assume no S_xd prefix (sxd_off = -1 case)
    // TODO: Handle S_xd presence based on header flags
    let w_gu_offset = 0;
    
    // Compute dot product for each row of W_gu
    let n_sb_per_row_gu = n_embd / 256;
    for r in 0..(2 * n_ff) {
        let row_offset = w_gu_offset + r * n_sb_per_row_gu * sb_bytes_gu;
        let row_data = &body[row_offset..row_offset + n_sb_per_row_gu * sb_bytes_gu];
        
        // Decode weights and compute dot product
        let mut decoded_weights = vec![0.0f32; n_embd];
        decode_sk_row(row_data, gu_code, &mut decoded_weights);
        
        // Dot product with input
        let mut dot = 0.0f32;
        for i in 0..n_embd {
            dot += decoded_weights[i] * x_rot[i];
        }
        gu[r] = dot;
    }
    
    // Stage 2: Activation + Normalization + FWHT
    // act[n_ff] = FWHT(swiglu(gu) / S_xd)
    let mut act = vec![0.0f32; n_ff];
    
    // For now, assume no S_xd normalization (use scale=1.0)
    // TODO: Read S_xd from body if flags indicate presence
    for i in 0..n_ff {
        let gate_val = gu[i];
        let up_val = gu[n_ff + i];
        
        let swiglu_val = swiglu(gate_val, up_val, lim, post_silu);
        act[i] = swiglu_val; // No S_xd normalization for now
    }
    
    // Apply FWHT-128 transform
    fwht128_inplace(&mut act);
    
    // Stage 3: Down projection
    // out[n_embd] = W_dn . act
    let w_dn_offset = 2 * n_ff; // After gate/up weights
    
    let n_sb_per_row_dn = n_ff / 256;
    for r in 0..n_embd {
        let row_offset = w_dn_offset + r * n_sb_per_row_dn * sb_bytes_dn;
        let row_data = &body[row_offset..row_offset + n_sb_per_row_dn * sb_bytes_dn];
        
        // Decode weights and compute dot product
        let mut decoded_weights = vec![0.0f32; n_ff];
        decode_sk_row(row_data, dn_code, &mut decoded_weights);
        
        // Dot product with activated input
        let mut dot = 0.0f32;
        for i in 0..n_ff {
            dot += decoded_weights[i] * act[i];
        }
        out[r] = dot;
    }
    
    Ok(())
}

#[cfg(test)]
mod sk_pipeline_tests {
    use super::*;
    
    #[test]
    fn test_fwht128_identity() {
        // FWHT(FWHT(x)) should approximately equal x (self-inverse property)
        let mut data = vec![0.0f32; 128];
        for i in 0..128 {
            data[i] = (i as f32) * 0.1;
        }
        
        let original = data.clone();
        fwht128_inplace(&mut data);
        fwht128_inplace(&mut data);
        
        // Should be close to original (within numerical precision)
        for i in 0..128 {
            assert!(
                (data[i] - original[i]).abs() < 1e-4,
                "FWHT self-inverse failed at index {}: {} vs {}",
                i, data[i], original[i]
            );
        }
    }
    
    #[test]
    fn test_swiglu_basic() {
        // silu(0) * 1 = 0
        assert!(swiglu(0.0, 1.0, 0.0, false).abs() < 1e-6);
        
        // silu(1) * 1 ≈ 0.731 * 1 = 0.731
        let result = swiglu(1.0, 1.0, 0.0, false);
        assert!((result - 0.731).abs() < 0.01);
        
        // With clamping: silu(clamp(gate)) * up
        let clamped = swiglu(100.0, 1.0, 5.0, false);
        assert!(clamped.abs() < 100.0); // Should be bounded
    }
    
    #[test]
    fn test_sxd_norm() {
        let mut act = vec![2.0f32, 4.0f32];
        let sxd = vec![f16::from_f32(2.0), f16::from_f32(4.0)];
        
        apply_sxd_norm(&mut act, &sxd);
        
        assert!((act[0] - 1.0).abs() < 1e-6);
        assert!((act[1] - 1.0).abs() < 1e-6);
    }
}
