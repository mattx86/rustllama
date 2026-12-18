//! Preprocessing tool to merge external NextN/MTP draft head tensors into a main model GGUF.
//! 
//! This avoids the architectural challenge of post-construction mutation by preparing
//! a single merged GGUF file before loading.
//!
//! Usage:
//!   rustllama merge-nextn <main-model.gguf> <nextn-head.gguf> <output.gguf>

use std::path::Path;
use anyhow::{Context, Result};
use rustllama_gguf::{Gguf, write::GgufWriter};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    
    if args.len() != 4 {
        eprintln!("Usage: {} <main-model.gguf> <nextn-head.gguf> <output.gguf>", args[0]);
        eprintln!("Merges NextN/MTP draft head tensors from an external GGUF into the main model.");
        std::process::exit(1);
    }
    
    let main_path = Path::new(&args[1]);
    let nextn_path = Path::new(&args[2]);
    let output_path = Path::new(&args[3]);
    
    println!("Loading main model: {}", main_path.display());
    let main_gguf = Gguf::open(main_path).context("Failed to open main model")?;
    
    println!("Loading NextN head: {}", nextn_path.display());
    let nextn_gguf = Gguf::open(nextn_path).context("Failed to open NextN head")?;
    
    // Find the NextN tensors in the external file
    let mut nextn_tensors = Vec::new();
    for tensor_info in nextn_gguf.tensors() {
        if tensor_info.name.contains(".nextn.") {
            println!("  Found: {}", tensor_info.name);
            nextn_tensors.push(tensor_info.clone());
        }
    }
    
    if nextn_tensors.is_empty() {
        anyhow::bail!("No .nextn.* tensors found in external GGUF");
    }
    
    println!("\nCreating merged output: {}", output_path.display());
    let mut writer = GgufWriter::create(output_path)
        .context("Failed to create output file")?;
    
    // Copy all metadata from the main model
    for (key, value) in main_gguf.metadata() {
        writer.add_metadata(key, value.clone())
            .context(format!("Failed to add metadata: {}", key))?;
    }
    
    // Declare and write all tensors from the main model
    println!("Copying main model tensors...");
    for tensor_info in main_gguf.tensors() {
        writer.declare_tensor(
            &tensor_info.name,
            tensor_info.dims.clone(),
            tensor_info.dtype,
        ).context(format!("Failed to declare: {}", tensor_info.name))?;
        
        let bytes = main_gguf.tensor_bytes(&tensor_info.name)
            .context(format!("Failed to read bytes for: {}", tensor_info.name))?;
        
        writer.write_tensor_data(&tensor_info.name, bytes)
            .context(format!("Failed to write: {}", tensor_info.name))?;
    }
    
    // Add NextN tensors from the external file
    println!("\nAdding NextN head tensors...");
    for tensor_info in &nextn_tensors {
        writer.declare_tensor(
            &tensor_info.name,
            tensor_info.dims.clone(),
            tensor_info.dtype,
        ).context(format!("Failed to declare: {}", tensor_info.name))?;
        
        let bytes = nextn_gguf.tensor_bytes(&tensor_info.name)
            .context(format!("Failed to read bytes for: {}", tensor_info.name))?;
        
        writer.write_tensor_data(&tensor_info.name, bytes)
            .context(format!("Failed to write: {}", tensor_info.name))?;
    }
    
    writer.finish()
        .context("Failed to finalize output file")?;
    
    println!("\n✓ Merged GGUF created successfully!");
    println!("  Main tensors: {}", main_gguf.tensors().len());
    println!("  NextN tensors added: {}", nextn_tensors.len());
    println!("  Total: {}", main_gguf.tensors().len() + nextn_tensors.len());
    
    Ok(())
}