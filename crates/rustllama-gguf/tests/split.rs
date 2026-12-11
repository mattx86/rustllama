//! A split GGUF (`<stem>-0000k-of-0000n.gguf`) opens as one model from any of its files.

use rustllama_gguf::write::GgufWriter;
use rustllama_gguf::{model_file_bytes, GgmlType, Gguf, MetadataValue};

/// Write file `k` (1-based) of an `n`-file split holding `tensors` (name, f32 values).
fn write_split(dir: &std::path::Path, k: u16, n: u16, total: i32, tensors: &[(&str, Vec<f32>)]) {
    let path = dir.join(format!("m-{k:05}-of-{n:05}.gguf"));
    let mut w = GgufWriter::create(&path).unwrap();
    if k == 1 {
        w.add_metadata(
            "general.architecture",
            MetadataValue::String("llama".into()),
        )
        .unwrap();
    }
    w.add_metadata("split.no", MetadataValue::U16(k - 1))
        .unwrap();
    w.add_metadata("split.count", MetadataValue::U16(n))
        .unwrap();
    w.add_metadata("split.tensors.count", MetadataValue::I32(total))
        .unwrap();
    for (name, v) in tensors {
        w.declare_tensor(*name, vec![v.len() as u64], GgmlType::F32)
            .unwrap();
    }
    w.finish_header().unwrap();
    for (name, v) in tensors {
        w.write_tensor_data(name, bytemuck::cast_slice(v)).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn a_split_model_opens_as_one_from_any_file() {
    let dir = std::env::temp_dir().join(format!("rl-gguf-split-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    write_split(&dir, 1, 3, 4, &[("a", vec![1.0, 2.0])]);
    write_split(
        &dir,
        2,
        3,
        4,
        &[("b", vec![3.0]), ("c", vec![4.0, 5.0, 6.0])],
    );
    write_split(&dir, 3, 3, 4, &[("d", vec![7.0; 5])]);

    for k in 1..=3 {
        let g = Gguf::open(dir.join(format!("m-{k:05}-of-00003.gguf"))).unwrap();
        assert_eq!(g.architecture(), Some("llama"));
        assert_eq!(g.path(), dir.join("m-00001-of-00003.gguf"));
        assert_eq!(g.paths().count(), 3);
        assert_eq!(g.tensors().len(), 4);
        let f = |name: &str| -> Vec<f32> {
            g.tensor_bytes(name)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        assert_eq!(f("a"), vec![1.0, 2.0]);
        assert_eq!(f("b"), vec![3.0]);
        assert_eq!(f("c"), vec![4.0, 5.0, 6.0]);
        assert_eq!(f("d"), vec![7.0; 5]);
        assert_eq!(g.tensor("c").unwrap().shard, 1);
        assert_eq!(g.tensor("d").unwrap().shard, 2);
        assert_eq!(g.file_bytes(), model_file_bytes(g.path()));
    }

    // A missing file fails the open instead of loading a model without its tensors.
    std::fs::remove_file(dir.join("m-00003-of-00003.gguf")).unwrap();
    assert!(Gguf::open(dir.join("m-00001-of-00003.gguf")).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// `gguf-split --no-tensor-first-split` (ggml-org's Qwen4 GGUFs): file 1 holds the
/// metadata alone, every tensor is in the later files.
#[test]
fn a_tensorless_first_file_still_opens_the_set() {
    let dir = std::env::temp_dir().join(format!("rl-gguf-split0-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    write_split(&dir, 1, 2, 2, &[]);
    write_split(&dir, 2, 2, 2, &[("a", vec![1.0]), ("b", vec![2.0, 3.0])]);
    for k in 1..=2 {
        let g = Gguf::open(dir.join(format!("m-{k:05}-of-00002.gguf"))).unwrap();
        assert_eq!(g.architecture(), Some("llama"));
        assert_eq!(g.tensors().len(), 2);
        assert_eq!(g.tensor("b").unwrap().shard, 1);
        assert_eq!(
            g.tensor_bytes("b").unwrap(),
            bytemuck::cast_slice::<f32, u8>(&[2.0f32, 3.0])
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
