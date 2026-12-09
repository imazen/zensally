//! Minimal `#![no_std]` ONNX protobuf initializer reader.
//!
//! Extracts float32 weight/bias tensors (name, dims, values) directly from a
//! decompressed ONNX `ModelProto` byte slice without pulling in `prost` or
//! `tract-onnx`. Used by `yunet` and `selfie_seg` to unpack embedded models
//! with shape validation at load time.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

/// One float32 initializer extracted from an ONNX graph.
pub(crate) struct InitTensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

/// Parsed initializer table keyed by ONNX tensor name.
pub(crate) struct OnnxInitializers<'a> {
    tensors: BTreeMap<&'a str, InitTensor>,
}

impl<'a> OnnxInitializers<'a> {
    /// Parse all float32 initializers from an ONNX `ModelProto` byte slice.
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Self, &'static str> {
        let mut pos = 0usize;
        let mut graph_bytes: Option<&'a [u8]> = None;

        while pos < bytes.len() {
            let tag = read_varint(bytes, &mut pos).ok_or("truncated ModelProto tag")?;
            let field_num = tag >> 3;
            let wire_type = tag & 7;
            match (field_num, wire_type) {
                (7, 2) => {
                    graph_bytes = Some(read_len_delimited(bytes, &mut pos)?);
                }
                _ => {
                    skip_field(bytes, &mut pos, wire_type)
                        .ok_or("invalid ModelProto field")?;
                }
            }
        }

        let graph = graph_bytes.ok_or("missing GraphProto in ONNX model")?;
        let mut tensors = BTreeMap::new();
        let mut gpos = 0usize;

        while gpos < graph.len() {
            let tag = read_varint(graph, &mut gpos).ok_or("truncated GraphProto tag")?;
            let field_num = tag >> 3;
            let wire_type = tag & 7;
            match (field_num, wire_type) {
                (5, 2) => {
                    let tbytes = read_len_delimited(graph, &mut gpos)?;
                    if let Some((name, tensor)) = parse_f32_tensor(tbytes)? {
                        tensors.insert(name, tensor);
                    }
                }
                _ => {
                    skip_field(graph, &mut gpos, wire_type)
                        .ok_or("invalid GraphProto field")?;
                }
            }
        }

        Ok(Self { tensors })
    }

    /// Borrow a float32 initializer and validate its exact shape.
    pub(crate) fn get_shaped(&self, name: &str, expected_dims: &[usize]) -> Result<&[f32], &'static str> {
        let t = self.tensors.get(name).ok_or("missing ONNX initializer")?;
        if t.dims.as_slice() != expected_dims {
            return Err("unexpected ONNX initializer shape");
        }
        let expected_len: usize = expected_dims.iter().product();
        if t.data.len() != expected_len {
            return Err("ONNX initializer data length mismatch");
        }
        Ok(&t.data)
    }

    /// Number of float32 initializers parsed.
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.tensors.len()
    }
}

/// Transpose `[out_c][in_c]` (OIHW 1x1) into `[in_c][out_c]` for `pack_pointwise_w`.
pub(crate) fn oi_to_io(w: &[f32], in_c: usize, out_c: usize) -> Vec<f32> {
    assert_eq!(w.len(), in_c * out_c);
    let mut out = alloc::vec![0.0f32; in_c * out_c];
    for o in 0..out_c {
        for i in 0..in_c {
            out[i * out_c + o] = w[o * in_c + i];
        }
    }
    out
}

/// Decompress a gzip-compressed embedded ONNX model using its ISIZE trailer.
#[cfg(any(feature = "w24", feature = "yunet", feature = "selfie_seg"))]
pub(crate) fn decompress_onnx_gz(gz: &[u8]) -> Result<Vec<u8>, &'static str> {
    if gz.len() < 18 {
        return Err("truncated gzip model");
    }
    let len = gz.len();
    let orig_size = u32::from_le_bytes([gz[len - 4], gz[len - 3], gz[len - 2], gz[len - 1]]) as usize;
    let mut out = alloc::vec![0u8; orig_size];
    let outcome = zenflate::Decompressor::new()
        .gzip_decompress(gz, &mut out, enough::Unstoppable)
        .map_err(|_| "embedded model gzip decompression failed")?;
    if outcome.output_written != orig_size {
        return Err("embedded model gzip size mismatch");
    }
    Ok(out)
}

#[allow(dead_code)]
fn _keep_alloc_string(_: String) {}

fn read_varint(bytes: &[u8], pos: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        let b = *bytes.get(*pos)?;
        *pos += 1;
        result |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
        if shift >= 70 {
            return None;
        }
    }
}

fn read_len_delimited<'a>(bytes: &'a [u8], pos: &mut usize) -> Result<&'a [u8], &'static str> {
    let len = read_varint(bytes, pos).ok_or("truncated protobuf length")? as usize;
    let end = pos.checked_add(len).ok_or("protobuf length overflow")?;
    let slice = bytes.get(*pos..end).ok_or("truncated protobuf payload")?;
    *pos = end;
    Ok(slice)
}

fn skip_field(bytes: &[u8], pos: &mut usize, wire_type: u64) -> Option<()> {
    match wire_type {
        0 => {
            read_varint(bytes, pos)?;
            Some(())
        }
        1 => {
            *pos = pos.checked_add(8)?;
            (*pos <= bytes.len()).then_some(())
        }
        2 => {
            let len = read_varint(bytes, pos)? as usize;
            *pos = pos.checked_add(len)?;
            (*pos <= bytes.len()).then_some(())
        }
        5 => {
            *pos = pos.checked_add(4)?;
            (*pos <= bytes.len()).then_some(())
        }
        _ => None,
    }
}

fn parse_f32_tensor<'a>(bytes: &'a [u8]) -> Result<Option<(&'a str, InitTensor)>, &'static str> {
    let mut pos = 0usize;
    let mut name = "";
    let mut dims = Vec::new();
    let mut data_type = 0i32;
    let mut raw_data: Option<&'a [u8]> = None;
    let mut float_data: Vec<f32> = Vec::new();

    while pos < bytes.len() {
        let tag = read_varint(bytes, &mut pos).ok_or("truncated TensorProto tag")?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        match (field_num, wire_type) {
            (1, 0) => {
                let d = read_varint(bytes, &mut pos).ok_or("truncated tensor dim")? as usize;
                dims.push(d);
            }
            (1, 2) => {
                let slice = read_len_delimited(bytes, &mut pos)?;
                let mut sp = 0usize;
                while sp < slice.len() {
                    let d = read_varint(slice, &mut sp).ok_or("truncated packed dim")? as usize;
                    dims.push(d);
                }
            }
            (2, 0) => {
                data_type = read_varint(bytes, &mut pos).ok_or("truncated data_type")? as i32;
            }
            (4, 5) => {
                let end = pos.checked_add(4).ok_or("float_data overflow")?;
                let b: [u8; 4] = bytes
                    .get(pos..end)
                    .ok_or("truncated float_data")?
                    .try_into()
                    .unwrap();
                float_data.push(f32::from_le_bytes(b));
                pos = end;
            }
            (4, 2) => {
                let slice = read_len_delimited(bytes, &mut pos)?;
                for chunk in slice.as_chunks::<4>().0 {
                    float_data.push(f32::from_le_bytes(*chunk));
                }
            }
            (8, 2) => {
                name = core::str::from_utf8(read_len_delimited(bytes, &mut pos)?)
                    .map_err(|_| "invalid utf8 in tensor name")?;
            }
            (9, 2) => {
                raw_data = Some(read_len_delimited(bytes, &mut pos)?);
            }
            _ => {
                skip_field(bytes, &mut pos, wire_type).ok_or("invalid TensorProto field")?;
            }
        }
    }

    if data_type != 1 {
        return Ok(None);
    }
    let data = if let Some(raw) = raw_data {
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    } else {
        float_data
    };
    Ok(Some((name, InitTensor { dims, data })))
}
