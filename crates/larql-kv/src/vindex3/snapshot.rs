//! Binary prefix-layer snapshot serialization for [`CanonicalKvState`].
//!
//! Persists layers `0..max_layers` of a continuation state (softmax K/V rows,
//! recurrent buffers, and MLA latent rows) so frozen-prefix `dirty_prefix_kv`
//! entries survive across separate `larql` CLI invocations via `--base-cache`
//! / `--ref-cache`. Decoders validate every dimension against the executable
//! plan's declared [`LayerContinuationGeometry`] and fail closed on any
//! mismatch or truncation without panicking.

use larql_vindex::format::vindex3::opplan::exec::continuation::{
    LatentKvRows, LayerContinuationGeometry, RecurrentState,
};
use larql_vindex::format::vindex3::opplan::exec::kv::{
    ContinuationError, KvState, LayerKvGeometry,
};
use larql_vindex::format::vindex3::opplan::exec::kv_view::KvView;
use ndarray::Array2;

use super::CanonicalKvState;

const SNAPSHOT_MAGIC: &[u8; 8] = b"LQKV0001";

/// Cloneable, snapshot-capable continuation state for prefix-trie caching and
/// frozen-prefix disk persistence (`--base-cache` / `--ref-cache`).
///
/// Wraps the canonical continuation provider inside `larql-kv` so callers
/// outside the provider crate hold an opaque continuation type rather than
/// naming a built-in provider directly (CONTINUATION-PLUGIN-1, C3).
#[derive(Clone, Default)]
pub struct PrefixContinuation(CanonicalKvState);

impl PrefixContinuation {
    pub fn new() -> Self {
        Self(CanonicalKvState::new())
    }

    pub fn reset_layers_from(&mut self, start_layer: usize) {
        self.0.reset_layers_from(start_layer);
    }

    pub fn encode_prefix_layers(&self, max_layers: usize) -> Option<Vec<u8>> {
        self.0.encode_prefix_layers(max_layers)
    }

    pub fn decode_prefix_layers(
        bytes: &[u8],
        expected_geometry: &[LayerContinuationGeometry],
        expected_saved_layers: usize,
        expected_position: usize,
    ) -> Option<Self> {
        CanonicalKvState::decode_prefix_layers(
            bytes,
            expected_geometry,
            expected_saved_layers,
            expected_position,
        )
        .map(Self)
    }
}

impl KvState for PrefixContinuation {
    fn prepare(&mut self, layers: &[LayerKvGeometry]) {
        self.0.prepare(layers);
    }

    fn prepare_continuation(
        &mut self,
        layers: &[LayerContinuationGeometry],
    ) -> Result<(), ContinuationError> {
        self.0.prepare_continuation(layers)
    }

    fn append(&mut self, layer: usize, key: Vec<f32>, value: Vec<f32>) {
        self.0.append(layer, key, value);
    }

    fn rows(&self, layer: usize) -> KvView<'_> {
        self.0.rows(layer)
    }

    fn prepare_layer(&mut self, layer: usize) {
        self.0.prepare_layer(layer);
    }

    fn position(&self) -> usize {
        self.0.position()
    }

    fn set_position(&mut self, position: usize) {
        self.0.set_position(position);
    }

    fn invalidate(&mut self, reason: &str) {
        self.0.invalidate(reason);
    }

    fn invalidated(&self) -> Option<&str> {
        self.0.invalidated()
    }

    fn recurrent_state(&mut self, layer: usize) -> Result<&mut RecurrentState, ContinuationError> {
        self.0.recurrent_state(layer)
    }

    fn latent_state(&mut self, layer: usize) -> Result<&mut LatentKvRows, ContinuationError> {
        self.0.latent_state(layer)
    }
}

impl CanonicalKvState {
    /// Encode layers `0..max_layers.min(num_layers)` of this continuation state into a
    /// compact binary blob suitable for atomic disk caching.
    ///
    /// Returns `None` if the state is invalidated, unprepared, or holds non-contiguous
    /// KV buffers.
    pub fn encode_prefix_layers(&self, max_layers: usize) -> Option<Vec<u8>> {
        if self.invalid.is_some() || self.geometry.is_empty() {
            return None;
        }
        let total_layers = self.geometry.len();
        let saved_layers = max_layers.min(total_layers);

        let mut buf = Vec::with_capacity(20);
        buf.extend_from_slice(SNAPSHOT_MAGIC);
        push_u32(&mut buf, total_layers)?;
        push_u32(&mut buf, saved_layers)?;
        push_u32(&mut buf, self.cache.next_position)?;

        for l in 0..saved_layers {
            // 1. Softmax K/V matrices
            if let Some((k, v)) = self.cache.layers.get(l).and_then(Option::as_ref) {
                if k.shape() != v.shape() {
                    return None;
                }
                let k_slice = k.as_slice()?;
                let v_slice = v.as_slice()?;
                buf.push(1);
                push_u32(&mut buf, k.shape()[0])?;
                push_u32(&mut buf, k.shape()[1])?;
                push_f32_slice(&mut buf, k_slice);
                push_f32_slice(&mut buf, v_slice);
            } else {
                buf.push(0);
            }

            // 2. Recurrent buffers
            if let Some(rs) = self.recurrent.get(l).and_then(Option::as_ref) {
                buf.push(1);
                push_u32(&mut buf, rs.len())?;
                for bi in 0..rs.len() {
                    let b = rs.buffer(bi);
                    push_u32(&mut buf, b.shape().len())?;
                    for &d in b.shape() {
                        push_u32(&mut buf, d)?;
                    }
                    push_u32(&mut buf, b.cells().len())?;
                    push_f32_slice(&mut buf, b.cells());
                }
            } else {
                buf.push(0);
            }

            // 3. Latent KV rows (MLA)
            if let Some(lat) = self.latent.get(l).and_then(Option::as_ref) {
                let rows = lat.rows();
                let width = rows.first().map_or(0, Vec::len);
                if rows.iter().any(|r| r.len() != width) {
                    return None;
                }
                buf.push(1);
                push_u32(&mut buf, rows.len())?;
                push_u32(&mut buf, width)?;
                for row in rows {
                    push_f32_slice(&mut buf, row);
                }
            } else {
                buf.push(0);
            }
        }

        Some(buf)
    }

    /// Decode a binary prefix-layer snapshot produced by [`Self::encode_prefix_layers`] and
    /// validate layer count, continuation position, and every layer's shape against
    /// `expected_geometry`. Layers `saved_layers..total` are initialized cleanly via
    /// [`KvState::prepare_continuation`].
    pub fn decode_prefix_layers(
        bytes: &[u8],
        expected_geometry: &[LayerContinuationGeometry],
        expected_saved_layers: usize,
        expected_position: usize,
    ) -> Option<Self> {
        let mut cur = Reader::new(bytes);
        if cur.take(8)? != SNAPSHOT_MAGIC {
            return None;
        }
        let total_layers = cur.read_u32()? as usize;
        let saved_layers = cur.read_u32()? as usize;
        let next_position = cur.read_u32()? as usize;
        if total_layers != expected_geometry.len()
            || saved_layers != expected_saved_layers.min(total_layers)
            || next_position != expected_position
        {
            return None;
        }

        let mut state = Self::new();
        state.prepare_continuation(expected_geometry).ok()?;

        for (l, geom) in expected_geometry.iter().enumerate().take(saved_layers) {
            // 1. Softmax K/V matrices
            match cur.read_u8()? {
                0 => {
                    if geom.kv_side().is_some() && expected_position > 0 {
                        return None;
                    }
                }
                1 => {
                    let kv_geom = geom.kv_side()?;
                    let nrows = cur.read_u32()? as usize;
                    let kv_dim = cur.read_u32()? as usize;
                    if kv_dim != kv_geom.kv_dim || nrows != expected_position {
                        return None;
                    }
                    let elems = nrows.checked_mul(kv_dim)?;
                    let k_vec = cur.read_f32_vec(elems)?;
                    let v_vec = cur.read_f32_vec(elems)?;
                    let k = Array2::from_shape_vec((nrows, kv_dim), k_vec).ok()?;
                    let v = Array2::from_shape_vec((nrows, kv_dim), v_vec).ok()?;
                    state.cache.layers[l] = Some((k, v));
                }
                _ => return None,
            }

            // 2. Recurrent buffers
            match cur.read_u8()? {
                0 => {}
                1 => {
                    let rs = state.recurrent.get_mut(l)?.as_mut()?;
                    let num_bufs = cur.read_u32()? as usize;
                    if num_bufs != rs.len() {
                        return None;
                    }
                    for bi in 0..num_bufs {
                        let ndim = cur.read_u32()? as usize;
                        if ndim > 8 {
                            return None;
                        }
                        let mut shape = Vec::with_capacity(ndim);
                        for _ in 0..ndim {
                            shape.push(cur.read_u32()? as usize);
                        }
                        let b = rs.buffer_mut(bi);
                        if b.shape() != shape.as_slice() {
                            return None;
                        }
                        let ncells = cur.read_u32()? as usize;
                        if ncells != b.cells().len() {
                            return None;
                        }
                        cur.read_f32_into(b.cells_mut())?;
                    }
                }
                _ => return None,
            }

            // 3. Latent KV rows
            match cur.read_u8()? {
                0 => {}
                1 => {
                    let expected_w = geom.latent_kv()?.width;
                    let lat = state.latent.get_mut(l)?.as_mut()?;
                    let nrows = cur.read_u32()? as usize;
                    let width = cur.read_u32()? as usize;
                    if nrows > expected_position || (nrows > 0 && width != expected_w) {
                        return None;
                    }
                    for _ in 0..nrows {
                        let row = cur.read_f32_vec(width)?;
                        lat.append(row);
                    }
                }
                _ => return None,
            }
        }

        if cur.remaining() != 0 {
            return None;
        }
        state.cache.next_position = next_position;
        Some(state)
    }
}

fn push_u32(buf: &mut Vec<u8>, val: usize) -> Option<()> {
    let v = u32::try_from(val).ok()?;
    buf.extend_from_slice(&v.to_le_bytes());
    Some(())
}

fn push_f32_slice(buf: &mut Vec<u8>, vals: &[f32]) {
    buf.reserve(vals.len() * 4);
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let slice = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    fn read_u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Option<u32> {
        let b = self.take(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32_vec(&mut self, len: usize) -> Option<Vec<f32>> {
        let nbytes = len.checked_mul(4)?;
        let raw = self.take(nbytes)?;
        Some(
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    }

    fn read_f32_into(&mut self, dst: &mut [f32]) -> Option<()> {
        let nbytes = dst.len().checked_mul(4)?;
        let raw = self.take(nbytes)?;
        for (slot, chunk) in dst.iter_mut().zip(raw.chunks_exact(4)) {
            *slot = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use larql_vindex::format::vindex3::opplan::exec::continuation::{
        LayerLatentKvGeometry, RecurrentBufferGeometry, RecurrentGeometry, StateInitialization,
    };
    use larql_vindex::format::vindex3::opplan::exec::kv::{HistoryRange, LayerKvGeometry};
    use larql_vindex::format::vindex3::opplan::gated_delta::StateDtype;

    use super::*;

    fn hybrid_geometry() -> Vec<LayerContinuationGeometry> {
        vec![
            LayerContinuationGeometry::Recurrent(RecurrentGeometry::single(
                RecurrentBufferGeometry {
                    shape: vec![4, 3],
                    dtype: StateDtype::Float32,
                    initialization: StateInitialization::Zeros,
                },
            )),
            LayerContinuationGeometry::Kv(LayerKvGeometry {
                kv_dim: 8,
                head_dim: 4,
                window: Some(16),
                history: HistoryRange::Full,
            }),
            LayerContinuationGeometry::LatentKv(LayerLatentKvGeometry { width: 6 }),
            LayerContinuationGeometry::Kv(LayerKvGeometry {
                kv_dim: 8,
                head_dim: 4,
                window: None,
                history: HistoryRange::Full,
            }),
        ]
    }

    #[test]
    fn encode_decode_prefix_layers_roundtrips_hybrid_state_bit_for_bit() {
        let geom = hybrid_geometry();
        let mut st = CanonicalKvState::new();
        st.prepare_continuation(&geom).unwrap();
        st.recurrent_state(0)
            .unwrap()
            .buffer_mut(0)
            .cells_mut()
            .copy_from_slice(&[
                1.0, -2.5, 3.25, 0.5, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0,
            ]);
        st.append(1, vec![1.0; 8], vec![2.0; 8]);
        st.append(1, vec![3.0; 8], vec![4.0; 8]);
        st.latent_state(2).unwrap().append(vec![0.25; 6]);
        st.append(3, vec![9.0; 8], vec![8.0; 8]);
        st.set_position(2);

        // Persist only prefix layers 0..3 (dropping layer 3).
        let encoded = st.encode_prefix_layers(3).expect("encodes prefix");
        let mut decoded =
            CanonicalKvState::decode_prefix_layers(&encoded, &geom, 3, 2).expect("decodes prefix");

        assert_eq!(decoded.position(), 2);
        assert_eq!(
            decoded.recurrent_state(0).unwrap().buffer(0).cells(),
            st.recurrent_state(0).unwrap().buffer(0).cells()
        );
        for p in 0..2 {
            assert_eq!(decoded.rows(1).key(p), st.rows(1).key(p));
            assert_eq!(decoded.rows(1).value(p), st.rows(1).value(p));
        }
        assert_eq!(
            decoded.latent_state(2).unwrap().rows(),
            st.latent_state(2).unwrap().rows()
        );
        // Layer 3 was excluded by max_layers=3 and starts empty.
        assert_eq!(decoded.rows(3).end(), 0);
    }

    #[test]
    fn decode_rejects_corrupt_truncated_and_mismatched_geometry() {
        let geom = hybrid_geometry();
        let mut st = CanonicalKvState::new();
        st.prepare_continuation(&geom).unwrap();
        st.append(1, vec![1.0; 8], vec![2.0; 8]);
        st.set_position(1);
        let encoded = st.encode_prefix_layers(2).unwrap();

        // Sanity: exact expectations succeed
        assert!(CanonicalKvState::decode_prefix_layers(&encoded, &geom, 2, 1).is_some());
        // Mismatched saved_layers or next_position fails closed
        assert!(CanonicalKvState::decode_prefix_layers(&encoded, &geom, 3, 1).is_none());
        assert!(CanonicalKvState::decode_prefix_layers(&encoded, &geom, 2, 2).is_none());
        // Truncated bytes
        assert!(
            CanonicalKvState::decode_prefix_layers(&encoded[..encoded.len() - 1], &geom, 2, 1)
                .is_none()
        );
        // Trailing garbage
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(CanonicalKvState::decode_prefix_layers(&trailing, &geom, 2, 1).is_none());
        // Bad magic
        let mut bad_magic = encoded.clone();
        bad_magic[0] = b'X';
        assert!(CanonicalKvState::decode_prefix_layers(&bad_magic, &geom, 2, 1).is_none());
        // Wrong layer count
        assert!(CanonicalKvState::decode_prefix_layers(&encoded, &geom[..3], 2, 1).is_none());
        // Wrong kv_dim
        let mut bad_geom = geom.clone();
        bad_geom[1] = LayerContinuationGeometry::Kv(LayerKvGeometry {
            kv_dim: 16,
            head_dim: 4,
            window: Some(16),
            history: HistoryRange::Full,
        });
        assert!(CanonicalKvState::decode_prefix_layers(&encoded, &bad_geom, 2, 1).is_none());
    }
}
