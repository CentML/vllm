// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::task::{Context, Poll};

use prost::Message as _;
use prost::bytes::Buf;
use prost::encoding::{DecodeContext, WireType, decode_key, decode_varint};
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::codegen::{Body, BoxFuture, Service, StdError, http};
use tonic::server::{Grpc, NamedService, ServerStreamingService, UnaryService};
use tonic::{Code, Request, Response, Status};
use tracing::{info, warn};
use vllm_engine_core_client::ingress_trace::{self, DecodeStamps};

use super::pb;
use super::pb::generate_request::Prompt;
use super::pb::inference_server::{Inference, InferenceServer};
use super::InferenceServiceImpl;

pub(crate) const GRPC_FAST_DECODE_ENV: &str = "VLLM_RS_GRPC_FAST_DECODE";

const GENERATE_PATH: &str = "/vllm.Inference/Generate";
const GENERATE_STREAM_PATH: &str = "/vllm.Inference/GenerateStream";

fn fast_decode_enabled() -> bool {
    static FAST: OnceLock<bool> = OnceLock::new();
    *FAST.get_or_init(|| parse_flag(std::env::var(GRPC_FAST_DECODE_ENV).ok().as_deref()))
}

fn parse_flag(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "true" | "TRUE" | "True"))
}

#[derive(Clone)]
pub(crate) struct FastDecodeInferenceService {
    inner: InferenceServer<InferenceServiceImpl>,
    service: Arc<InferenceServiceImpl>,
    max_decoding_message_size: usize,
    fast: bool,
}

impl FastDecodeInferenceService {
    pub(crate) fn new(service: InferenceServiceImpl, max_decoding_message_size: usize) -> Self {
        let service = Arc::new(service);
        let fast = fast_decode_enabled();
        if fast {

            info!("{GRPC_FAST_DECODE_ENV}=1: gRPC Generate / GenerateStream token ids use the fast decoder");
        }
        Self {
            inner: InferenceServer::from_arc(service.clone())
                .max_decoding_message_size(max_decoding_message_size),
            service,
            max_decoding_message_size,
            fast,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Route {
    Generate,
    GenerateStream,
}

impl<B> Service<http::Request<B>> for FastDecodeInferenceService
where
    B: Body + Send + 'static,
    B::Error: Into<StdError> + Send + 'static,
{
    type Response = http::Response<tonic::body::Body>;
    type Error = std::convert::Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: http::Request<B>) -> Self::Future {
        let traced = ingress_trace::enabled();
        if !(self.fast || traced) {
            return self.inner.call(req);
        }
        let route = match req.uri().path() {
            GENERATE_PATH => Route::Generate,
            GENERATE_STREAM_PATH => Route::GenerateStream,
            _ => return self.inner.call(req),
        };
        let stamps = traced.then(|| Arc::new(DecodeStampSlot::default()));
        let codec = GenerateCodec {
            fast: self.fast,
            stamps: stamps.clone(),
        };
        let service = self.service.clone();
        let max_decoding = self.max_decoding_message_size;
        Box::pin(async move {

            let mut grpc = Grpc::new(codec).apply_max_message_size_config(Some(max_decoding), None);
            let response = match route {
                Route::GenerateStream => {
                    grpc.server_streaming(GenerateStreamSvc { service, stamps }, req).await
                }
                Route::Generate => grpc.unary(GenerateSvc { service, stamps }, req).await,
            };
            Ok(response)
        })
    }
}

impl NamedService for FastDecodeInferenceService {
    const NAME: &'static str = <InferenceServer<InferenceServiceImpl> as NamedService>::NAME;
}

#[derive(Debug, Default)]
struct DecodeStampSlot {
    dec0_us: AtomicU64,
    dec1_us: AtomicU64,
}

fn attach_stamps<T>(slot: Option<&Arc<DecodeStampSlot>>, request: &mut Request<T>) {
    let Some(slot) = slot else {
        return;
    };
    let dec0_us = slot.dec0_us.load(Ordering::Relaxed);
    if dec0_us != 0 {
        request.extensions_mut().insert(DecodeStamps {
            dec0_us,
            dec1_us: slot.dec1_us.load(Ordering::Relaxed),
        });
    }
}

struct GenerateStreamSvc {
    service: Arc<InferenceServiceImpl>,
    stamps: Option<Arc<DecodeStampSlot>>,
}

impl ServerStreamingService<pb::GenerateRequest> for GenerateStreamSvc {
    type Response = pb::GenerateResponse;
    type ResponseStream = <InferenceServiceImpl as Inference>::GenerateStreamStream;
    type Future = BoxFuture<Response<Self::ResponseStream>, Status>;

    fn call(&mut self, mut request: Request<pb::GenerateRequest>) -> Self::Future {
        attach_stamps(self.stamps.as_ref(), &mut request);
        let service = self.service.clone();
        Box::pin(async move {
            <InferenceServiceImpl as Inference>::generate_stream(&service, request).await
        })
    }
}

struct GenerateSvc {
    service: Arc<InferenceServiceImpl>,
    stamps: Option<Arc<DecodeStampSlot>>,
}

impl UnaryService<pb::GenerateRequest> for GenerateSvc {
    type Response = pb::GenerateResponse;
    type Future = BoxFuture<Response<Self::Response>, Status>;

    fn call(&mut self, mut request: Request<pb::GenerateRequest>) -> Self::Future {
        attach_stamps(self.stamps.as_ref(), &mut request);
        let service = self.service.clone();
        Box::pin(async move { <InferenceServiceImpl as Inference>::generate(&service, request).await })
    }
}

struct GenerateCodec {
    fast: bool,
    stamps: Option<Arc<DecodeStampSlot>>,
}

impl Codec for GenerateCodec {
    type Encode = pb::GenerateResponse;
    type Decode = pb::GenerateRequest;
    type Encoder = ResponseEncoder;
    type Decoder = RequestDecoder;

    fn encoder(&mut self) -> Self::Encoder {
        ResponseEncoder
    }

    fn decoder(&mut self) -> Self::Decoder {
        RequestDecoder {
            fast: self.fast,
            stamps: self.stamps.clone(),
        }
    }
}

struct ResponseEncoder;

impl Encoder for ResponseEncoder {
    type Item = pb::GenerateResponse;
    type Error = Status;

    fn encode(&mut self, item: Self::Item, buf: &mut EncodeBuf<'_>) -> Result<(), Self::Error> {
        item.encode(buf).expect("Message only errors if not enough space");
        Ok(())
    }
}

struct RequestDecoder {
    fast: bool,
    stamps: Option<Arc<DecodeStampSlot>>,
}

impl Decoder for RequestDecoder {
    type Item = pb::GenerateRequest;
    type Error = Status;

    fn decode(&mut self, buf: &mut DecodeBuf<'_>) -> Result<Option<Self::Item>, Self::Error> {
        let dec0_us = self.stamps.as_ref().map(|_| ingress_trace::now_us());

        let message =
            decode_request(buf, self.fast).map_err(|error| Status::new(Code::Internal, error.to_string()))?;
        if let (Some(slot), Some(dec0_us)) = (&self.stamps, dec0_us) {
            slot.dec1_us.store(ingress_trace::now_us(), Ordering::Relaxed);
            slot.dec0_us.store(dec0_us, Ordering::Relaxed);
        }
        Ok(Some(message))
    }
}

fn decode_request<B: Buf>(buf: &mut B, fast: bool) -> Result<pb::GenerateRequest, prost::DecodeError> {
    if fast {
        let len = buf.remaining();
        let message = {
            let chunk = buf.chunk();
            if chunk.len() == len { fast_decode_generate_request(chunk) } else { None }
        };
        if let Some(message) = message {
            buf.advance(len);
            return Ok(message);
        }
        note_fallback();
    }
    pb::GenerateRequest::decode(buf)
}

fn note_fallback() {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        warn!("fast decode fell back to prost for a request (logged once)");
    }
}

fn fast_decode_generate_request(bytes: &[u8]) -> Option<pb::GenerateRequest> {
    const TOKEN_IDS_TAG: u32 = 4;
    let mut message = pb::GenerateRequest::default();
    let mut buf = bytes;
    let ctx = DecodeContext::default();
    while !buf.is_empty() {
        let (tag, wire_type) = decode_key(&mut buf).ok()?;
        if tag == TOKEN_IDS_TAG && wire_type == WireType::LengthDelimited {
            let len = usize::try_from(decode_varint(&mut buf).ok()?).ok()?;
            if len > buf.len() {
                return None;
            }
            let (body, rest) = buf.split_at(len);
            let ids = match message.prompt.take() {
                Some(Prompt::TokenIds(token_ids)) => token_ids.ids,
                _ => Vec::new(),
            };
            let ids = decode_token_ids_body(body, ids)?;
            message.prompt = Some(Prompt::TokenIds(pb::TokenIds { ids }));
            buf = rest;
        } else {
            message.merge_field(tag, wire_type, &mut buf, ctx.clone()).ok()?;
        }
    }
    Some(message)
}

fn decode_token_ids_body(mut body: &[u8], mut ids: Vec<u32>) -> Option<Vec<u32>> {
    while !body.is_empty() {
        let (tag, wire_type) = decode_key(&mut body).ok()?;
        match (tag, wire_type) {
            (1, WireType::LengthDelimited) => {
                let len = usize::try_from(decode_varint(&mut body).ok()?).ok()?;
                if len > body.len() {
                    return None;
                }
                let (packed, rest) = body.split_at(len);
                decode_packed_u32(packed, &mut ids)?;
                body = rest;
            }

            (1, WireType::Varint) => ids.push(decode_varint(&mut body).ok()? as u32),
            _ => return None,
        }
    }
    Some(ids)
}

fn decode_packed_u32(packed: &[u8], ids: &mut Vec<u32>) -> Option<()> {

    if packed.last().is_some_and(|&byte| byte >= 0x80) {
        return None;
    }
    let count = packed.iter().filter(|&&byte| byte < 0x80).count();
    ids.reserve(count);
    let out = &mut ids.spare_capacity_mut()[..count];
    let mut written = 0;
    let mut start = 0;
    let mut base = 0;
    while base < packed.len() {
        let mut ends = end_mask(&packed[base..packed.len().min(base + 64)]);
        while ends != 0 {
            let end = base + ends.trailing_zeros() as usize;
            ends &= ends - 1;
            out[written].write(varint_u32_at(packed, start, end + 1 - start)?);
            written += 1;
            start = end + 1;
        }
        base += 64;
    }
    assert_eq!(written, count, "one value per varint end");

    unsafe { ids.set_len(ids.len() + count) };
    Some(())
}

#[inline]
fn end_mask(chunk: &[u8]) -> u64 {
    let mut mask = 0;
    let mut shift = 0;
    let mut words = chunk.chunks_exact(8);
    for word in &mut words {
        mask |= end_bits8(u64::from_le_bytes(word.try_into().expect("8 bytes"))) << shift;
        shift += 8;
    }
    let rest = words.remainder();
    if !rest.is_empty() {

        let mut word = [0x80u8; 8];
        word[..rest.len()].copy_from_slice(rest);
        mask |= end_bits8(u64::from_le_bytes(word)) << shift;
    }
    mask
}

#[inline]
fn end_bits8(w: u64) -> u64 {

    ((!w & 0x8080_8080_8080_8080) >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56
}

#[inline]
fn varint_u32_at(packed: &[u8], start: usize, len: usize) -> Option<u32> {
    let w = match packed.get(start..start + 4) {
        Some(word) => u32::from_le_bytes(word.try_into().expect("4 bytes")),
        None => {
            let mut word = [0u8; 4];
            let rest = &packed[start..];
            word[..rest.len()].copy_from_slice(rest);
            u32::from_le_bytes(word)
        }
    };

    const LEN_MASK: [u32; 5] = [0, 0x7f, 0x3fff, 0x1f_ffff, 0x0fff_ffff];
    let v = (w & 0x7f) | ((w & 0x7f00) >> 1) | ((w & 0x7f_0000) >> 2) | ((w & 0x7f00_0000) >> 3);
    match len {
        1..=4 => Some(v & LEN_MASK[len]),

        5 => Some(v | (u32::from(packed[start + 4] & 0x7f) << 28)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use prost::Message as _;

    use super::{decode_request, fast_decode_generate_request, parse_flag, pb};
    use crate::grpc::pb::generate_request::Prompt;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn token(&mut self) -> u32 {
            const EDGES: [u32; 12] =
                [0, 1, 127, 128, 16_383, 16_384, 248_319, 2_097_151, 2_097_152, 268_435_455, 268_435_456, u32::MAX];
            match self.next() % 8 {
                0 => EDGES[(self.next() % EDGES.len() as u64) as usize],
                1 => (self.next() % 128) as u32,
                _ => (self.next() % 248_320) as u32,
            }
        }
    }

    fn request(rng: &mut Rng, tokens: usize) -> pb::GenerateRequest {
        pb::GenerateRequest {
            request_id: format!("req-{}", rng.next()),
            model: "Qwen/Qwen3.6-35B-A3B".to_string(),
            prompt: Some(Prompt::TokenIds(pb::TokenIds {
                ids: (0..tokens).map(|_| rng.token()).collect(),
            })),
            temperature: Some(0.6),
            sampling: Some(pb::RandomSampling {
                top_k: Some(20),
                top_p: Some(0.95),
                seed: Some((rng.next() % 1000) as i64),
                ..Default::default()
            }),
            decoding: Some(pb::DecodingParameters {
                allowed_token_ids: (0..(rng.next() % 4)).map(|_| rng.token()).collect(),
                ..Default::default()
            }),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 1024,
                stop_token_ids: vec![248_044, 248_046],
                stop_strings: vec!["</s>".to_string()],
                ..Default::default()
            }),
            truncate_prompt_tokens: (rng.next() % 3) as u32,
            priority: (rng.next() % 5) as i32 - 2,
            session_id: (rng.next() % 2 == 0).then(|| "session".to_string()),
            lora_name: String::new(),
            stream_interval: Some(1),
            ..Default::default()
        }
    }

    fn prost_decode(bytes: &[u8]) -> Result<pb::GenerateRequest, String> {
        pb::GenerateRequest::decode(bytes).map_err(|error| error.to_string())
    }

    fn served_decode(bytes: &[u8], fast: bool) -> Result<pb::GenerateRequest, String> {
        let mut buf = bytes;
        let message = decode_request(&mut buf, fast).map_err(|error| error.to_string())?;
        assert!(buf.is_empty(), "the whole message is consumed");
        Ok(message)
    }

    fn key(tag: u32, wire_type: u32, out: &mut Vec<u8>) {
        prost::encoding::encode_varint(u64::from(tag << 3 | wire_type), out);
    }

    #[test]
    fn fast_decode_flag() {
        assert!(parse_flag(Some("1")));
        assert!(parse_flag(Some(" true ")));
        assert!(!parse_flag(None));
        assert!(!parse_flag(Some("0")));
        assert!(!parse_flag(Some("")));
    }

    #[test]
    fn fast_decode_matches_prost_on_encoded_requests() {
        let mut rng = Rng(7);
        for tokens in [0, 1, 2, 3, 127, 128, 129, 1000, 20_000, 72_000] {
            for _ in 0..3 {
                let bytes = request(&mut rng, tokens).encode_to_vec();
                let expected = prost_decode(&bytes).unwrap();
                assert_eq!(fast_decode_generate_request(&bytes).as_ref(), Some(&expected), "{tokens} tokens");
                assert_eq!(served_decode(&bytes, true), Ok(expected.clone()));
                assert_eq!(served_decode(&bytes, false), Ok(expected));
            }
        }
    }

    #[test]
    fn fast_decode_keeps_prost_merge_semantics() {
        let mut rng = Rng(11);
        let a = request(&mut rng, 300);
        let b = request(&mut rng, 500);
        let text = pb::GenerateRequest {
            prompt: Some(Prompt::Text("hello".to_string())),
            ..Default::default()
        };

        for parts in [vec![&a, &b], vec![&a, &text, &b], vec![&a, &b, &text], vec![&text, &a], vec![&a, &a, &a]] {
            let bytes: Vec<u8> = parts.iter().flat_map(|m| m.encode_to_vec()).collect();
            let expected = prost_decode(&bytes).unwrap();
            assert_eq!(fast_decode_generate_request(&bytes), Some(expected.clone()));
            assert_eq!(served_decode(&bytes, true), Ok(expected));
        }
    }

    #[test]
    fn unpacked_and_split_token_ids_match_prost() {

        let mut body = Vec::new();
        key(1, 0, &mut body);
        prost::encoding::encode_varint(5, &mut body);
        let mut packed = Vec::new();
        for v in [300u64, 1] {
            prost::encoding::encode_varint(v, &mut packed);
        }
        key(1, 2, &mut body);
        prost::encoding::encode_varint(packed.len() as u64, &mut body);
        body.extend_from_slice(&packed);
        key(1, 0, &mut body);
        prost::encoding::encode_varint(70_000, &mut body);
        let mut bytes = Vec::new();
        key(4, 2, &mut bytes);
        prost::encoding::encode_varint(body.len() as u64, &mut bytes);
        bytes.extend_from_slice(&body);
        let expected = prost_decode(&bytes).unwrap();
        assert_eq!(
            expected.prompt,
            Some(Prompt::TokenIds(pb::TokenIds { ids: vec![5, 300, 1, 70_000] }))
        );
        assert_eq!(fast_decode_generate_request(&bytes), Some(expected.clone()));
        assert_eq!(served_decode(&bytes, true), Ok(expected));
    }

    #[test]
    fn packed_decoder_matches_prost_varints() {

        let mut rng = Rng(19);
        for len in [0usize, 1, 2, 3, 7, 8, 9, 63, 64, 65, 127, 128, 129, 1000, 4099] {
            for _ in 0..20 {
                let values: Vec<u64> = (0..len)
                    .map(|_| match rng.next() % 6 {
                        0 => rng.next() % 128,
                        1 => rng.next() % 16_384,
                        2 => rng.next() % 2_097_152,
                        3 => rng.next() % 268_435_456,
                        4 => rng.next() % (1 << 35),
                        _ => u64::from(rng.token()),
                    })
                    .collect();
                let mut packed = Vec::new();
                for &v in &values {
                    prost::encoding::encode_varint(v, &mut packed);
                }
                let mut ids = vec![9, 8];
                assert_eq!(super::decode_packed_u32(&packed, &mut ids), Some(()));
                let expected: Vec<u32> = [9, 8].into_iter().chain(values.iter().map(|&v| v as u32)).collect();
                assert_eq!(ids, expected, "len {len}");
            }
        }

        assert_eq!(super::decode_packed_u32(&[0x81], &mut Vec::new()), None);
        assert_eq!(super::decode_packed_u32(&[0x05, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01], &mut Vec::new()), None);

        let mut ids = Vec::new();
        assert_eq!(super::decode_packed_u32(&[0x80, 0x00, 0x81, 0x80, 0x00, 0x05], &mut ids), Some(()));
        assert_eq!(ids, vec![0, 1, 5]);
    }

    #[test]
    fn non_canonical_token_ids_fall_back_to_prost() {
        let mut cases: Vec<Vec<u8>> = Vec::new();

        let mut body = Vec::new();
        key(1, 2, &mut body);
        body.extend_from_slice(&[2, 0x05, 0x06]);
        key(9, 0, &mut body);
        body.push(42);
        let mut bytes = Vec::new();
        key(4, 2, &mut bytes);
        prost::encoding::encode_varint(body.len() as u64, &mut bytes);
        bytes.extend_from_slice(&body);
        cases.push(bytes);

        let mut body = Vec::new();
        key(1, 2, &mut body);
        let varint = [0xff, 0xff, 0xff, 0xff, 0xff, 0x01];
        body.push(varint.len() as u8);
        body.extend_from_slice(&varint);
        let mut bytes = Vec::new();
        key(4, 2, &mut bytes);
        prost::encoding::encode_varint(body.len() as u64, &mut bytes);
        bytes.extend_from_slice(&body);
        cases.push(bytes);

        let mut body = Vec::new();
        key(1, 2, &mut body);
        let varint = [0xff, 0xff, 0xff, 0xff, 0x7f];
        body.push(varint.len() as u8);
        body.extend_from_slice(&varint);
        let mut bytes = Vec::new();
        key(4, 2, &mut bytes);
        prost::encoding::encode_varint(body.len() as u64, &mut bytes);
        bytes.extend_from_slice(&body);
        cases.push(bytes);
        for bytes in cases {
            let expected = prost_decode(&bytes);
            assert!(expected.is_ok());
            assert_eq!(served_decode(&bytes, true), expected);
        }
    }

    #[test]
    fn every_truncation_and_corruption_gives_prosts_result() {
        let mut rng = Rng(13);
        let bytes = request(&mut rng, 200).encode_to_vec();
        for end in 0..=bytes.len() {
            let cut = &bytes[..end];
            assert_eq!(served_decode_lenient(cut, true), served_decode_lenient(cut, false), "prefix {end}");
        }
        for at in 0..bytes.len() {
            for flip in [0x80u8, 0x01, 0xff] {
                let mut bad = bytes.clone();
                bad[at] ^= flip;
                assert_eq!(served_decode_lenient(&bad, true), served_decode_lenient(&bad, false), "byte {at} ^ {flip:#x}");
            }
        }
    }

    fn served_decode_lenient(bytes: &[u8], fast: bool) -> Result<pb::GenerateRequest, String> {
        let mut buf = bytes;
        decode_request(&mut buf, fast).map_err(|error| error.to_string())
    }

    #[test]
    fn decode_timing_72k_tokens() {
        let mut rng = Rng(17);
        let bytes = request(&mut rng, 72_000).encode_to_vec();
        let time = |fast: bool| {
            let mut samples: Vec<f64> = (0..41)
                .map(|_| {
                    let started = std::time::Instant::now();
                    let message = served_decode(&bytes, fast).unwrap();
                    let elapsed = started.elapsed().as_secs_f64() * 1e6;
                    assert!(message.prompt.is_some());
                    elapsed
                })
                .collect();
            samples.sort_by(f64::total_cmp);
            samples[samples.len() / 2]
        };
        let (prost_us, fast_us) = (time(false), time(true));
        println!(
            "R6F_DECODE_TIMING bytes={} tokens=72000 prost_us={prost_us:.1} fast_us={fast_us:.1}",
            bytes.len()
        );
    }
}
