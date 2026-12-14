// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};

use axum::http::Request;
use axum::response::{IntoResponse, Response};
use futures::future::BoxFuture;
use tokio_util::task::AbortOnDropHandle;
use tonic::Status;
use tower::Service;
use tower::layer::layer_fn;
use tracing::error;
use vllm_engine_core_client::ingress_trace::{self, EarlyStamps};

use crate::error::{ApiError, server_error};
use crate::state::AppState;

/// Request paths that are run on the request runtime.
///
/// These routes can perform CPU-heavy request preparation, including JSON
/// extraction, validation, chat-template rendering, tokenization, request
/// lowering, and engine submission. Lightweight operational routes stay on the
/// HTTP runtime.
const OFFLOADED_PATHS: &[&str] = &[
    // HTTP routes:
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/tokenize",
    "/detokenize",
    "/inference/v1/generate",
    "/generative_scoring",
    "/v1/decisions",
    "/v1/systemone",
    // gRPC routes:
    "/vllm.Inference/Generate",
    "/vllm.Inference/GenerateStream",
];

/// Return a Tower layer that runs selected data-plane requests on the request runtime,
/// so that we can offset heavy request parsing and preprocessing from the HTTP runtime.
pub(crate) fn request_runtime_layer<S>(
    state: Arc<AppState>,
) -> impl tower::Layer<S, Service = RequestRuntimeService<S>> + Clone {
    layer_fn(move |inner| RequestRuntimeService {
        inner,
        state: state.clone(),
    })
}

/// Service produced by [`request_runtime_layer`].
#[derive(Clone)]
pub(crate) struct RequestRuntimeService<S> {
    inner: S,
    state: Arc<AppState>,
}

impl<S, B> Service<Request<B>> for RequestRuntimeService<S>
where
    S: Service<Request<B>> + Clone + Send + 'static,
    S::Future: Send + 'static,
    S::Response: RequestRuntimeErrorResponse + Send + 'static,
    S::Error: Send + 'static,
    B: Send + 'static,
{
    type Error = S::Error;
    type Future = BoxFuture<'static, Result<Self::Response, Self::Error>>;
    type Response = S::Response;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut req: Request<B>) -> Self::Future {
        let offload = should_offload(req.uri().path());
        let grpc_generate = is_grpc_generate(req.uri().path());
        let traced = grpc_generate && ingress_trace::enabled();
        if traced {
            let now = ingress_trace::now_us();
            req.extensions_mut().insert(EarlyStamps {
                h2_us: now,
                task_us: now,
            });
        }
        if !offload || (grpc_generate && grpc_inline()) {
            return Box::pin(self.inner.call(req));
        }

        // Axum extractors and route handlers execute inside the inner service,
        // so offloading here moves request parsing and preprocessing off the
        // HTTP runtime without wrapping each handler manually. For streaming
        // HTTP responses, the response body is still polled on the HTTP runtime.
        let clone = self.inner.clone();
        let mut inner = std::mem::replace(&mut self.inner, clone);
        let task = if traced {
            AbortOnDropHandle::new(self.state.request_runtime().spawn(async move {
                if let Some(stamps) = req.extensions_mut().get_mut::<EarlyStamps>() {
                    stamps.task_us = ingress_trace::now_us();
                }
                inner.call(req).await
            }))
        } else {
            AbortOnDropHandle::new(self.state.request_runtime().spawn(inner.call(req)))
        };

        Box::pin(async move {
            match task.await {
                Ok(result) => result,
                Err(error) => {
                    error!(%error, "request runtime task failed");
                    Ok(S::Response::request_runtime_error_response())
                }
            }
        })
    }
}

trait RequestRuntimeErrorResponse {
    fn request_runtime_error_response() -> Self;
}

impl RequestRuntimeErrorResponse for Response {
    fn request_runtime_error_response() -> Self {
        server_error!("request runtime task failed").into_response()
    }
}

impl RequestRuntimeErrorResponse for axum::http::Response<tonic::body::Body> {
    fn request_runtime_error_response() -> Self {
        Status::internal("request runtime task failed").into_http()
    }
}

fn should_offload(path: &str) -> bool {
    OFFLOADED_PATHS.contains(&path)
}

const GRPC_GENERATE_PATHS: &[&str] = &["/vllm.Inference/Generate", "/vllm.Inference/GenerateStream"];

fn is_grpc_generate(path: &str) -> bool {
    GRPC_GENERATE_PATHS.contains(&path)
}

pub(crate) const GRPC_INLINE_ENV: &str = "VLLM_RS_GRPC_INLINE";

fn grpc_inline() -> bool {
    static INLINE: OnceLock<bool> = OnceLock::new();
    *INLINE.get_or_init(|| parse_flag(std::env::var(GRPC_INLINE_ENV).ok().as_deref()))
}

fn parse_flag(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1" | "true" | "TRUE" | "True"))
}

#[cfg(test)]
mod tests {
    use super::should_offload;

    #[test]
    fn offloads_generation_and_tokenization_paths() {
        assert!(should_offload("/v1/chat/completions"));
        assert!(should_offload("/v1/completions"));
        assert!(should_offload("/v1/responses"));
        assert!(should_offload("/v1/messages"));
        assert!(should_offload("/v1/messages/count_tokens"));
        assert!(should_offload("/tokenize"));
        assert!(should_offload("/detokenize"));
        assert!(should_offload("/inference/v1/generate"));
        assert!(should_offload("/generative_scoring"));
        assert!(should_offload("/v1/decisions"));
        assert!(should_offload("/v1/systemone"));
        assert!(should_offload("/vllm.Inference/Generate"));
        assert!(should_offload("/vllm.Inference/GenerateStream"));
    }

    #[test]
    fn grpc_generate_paths_and_inline_flag() {
        use super::{is_grpc_generate, parse_flag};
        assert!(is_grpc_generate("/vllm.Inference/Generate"));
        assert!(is_grpc_generate("/vllm.Inference/GenerateStream"));
        assert!(!is_grpc_generate("/v1/chat/completions"));
        assert!(!is_grpc_generate("/vllm.Control/GetModelInfo"));
        assert!(parse_flag(Some("1")));
        assert!(parse_flag(Some("true")));
        assert!(!parse_flag(None));
        assert!(!parse_flag(Some("0")));
        assert!(!parse_flag(Some("")));
    }

    #[test]
    fn passes_through_lightweight_paths() {
        assert!(!should_offload("/health"));
        assert!(!should_offload("/metrics"));
        assert!(!should_offload("/v1/models"));
    }
}
