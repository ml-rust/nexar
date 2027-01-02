//! Convenience methods on [`RpcClient`] forwarding [`RpcClient::default_options`].

use bytes::Bytes;

use crate::rpc::client::RpcClient;
use crate::rpc::codec::RpcCodec;
use crate::rpc::error::RpcError;
use crate::rpc::stream::{RpcRecvStream, RpcSendStream, RpcUnaryReply};

impl RpcClient {
    /// Executes a unary RPC call using [`Self::default_options`].
    ///
    /// # Errors
    ///
    /// Returns any [`RpcError`] from [`Self::call_unary`].
    pub async fn unary(&self, method_id: u32, request: Bytes) -> Result<Bytes, RpcError> {
        self.call_unary(method_id, request, self.default_options())
            .await
    }

    /// Executes a typed unary RPC call using [`Self::default_options`] and codec `C`.
    ///
    /// # Errors
    ///
    /// Returns any [`RpcError`] from [`Self::call_unary_typed`].
    pub async fn unary_typed<Req, Resp, C>(
        &self,
        method_id: u32,
        request: &Req,
    ) -> Result<Resp, RpcError>
    where
        C: RpcCodec<Req> + RpcCodec<Resp>,
    {
        self.call_unary_typed::<Req, Resp, C>(method_id, request, self.default_options())
            .await
    }

    /// Executes a server-streaming RPC call using [`Self::default_options`].
    ///
    /// # Errors
    ///
    /// Returns any [`RpcError`] from [`Self::call_server_stream`].
    pub async fn server_stream(
        &self,
        method_id: u32,
        request: Bytes,
    ) -> Result<RpcRecvStream, RpcError> {
        self.call_server_stream(method_id, request, self.default_options())
            .await
    }

    /// Executes a typed server-streaming RPC call using [`Self::default_options`] and codec `C`.
    ///
    /// # Errors
    ///
    /// Returns any [`RpcError`] from [`Self::call_server_stream_typed`].
    pub async fn server_stream_typed<Req, C>(
        &self,
        method_id: u32,
        request: &Req,
    ) -> Result<RpcRecvStream, RpcError>
    where
        C: RpcCodec<Req>,
    {
        self.call_server_stream_typed::<Req, C>(method_id, request, self.default_options())
            .await
    }

    /// Opens a client-streaming RPC call using [`Self::default_options`].
    ///
    /// # Errors
    ///
    /// Returns any [`RpcError`] from [`Self::call_client_stream`].
    pub async fn client_stream(
        &self,
        method_id: u32,
    ) -> Result<(RpcSendStream, RpcUnaryReply), RpcError> {
        self.call_client_stream(method_id, self.default_options())
            .await
    }

    /// Opens a bidirectional streaming RPC call using [`Self::default_options`].
    ///
    /// # Errors
    ///
    /// Returns any [`RpcError`] from [`Self::call_bidi_stream`].
    pub async fn bidi_stream(
        &self,
        method_id: u32,
    ) -> Result<(RpcSendStream, RpcRecvStream), RpcError> {
        self.call_bidi_stream(method_id, self.default_options())
            .await
    }
}
