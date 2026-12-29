package com.gpumesh.spring;

import com.gpumesh.security.ClusterCertificateAuthority;

import java.security.cert.X509Certificate;

import javax.net.ssl.SSLSession;

import io.grpc.Context;
import io.grpc.Contexts;
import io.grpc.Grpc;
import io.grpc.Metadata;
import io.grpc.ServerCall;
import io.grpc.ServerCallHandler;
import io.grpc.ServerInterceptor;
import io.grpc.Status;

/**
 * Extracts the authenticated SPIFFE node identity from the mTLS peer certificate
 * and exposes it to gRPC handlers via {@link #PEER_NODE_ID}.
 */
public final class MtlsIdentityInterceptor implements ServerInterceptor {

    public static final Context.Key<String> PEER_NODE_ID = Context.key("gpumesh-peernodeid");

    public MtlsIdentityInterceptor() {
    }

    @Override
    public <ReqT, RespT> ServerCall.Listener<ReqT> interceptCall(
            ServerCall<ReqT, RespT> call,
            Metadata headers,
            ServerCallHandler<ReqT, RespT> next
    ) {
        String nodeId = null;
        try {
            SSLSession session = call.getAttributes().get(Grpc.TRANSPORT_ATTR_SSL_SESSION);
            if (session != null && session.getPeerCertificates().length > 0
                    && session.getPeerCertificates()[0] instanceof X509Certificate certificate) {
                nodeId = ClusterCertificateAuthority.extractSpiffeNodeId(certificate);
            }
        } catch (Exception ignored) {
            // Fall through with no authenticated identity; handlers reject it.
        }
        if (nodeId == null || nodeId.isBlank()) {
            call.close(Status.UNAUTHENTICATED.withDescription("Missing mTLS node identity"), new Metadata());
            return new ServerCall.Listener<>() {
            };
        }
        return Contexts.interceptCall(
                Context.current().withValue(PEER_NODE_ID, nodeId),
                call,
                headers,
                next);
    }
}
