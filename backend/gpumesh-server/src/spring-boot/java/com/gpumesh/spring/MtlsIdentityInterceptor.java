package com.gpumesh.spring;

import com.gpumesh.control.NodeManager;
import com.gpumesh.security.ClusterCertificateAuthority;
import com.gpumesh.security.NodeEnrollmentService;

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
 * Extracts the authenticated SPIFFE node identity and certificate serial from the
 * mTLS peer certificate, enforces revocation checks (§14.3), and exposes them to
 * gRPC handlers via {@link #PEER_NODE_ID} and {@link #PEER_CERT_SERIAL}.
 */
public final class MtlsIdentityInterceptor implements ServerInterceptor {

    public static final Context.Key<String> PEER_NODE_ID = Context.key("gpumesh-peernodeid");
    public static final Context.Key<String> PEER_CERT_SERIAL = Context.key("gpumesh-peercertserial");

    private final NodeEnrollmentService enrollmentService;
    private final NodeManager nodeManager;

    public MtlsIdentityInterceptor() {
        this(null, null);
    }

    public MtlsIdentityInterceptor(NodeEnrollmentService enrollmentService, NodeManager nodeManager) {
        this.enrollmentService = enrollmentService;
        this.nodeManager = nodeManager;
    }

    @Override
    public <ReqT, RespT> ServerCall.Listener<ReqT> interceptCall(
            ServerCall<ReqT, RespT> call,
            Metadata headers,
            ServerCallHandler<ReqT, RespT> next
    ) {
        String nodeId = null;
        String certSerial = null;
        try {
            SSLSession session = call.getAttributes().get(Grpc.TRANSPORT_ATTR_SSL_SESSION);
            if (session != null && session.getPeerCertificates().length > 0
                    && session.getPeerCertificates()[0] instanceof X509Certificate certificate) {
                nodeId = ClusterCertificateAuthority.extractSpiffeNodeId(certificate);
                certSerial = ClusterCertificateAuthority.formatSerialHex(certificate.getSerialNumber());
            }
        } catch (Exception ignored) {
            // Fall through with no authenticated identity; handlers reject it.
        }
        if (nodeId == null || nodeId.isBlank()) {
            call.close(Status.UNAUTHENTICATED.withDescription("Missing mTLS node identity"), new Metadata());
            return new ServerCall.Listener<>() {
            };
        }
        if (enrollmentService != null) {
            if (enrollmentService.isNodeRevoked(nodeId)
                    || (certSerial != null && enrollmentService.isCertificateRevoked(certSerial))) {
                call.close(Status.PERMISSION_DENIED.withDescription("Node or certificate is revoked"), new Metadata());
                return new ServerCall.Listener<>() {
                };
            }
        }
        if (nodeManager != null && nodeManager.getNode(nodeId).map(NodeManager.NodeView::certificateRevoked).orElse(false)) {
            call.close(Status.PERMISSION_DENIED.withDescription("Node certificate is revoked"), new Metadata());
            return new ServerCall.Listener<>() {
            };
        }
        Context ctx = Context.current()
                .withValue(PEER_NODE_ID, nodeId)
                .withValue(PEER_CERT_SERIAL, certSerial == null ? "" : certSerial);
        return Contexts.interceptCall(ctx, call, headers, next);
    }
}
