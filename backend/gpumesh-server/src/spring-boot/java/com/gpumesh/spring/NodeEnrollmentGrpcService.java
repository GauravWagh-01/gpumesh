package com.gpumesh.spring;

import com.gpumesh.control.NodeManager;
import com.gpumesh.control.v2.ControlError;
import com.gpumesh.control.v2.EnrollRequest;
import com.gpumesh.control.v2.EnrollResponse;
import com.gpumesh.control.v2.NodeEnrollmentGrpc;
import com.gpumesh.security.NodeEnrollmentService;
import com.gpumesh.security.NodeEnrollmentService.EnrollResult;
import com.gpumesh.security.NodeEnrollmentService.EnrollmentException;

import java.time.Instant;

import com.google.protobuf.ByteString;
import io.grpc.stub.StreamObserver;
import org.springframework.stereotype.Service;

/**
 * gRPC {@code NodeEnrollment.Enroll} service wired to {@link NodeEnrollmentService},
 * {@link NodeManager}, and durable PostgreSQL node/certificate/token repositories.
 */
@Service
public class NodeEnrollmentGrpcService extends NodeEnrollmentGrpc.NodeEnrollmentImplBase {

    private final NodeEnrollmentService enrollmentService;
    private final NodeManager nodeManager;
    private final NodeRepository nodeRepository;

    public NodeEnrollmentGrpcService(
            NodeEnrollmentService enrollmentService,
            NodeManager nodeManager,
            NodeRepository nodeRepository
    ) {
        this.enrollmentService = enrollmentService;
        this.nodeManager = nodeManager;
        this.nodeRepository = nodeRepository;
    }

    @Override
    public void enroll(EnrollRequest request, StreamObserver<EnrollResponse> responseObserver) {
        try {
            EnrollResult result = enrollmentService.enroll(
                    request.getEnrollmentToken(),
                    request.getNodeName(),
                    request.getPlatform(),
                    request.getCsrPem().toStringUtf8(),
                    request.getPinnedCaSha256());
            Instant now = Instant.now();
            nodeRepository.upsertNode(
                    result.nodeId(),
                    request.getNodeName(),
                    request.getPlatform(),
                    "OFFLINE",
                    now,
                    now);
            nodeRepository.upsertCertificate(result.serial(), result.nodeId(), result.notAfter());
            String tokenHash = NodeManager.sha256Hex(request.getEnrollmentToken());
            nodeRepository.markEnrollmentTokenUsed(tokenHash, result.nodeId(), now);
            nodeManager.enrollNode(result.nodeId(), request.getNodeName(), request.getPlatform());
            responseObserver.onNext(EnrollResponse.newBuilder()
                    .setAccepted(true)
                    .setNodeId(result.nodeId())
                    .setClientCertificatePem(ByteString.copyFromUtf8(result.clientCertPem()))
                    .setCaCertificatePem(ByteString.copyFromUtf8(result.caCertPem()))
                    .setCertificateSerial(result.serial())
                    .setNotAfterUnixMs(result.notAfter().toEpochMilli())
                    .build());
        } catch (EnrollmentException ex) {
            responseObserver.onNext(EnrollResponse.newBuilder()
                    .setAccepted(false)
                    .setError(ControlError.newBuilder()
                            .setCode(ex.errorCode().name())
                            .setMessage(ex.getMessage() == null ? "enrollment failed" : ex.getMessage())
                            .setRetryable(false)
                            .build())
                    .build());
        } catch (RuntimeException ex) {
            responseObserver.onNext(EnrollResponse.newBuilder()
                    .setAccepted(false)
                    .setError(ControlError.newBuilder()
                            .setCode("INVALID_REQUEST")
                            .setMessage(ex.getMessage() == null ? "invalid enrollment request" : ex.getMessage())
                            .setRetryable(false)
                            .build())
                    .build());
        }
        responseObserver.onCompleted();
    }
}
