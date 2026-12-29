package com.gpumesh.spring;

import com.gpumesh.control.JobOrchestrator;
import com.gpumesh.control.NodeManager;
import com.gpumesh.control.PipelineLifecycleManager;
import com.gpumesh.control.TokenCommitManager;
import com.gpumesh.model.ModelCatalogRegistry;
import com.gpumesh.scheduler.KvAdmissionController;
import com.gpumesh.scheduler.PipelineScheduler;
import com.gpumesh.security.ClusterCertificateAuthority;
import com.gpumesh.security.NodeEnrollmentService;
import com.gpumesh.telemetry.TelemetryHub;
import com.gpumesh.tokenizer.ByteTokenizerService;
import com.gpumesh.tokenizer.TokenizerService;

import java.nio.file.Path;
import java.time.Instant;

import org.springframework.boot.ApplicationRunner;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

/**
 * Wires the existing zero-dependency v2.1 control-plane core classes into the
 * Spring Boot runtime (Target 4).
 */
@Configuration
public class ControlPlaneConfiguration {

    public ControlPlaneConfiguration() {
    }

    @Bean
    public PipelineScheduler pipelineScheduler() {
        return new PipelineScheduler();
    }

    @Bean
    public TelemetryHub telemetryHub() {
        return new TelemetryHub();
    }

    @Bean
    public TokenizerService tokenizerService() {
        return new ByteTokenizerService();
    }

    @Bean
    public KvAdmissionController kvAdmissionController() {
        KvAdmissionController controller = new KvAdmissionController();
        long budget = 8L * 1024L * 1024L * 1024L;
        controller.setNodeKvBudget("local", budget);
        return controller;
    }

    @Bean
    public JobOrchestrator jobOrchestrator(
            PipelineScheduler scheduler,
            TelemetryHub telemetryHub,
            TokenizerService tokenizerService,
            KvAdmissionController kvAdmissionController
    ) {
        JobOrchestrator orchestrator = new JobOrchestrator(scheduler, telemetryHub, tokenizerService);
        orchestrator.setModelDefaults(16, 807_694_464L, 128L * 1024L * 1024L, 128L * 1024L * 1024L);
        orchestrator.setKvAdmissionController(kvAdmissionController);
        return orchestrator;
    }

    @Bean
    public ModelCatalogRegistry modelCatalogRegistry() {
        ModelCatalogRegistry registry = new ModelCatalogRegistry();
        registry.register(new ModelCatalogRegistry.ModelCatalogEntry(
                SessionRepository.DEFAULT_MODEL_ID,
                "llama",
                "q4_k_m",
                16,
                true,
                807_694_464L,
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                "cpu",
                Instant.now()));
        return registry;
    }

    @Bean
    public ClusterCertificateAuthority clusterCertificateAuthority(GpumeshProperties properties) {
        String caDir = properties.getCaDir();
        if (caDir != null && !caDir.isBlank()) {
            return ClusterCertificateAuthority.loadOrCreate(Path.of(caDir.trim()), "gpumesh-ca");
        }
        return ClusterCertificateAuthority.createSelfSigned("gpumesh-ca");
    }

    @Bean
    public NodeManager nodeManager() {
        return new NodeManager();
    }

    @Bean
    public NodeEnrollmentService nodeEnrollmentService(
            ClusterCertificateAuthority ca,
            GpumeshProperties properties
    ) {
        String host = properties.getBindHost() == null || properties.getBindHost().isBlank()
                ? "127.0.0.1"
                : properties.getBindHost().trim();
        int port = properties.getEnrollmentPort() > 0 ? properties.getEnrollmentPort() : 9444;
        return new NodeEnrollmentService(ca, properties.getClusterId(), host + ":" + port);
    }

    @Bean
    public PipelineLifecycleManager pipelineLifecycleManager() {
        return new PipelineLifecycleManager();
    }

    @Bean
    public TokenCommitManager tokenCommitManager(CoordinatorTokenPersistence persistence) {
        return new TokenCommitManager(persistence, persistence);
    }

    @Bean
    public ApplicationRunner coordinatorDefaultsRunner(
            CoordinatorTokenPersistence persistence,
            TokenCommitManager tokenCommitManager,
            NodeRepository nodeRepository,
            SessionRepository sessionRepository
    ) {
        return args -> {
            nodeRepository.ensureSystemUser();
            sessionRepository.ensureModelDefaults();
            persistence.restoreAll(tokenCommitManager);
        };
    }
}
