package com.gpumesh.spring;

import com.gpumesh.control.PipelineLifecycleManager;
import com.gpumesh.control.PipelineLifecycleManager.PipelineRecord;
import com.gpumesh.control.PipelineLifecycleManager.PipelineState;
import com.gpumesh.control.PipelineLifecycleManager.SecurityMode;
import com.gpumesh.control.PipelineLifecycleManager.StageSpec;

import java.sql.Timestamp;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Repository;

/**
 * JDBC repository for durable pipelines and pipeline_stages tables
 * (ARCHITECTURE_v2.1 §7.3, §17).
 */
@Repository
public class PipelineRepository {

    private final JdbcTemplate jdbc;
    private final NodeRepository nodeRepository;

    public PipelineRepository(JdbcTemplate jdbc, NodeRepository nodeRepository) {
        this.jdbc = jdbc;
        this.nodeRepository = nodeRepository;
    }

    /** Upserts a pipeline row and replaces its stage rows for the current generation. */
    public void savePipeline(PipelineRecord record) {
        jdbc.update("""
                INSERT INTO pipelines (id, model_version_id, generation, state, updated_at)
                VALUES (?::uuid, ?::uuid, ?, ?, ?)
                ON CONFLICT (id) DO UPDATE SET
                    generation = EXCLUDED.generation,
                    state = EXCLUDED.state,
                    updated_at = EXCLUDED.updated_at
                """,
                record.pipelineId(),
                SessionRepository.DEFAULT_MODEL_VERSION_ID,
                record.generation(),
                record.state().name(),
                Timestamp.from(record.updatedAt()));
        jdbc.update(
                "DELETE FROM pipeline_stages WHERE pipeline_id = ?::uuid AND generation = ?",
                record.pipelineId(),
                record.generation());
        for (StageSpec stage : record.stages()) {
            nodeRepository.ensureNodeRow(stage.nodeId());
            jdbc.update("""
                    INSERT INTO pipeline_stages (
                        pipeline_id, generation, stage_index, node_id, role,
                        layer_start, layer_end, backend, gpu_layers)
                    VALUES (?::uuid, ?, ?, ?::uuid, ?, ?, ?, ?, ?)
                    ON CONFLICT (pipeline_id, generation, stage_index) DO UPDATE SET
                        node_id = EXCLUDED.node_id,
                        role = EXCLUDED.role,
                        layer_start = EXCLUDED.layer_start,
                        layer_end = EXCLUDED.layer_end,
                        backend = EXCLUDED.backend,
                        gpu_layers = EXCLUDED.gpu_layers
                    """,
                    record.pipelineId(),
                    record.generation(),
                    stage.stageIndex(),
                    stage.nodeId(),
                    stage.role().name(),
                    stage.startLayer(),
                    stage.endLayer(),
                    stage.backend(),
                    stage.gpuLayers());
        }
    }

    /** Loads a durable pipeline with its stages for the current generation. */
    public Optional<PipelineRecord> findPipeline(String pipelineId) {
        return jdbc.query("""
                SELECT id::text, generation, state, updated_at
                FROM pipelines WHERE id = ?::uuid
                """,
                rs -> {
                    if (!rs.next()) {
                        return Optional.empty();
                    }
                    String id = rs.getString(1);
                    long generation = rs.getLong(2);
                    PipelineState state = PipelineState.valueOf(rs.getString(3));
                    java.time.Instant updatedAt = rs.getTimestamp(4).toInstant();
                    List<StageSpec> stages = new ArrayList<>(jdbc.query("""
                            SELECT node_id::text, stage_index, role, layer_start, layer_end, backend, gpu_layers
                            FROM pipeline_stages
                            WHERE pipeline_id = ?::uuid AND generation = ?
                            ORDER BY stage_index
                            """,
                            (stageRs, rowNum) -> {
                                String nodeId = stageRs.getString(1);
                                return new StageSpec(
                                        nodeId,
                                        nodeId,
                                        com.gpumesh.model.DomainTypes.StageRole.valueOf(stageRs.getString(3)),
                                        stageRs.getInt(2),
                                        stageRs.getInt(4),
                                        stageRs.getInt(5),
                                        stageRs.getString(6),
                                        stageRs.getInt(7));
                            },
                            id,
                            generation));
                    return Optional.of(new PipelineRecord(
                            id,
                            generation,
                            SessionRepository.DEFAULT_MODEL_ID,
                            "v1",
                            state,
                            stages,
                            updatedAt,
                            SecurityMode.MTLS));
                },
                pipelineId);
    }
}
