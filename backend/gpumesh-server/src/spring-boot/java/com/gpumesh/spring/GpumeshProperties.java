package com.gpumesh.spring;

import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * Configuration properties for the unified Spring Boot + gRPC Coordinator runtime (v2.1, Target 4).
 */
@ConfigurationProperties(prefix = "gpumesh.spring")
public class GpumeshProperties {

    private String clusterId = "gpumesh-local";
    private String bindHost = "127.0.0.1";
    private int mtlsPort = 9443;
    private int enrollmentPort = 9444;
    private String caDir;

    public GpumeshProperties() {
    }

    public String getClusterId() {
        return clusterId;
    }

    public void setClusterId(String clusterId) {
        this.clusterId = clusterId;
    }

    public String getBindHost() {
        return bindHost;
    }

    public void setBindHost(String bindHost) {
        this.bindHost = bindHost;
    }

    public int getMtlsPort() {
        return mtlsPort;
    }

    public void setMtlsPort(int mtlsPort) {
        this.mtlsPort = mtlsPort;
    }

    public int getEnrollmentPort() {
        return enrollmentPort;
    }

    public void setEnrollmentPort(int enrollmentPort) {
        this.enrollmentPort = enrollmentPort;
    }

    public String getCaDir() {
        return caDir;
    }

    public void setCaDir(String caDir) {
        this.caDir = caDir;
    }
}
