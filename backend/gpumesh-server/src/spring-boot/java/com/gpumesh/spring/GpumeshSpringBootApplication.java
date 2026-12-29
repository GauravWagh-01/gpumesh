package com.gpumesh.spring;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.actuate.autoconfigure.security.servlet.ManagementWebSecurityAutoConfiguration;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.autoconfigure.data.jpa.JpaRepositoriesAutoConfiguration;
import org.springframework.boot.autoconfigure.orm.jpa.HibernateJpaAutoConfiguration;
import org.springframework.boot.autoconfigure.security.servlet.SecurityAutoConfiguration;
import org.springframework.boot.autoconfigure.security.servlet.UserDetailsServiceAutoConfiguration;
import org.springframework.boot.context.properties.EnableConfigurationProperties;

/**
 * Unified GPUmesh v2.1 Coordinator runtime (Target 4):
 * Spring Boot REST/SSE control plane, mTLS gRPC NodeEnrollment/NodeControl services,
 * and Flyway-managed PostgreSQL persistence.
 */
@SpringBootApplication(exclude = {
        SecurityAutoConfiguration.class,
        UserDetailsServiceAutoConfiguration.class,
        ManagementWebSecurityAutoConfiguration.class,
        HibernateJpaAutoConfiguration.class,
        JpaRepositoriesAutoConfiguration.class
})
@EnableConfigurationProperties(GpumeshProperties.class)
public class GpumeshSpringBootApplication {

    public GpumeshSpringBootApplication() {
    }

    public static void main(String[] args) {
        SpringApplication.run(GpumeshSpringBootApplication.class, args);
    }
}
