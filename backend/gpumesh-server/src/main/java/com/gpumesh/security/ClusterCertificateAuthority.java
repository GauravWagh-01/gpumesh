package com.gpumesh.security;

import javax.net.ssl.KeyManagerFactory;
import javax.net.ssl.SSLContext;
import javax.net.ssl.SSLEngine;
import javax.net.ssl.TrustManager;
import javax.net.ssl.TrustManagerFactory;
import javax.net.ssl.X509ExtendedTrustManager;
import javax.net.ssl.X509TrustManager;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.math.BigInteger;
import java.net.InetAddress;
import java.net.Socket;
import java.net.UnknownHostException;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.attribute.PosixFileAttributeView;
import java.nio.file.attribute.PosixFilePermissions;
import java.security.GeneralSecurityException;
import java.security.KeyFactory;
import java.security.KeyPair;
import java.security.KeyPairGenerator;
import java.security.KeyStore;
import java.security.MessageDigest;
import java.security.PrivateKey;
import java.security.PublicKey;
import java.security.SecureRandom;
import java.security.Signature;
import java.security.cert.Certificate;
import java.security.cert.CertificateException;
import java.security.cert.CertificateFactory;
import java.security.cert.X509Certificate;
import java.security.spec.ECGenParameterSpec;
import java.security.spec.PKCS8EncodedKeySpec;
import java.security.spec.X509EncodedKeySpec;
import java.time.Duration;
import java.time.Instant;
import java.time.ZoneOffset;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.Collection;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.function.Predicate;

/**
 * Pure JDK 25 Cluster Certificate Authority for GPUmesh v2.1.
 *
 * <p>Manages an ECDSA P-256 ({@code secp256r1} / {@code SHA256withECDSA}) Root CA,
 * provides a minimal standards-compliant DER/ASN.1 + PEM codec for PKCS#10 CSRs
 * and X.509 v3 certificates, and builds TLS 1.3 mTLS {@link SSLContext} instances
 * with certificate revocation enforcement.</p>
 */
public final class ClusterCertificateAuthority {

    public static final String EC_CURVE = "secp256r1";
    public static final String SIGNATURE_ALGORITHM = "SHA256withECDSA";
    public static final Duration DEFAULT_CA_VALIDITY = Duration.ofDays(3650);
    public static final Duration DEFAULT_NODE_CERT_VALIDITY = Duration.ofDays(7);

    private static final String OID_ECDSA_WITH_SHA256 = "1.2.840.10045.4.3.2";
    private static final String OID_EC_PUBLIC_KEY = "1.2.840.10045.2.1";
    private static final String OID_RSA_ENCRYPTION = "1.2.840.113549.1.1.1";
    private static final String OID_COMMON_NAME = "2.5.4.3";
    private static final String OID_EXTENSION_REQUEST = "1.2.840.113549.1.9.14";

    private static final String OID_SUBJECT_KEY_ID = "2.5.29.14";
    private static final String OID_KEY_USAGE = "2.5.29.15";
    private static final String OID_SUBJECT_ALT_NAME = "2.5.29.17";
    private static final String OID_BASIC_CONSTRAINTS = "2.5.29.19";
    private static final String OID_AUTHORITY_KEY_ID = "2.5.29.35";
    private static final String OID_EXT_KEY_USAGE = "2.5.29.37";

    private static final String OID_SERVER_AUTH = "1.3.6.1.5.5.7.3.1";
    private static final String OID_CLIENT_AUTH = "1.3.6.1.5.5.7.3.2";

    private static final HexFormat LOWER_HEX = HexFormat.of();
    private static final Base64.Encoder PEM_ENCODER = Base64.getMimeEncoder(64, "\n".getBytes(StandardCharsets.US_ASCII));
    private static final DateTimeFormatter UTC_TIME_FMT = DateTimeFormatter.ofPattern("yyMMddHHmmss'Z'", Locale.ROOT);
    private static final DateTimeFormatter GEN_TIME_FMT = DateTimeFormatter.ofPattern("yyyyMMddHHmmss'Z'", Locale.ROOT);

    private static final SecureRandom RANDOM = new SecureRandom();

    /** Parsed and signature-verified PKCS#10 Certificate Signing Request. */
    public record ParsedCsr(String commonName, PublicKey publicKey, List<String> sanUris) {
    }

    private final KeyPair caKeyPair;
    private final X509Certificate caCertificate;
    private final String caCertificatePem;
    private final String caFingerprintSha256;
    private final byte[] caSubjectKeyId;

    private ClusterCertificateAuthority(KeyPair caKeyPair, X509Certificate caCertificate) {
        this.caKeyPair = Objects.requireNonNull(caKeyPair, "caKeyPair must not be null");
        this.caCertificate = Objects.requireNonNull(caCertificate, "caCertificate must not be null");
        try {
            byte[] der = caCertificate.getEncoded();
            this.caCertificatePem = toPem("CERTIFICATE", der);
            this.caFingerprintSha256 = sha256Hex(der);
            this.caSubjectKeyId = computeSubjectKeyIdentifier(caCertificate.getPublicKey());
        } catch (GeneralSecurityException ex) {
            throw new IllegalStateException("Failed to initialize ClusterCertificateAuthority", ex);
        }
    }

    /** Generates a new ECDSA P-256 ({@code secp256r1}) key pair. */
    public static KeyPair generateEcP256KeyPair() {
        try {
            KeyPairGenerator kpg = KeyPairGenerator.getInstance("EC");
            kpg.initialize(new ECGenParameterSpec(EC_CURVE), RANDOM);
            return kpg.generateKeyPair();
        } catch (GeneralSecurityException ex) {
            throw new IllegalStateException("Failed to generate ECDSA P-256 key pair", ex);
        }
    }

    /** Creates a new self-signed Root CA with a 10-year validity period. */
    public static ClusterCertificateAuthority createSelfSigned(String commonName) {
        return createSelfSigned(commonName, DEFAULT_CA_VALIDITY);
    }

    /** Creates a new self-signed Root CA with the specified validity duration. */
    public static ClusterCertificateAuthority createSelfSigned(String commonName, Duration validity) {
        if (commonName == null || commonName.isBlank()) {
            throw new IllegalArgumentException("commonName must not be blank");
        }
        Objects.requireNonNull(validity, "validity must not be null");
        if (validity.isZero() || validity.isNegative()) {
            throw new IllegalArgumentException("validity must be positive");
        }
        KeyPair keyPair = generateEcP256KeyPair();
        Instant now = Instant.now();
        Instant notAfter = now.plus(validity);
        BigInteger serial = generateSerialNumber();
        byte[] subjectKeyId = computeSubjectKeyIdentifier(keyPair.getPublic());

        List<byte[]> extensions = List.of(
                encodeExtension(OID_BASIC_CONSTRAINTS, true, Der.sequence(Der.booleanValue(true))),
                encodeExtension(OID_KEY_USAGE, true, Der.bitString(1, new byte[]{0x06})),
                encodeExtension(OID_SUBJECT_KEY_ID, false, Der.octetString(subjectKeyId))
        );

        byte[] name = encodeCommonNameRdn(commonName);
        X509Certificate cert = buildAndSignCertificate(
                serial, name, now, notAfter, name, keyPair.getPublic(), extensions, keyPair.getPrivate());
        return new ClusterCertificateAuthority(keyPair, cert);
    }

    /** Loads an existing Cluster CA from PEM-encoded certificate and PKCS#8 private key. */
    public static ClusterCertificateAuthority fromPem(String caCertPem, String caPrivateKeyPem) {
        X509Certificate cert = parseCertificatePem(caCertPem);
        PrivateKey privateKey = parsePrivateKeyPem(caPrivateKeyPem);
        return fromKeyPair(new KeyPair(cert.getPublicKey(), privateKey), cert);
    }

    /**
     * Loads an existing Cluster CA from {@code caDir} ({@code ca.crt.pem} and {@code ca.key.pem})
     * or creates and persists a new self-signed Root CA with the default 10-year validity.
     */
    public static ClusterCertificateAuthority loadOrCreate(Path caDir, String commonName) {
        return loadOrCreate(caDir, commonName, DEFAULT_CA_VALIDITY);
    }

    /**
     * Loads an existing Cluster CA from {@code caDir} ({@code ca.crt.pem} and {@code ca.key.pem})
     * or creates and persists a new self-signed Root CA with the specified validity duration.
     */
    public static ClusterCertificateAuthority loadOrCreate(Path caDir, String commonName, Duration validity) {
        Objects.requireNonNull(caDir, "caDir must not be null");
        if (commonName == null || commonName.isBlank()) {
            throw new IllegalArgumentException("commonName must not be blank");
        }
        Objects.requireNonNull(validity, "validity must not be null");
        if (validity.isZero() || validity.isNegative()) {
            throw new IllegalArgumentException("validity must be positive");
        }

        Path crtPath = caDir.resolve("ca.crt.pem");
        Path keyPath = caDir.resolve("ca.key.pem");
        boolean crtExists = Files.exists(crtPath);
        boolean keyExists = Files.exists(keyPath);

        if (crtExists != keyExists) {
            throw new IllegalStateException(
                    "Partial CA state in " + caDir + ": expected both ca.crt.pem and ca.key.pem, found only "
                            + (crtExists ? "ca.crt.pem" : "ca.key.pem"));
        }

        try {
            if (crtExists) {
                if (!Files.isRegularFile(crtPath) || !Files.isRegularFile(keyPath)) {
                    throw new IllegalStateException(
                            "CA files must be regular files in " + caDir);
                }
                String certPem = Files.readString(crtPath, StandardCharsets.UTF_8);
                String keyPem = Files.readString(keyPath, StandardCharsets.UTF_8);
                return fromPem(certPem, keyPem);
            }

            Files.createDirectories(caDir);
            ClusterCertificateAuthority created = createSelfSigned(commonName, validity);
            writeAtomically(crtPath, created.caCertificatePem(), false);
            writeAtomically(keyPath, created.caPrivateKeyPem(), true);
            return created;
        } catch (IOException ex) {
            throw new IllegalStateException("Failed to load or create Cluster CA in " + caDir, ex);
        }
    }

    private static void writeAtomically(Path target, String content, boolean ownerOnlyPermissions) throws IOException {
        Path parent = target.getParent();
        Path tmp = Files.createTempFile(parent, target.getFileName().toString() + ".", ".tmp");
        try {
            if (ownerOnlyPermissions) {
                setOwnerOnlyPermissionsIfPosix(tmp);
            }
            Files.writeString(tmp, content, StandardCharsets.UTF_8);
            try {
                Files.move(tmp, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            } catch (AtomicMoveNotSupportedException ex) {
                Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING);
            }
            if (ownerOnlyPermissions) {
                setOwnerOnlyPermissionsIfPosix(target);
            }
        } catch (IOException | RuntimeException ex) {
            try {
                Files.deleteIfExists(tmp);
            } catch (IOException ignored) {
                // Best-effort cleanup of temp file.
            }
            throw ex;
        }
    }

    private static void setOwnerOnlyPermissionsIfPosix(Path path) throws IOException {
        PosixFileAttributeView posixView = Files.getFileAttributeView(path, PosixFileAttributeView.class);
        if (posixView != null) {
            posixView.setPermissions(PosixFilePermissions.fromString("rw-------"));
        }
    }

    /** Loads an existing Cluster CA from an existing key pair and X.509 certificate. */
    public static ClusterCertificateAuthority fromKeyPair(KeyPair caKeyPair, X509Certificate caCertificate) {
        try {
            caCertificate.verify(caKeyPair.getPublic());
        } catch (GeneralSecurityException ex) {
            throw new IllegalArgumentException("CA certificate does not match CA public key", ex);
        }
        return new ClusterCertificateAuthority(caKeyPair, caCertificate);
    }

    public X509Certificate caCertificate() {
        return caCertificate;
    }

    public String caCertificatePem() {
        return caCertificatePem;
    }

    public String caPrivateKeyPem() {
        return toPem(caKeyPair.getPrivate());
    }

    /** Returns the lowercase 64-character hex SHA-256 of the DER-encoded Root CA certificate. */
    public String caFingerprintSha256() {
        return caFingerprintSha256;
    }

    /** Signs a 7-day X.509 v3 node client certificate with SPIFFE SAN URI. */
    public X509Certificate signNodeCertificate(
            PublicKey subjectPublicKey,
            String commonName,
            String clusterId,
            String nodeId) {
        return signNodeCertificate(subjectPublicKey, commonName, clusterId, nodeId, Instant.now(), DEFAULT_NODE_CERT_VALIDITY);
    }

    /** Signs an X.509 v3 node client certificate with explicit validity window. */
    public X509Certificate signNodeCertificate(
            PublicKey subjectPublicKey,
            String commonName,
            String clusterId,
            String nodeId,
            Instant notBefore,
            Duration validity) {
        Objects.requireNonNull(subjectPublicKey, "subjectPublicKey must not be null");
        if (commonName == null || commonName.isBlank()) {
            throw new IllegalArgumentException("commonName must not be blank");
        }
        if (clusterId == null || clusterId.isBlank()) {
            throw new IllegalArgumentException("clusterId must not be blank");
        }
        if (nodeId == null || nodeId.isBlank()) {
            throw new IllegalArgumentException("nodeId must not be blank");
        }
        Objects.requireNonNull(notBefore, "notBefore must not be null");
        Objects.requireNonNull(validity, "validity must not be null");

        String spiffeUri = "spiffe://gpumesh/" + clusterId + "/node/" + nodeId;
        byte[] subjectKeyId = computeSubjectKeyIdentifier(subjectPublicKey);
        byte[] san = Der.sequence(Der.contextPrimitive(6, spiffeUri.getBytes(StandardCharsets.US_ASCII)));

        List<byte[]> extensions = List.of(
                encodeExtension(OID_BASIC_CONSTRAINTS, true, Der.sequence()),
                encodeExtension(OID_KEY_USAGE, true, Der.bitString(5, new byte[]{(byte) 0xA0})),
                encodeExtension(OID_EXT_KEY_USAGE, false, Der.sequence(Der.oid(OID_CLIENT_AUTH))),
                encodeExtension(OID_SUBJECT_KEY_ID, false, Der.octetString(subjectKeyId)),
                encodeExtension(OID_AUTHORITY_KEY_ID, false, Der.sequence(Der.contextPrimitive(0, caSubjectKeyId))),
                encodeExtension(OID_SUBJECT_ALT_NAME, false, san)
        );

        return buildAndSignCertificate(
                generateSerialNumber(),
                caCertificate.getSubjectX500Principal().getEncoded(),
                notBefore,
                notBefore.plus(validity),
                encodeCommonNameRdn(commonName),
                subjectPublicKey,
                extensions,
                caKeyPair.getPrivate());
    }

    /** Signs an X.509 v3 server certificate with DNS and IP SANs. */
    public X509Certificate signServerCertificate(
            PublicKey subjectPublicKey,
            String commonName,
            Duration validity,
            List<String> dnsNames,
            List<String> ipAddresses) {
        Objects.requireNonNull(subjectPublicKey, "subjectPublicKey must not be null");
        if (commonName == null || commonName.isBlank()) {
            throw new IllegalArgumentException("commonName must not be blank");
        }
        Objects.requireNonNull(validity, "validity must not be null");

        List<byte[]> sanEntries = new ArrayList<>();
        if (dnsNames != null) {
            for (String dns : dnsNames) {
                if (dns != null && !dns.isBlank()) {
                    sanEntries.add(Der.contextPrimitive(2, dns.getBytes(StandardCharsets.US_ASCII)));
                }
            }
        }
        if (ipAddresses != null) {
            for (String ip : ipAddresses) {
                if (ip != null && !ip.isBlank()) {
                    try {
                        byte[] addrBytes = InetAddress.getByName(ip).getAddress();
                        sanEntries.add(Der.contextPrimitive(7, addrBytes));
                    } catch (UnknownHostException ex) {
                        throw new IllegalArgumentException("Invalid IP address in SAN: " + ip, ex);
                    }
                }
            }
        }

        byte[] subjectKeyId = computeSubjectKeyIdentifier(subjectPublicKey);
        List<byte[]> extensions = new ArrayList<>();
        extensions.add(encodeExtension(OID_BASIC_CONSTRAINTS, true, Der.sequence()));
        extensions.add(encodeExtension(OID_KEY_USAGE, true, Der.bitString(5, new byte[]{(byte) 0xA0})));
        extensions.add(encodeExtension(OID_EXT_KEY_USAGE, false, Der.sequence(Der.oid(OID_SERVER_AUTH))));
        extensions.add(encodeExtension(OID_SUBJECT_KEY_ID, false, Der.octetString(subjectKeyId)));
        extensions.add(encodeExtension(OID_AUTHORITY_KEY_ID, false, Der.sequence(Der.contextPrimitive(0, caSubjectKeyId))));
        if (!sanEntries.isEmpty()) {
            extensions.add(encodeExtension(OID_SUBJECT_ALT_NAME, false, Der.sequence(sanEntries)));
        }

        Instant now = Instant.now();
        return buildAndSignCertificate(
                generateSerialNumber(),
                caCertificate.getSubjectX500Principal().getEncoded(),
                now,
                now.plus(validity),
                encodeCommonNameRdn(commonName),
                subjectPublicKey,
                extensions,
                caKeyPair.getPrivate());
    }

    /** Generates a PEM-encoded PKCS#10 Certificate Signing Request signed by {@code keyPair}. */
    public static String createPkcs10Csr(KeyPair keyPair, String commonName, String sanUri) {
        Objects.requireNonNull(keyPair, "keyPair must not be null");
        if (commonName == null || commonName.isBlank()) {
            throw new IllegalArgumentException("commonName must not be blank");
        }
        try {
            byte[] subject = encodeCommonNameRdn(commonName);
            byte[] spki = keyPair.getPublic().getEncoded();

            byte[] attributes;
            if (sanUri != null && !sanUri.isBlank()) {
                byte[] sanValue = Der.sequence(Der.contextPrimitive(6, sanUri.getBytes(StandardCharsets.US_ASCII)));
                byte[] extensions = Der.sequence(encodeExtension(OID_SUBJECT_ALT_NAME, false, sanValue));
                byte[] extReqAttr = Der.sequence(
                        Der.oid(OID_EXTENSION_REQUEST),
                        Der.set(extensions));
                attributes = Der.contextConstructed(0, extReqAttr);
            } else {
                attributes = Der.contextConstructed(0);
            }

            byte[] cri = Der.sequence(
                    Der.integer(BigInteger.ZERO),
                    subject,
                    spki,
                    attributes);

            Signature sig = Signature.getInstance(SIGNATURE_ALGORITHM);
            sig.initSign(keyPair.getPrivate(), RANDOM);
            sig.update(cri);
            byte[] sigBytes = sig.sign();

            byte[] csrDer = Der.sequence(
                    cri,
                    Der.sequence(Der.oid(OID_ECDSA_WITH_SHA256)),
                    Der.bitString(0, sigBytes));

            return toPem("CERTIFICATE REQUEST", csrDer);
        } catch (GeneralSecurityException ex) {
            throw new IllegalStateException("Failed to create PKCS#10 CSR", ex);
        }
    }

    /** Parses a PEM-encoded PKCS#10 CSR and verifies its proof-of-possession signature. */
    public static ParsedCsr parseAndVerifyCsr(String csrPem) {
        byte[] csrDer = decodePem(csrPem, "CERTIFICATE REQUEST");
        try {
            Der.Element outer = Der.parse(csrDer);
            List<Der.Element> outerSeq = outer.expectSequence();
            if (outerSeq.size() != 3) {
                throw new IllegalArgumentException("Invalid PKCS#10 CSR structure");
            }

            Der.Element criElement = outerSeq.get(0);
            Der.Element sigAlgElement = outerSeq.get(1);
            Der.Element sigElement = outerSeq.get(2);

            String sigAlgOid = sigAlgElement.expectSequence().get(0).asOid();
            String jcaSigAlg = oidToSignatureAlgorithm(sigAlgOid);
            byte[] sigBytes = sigElement.asBitStringBytes();

            List<Der.Element> criSeq = criElement.expectSequence();
            if (criSeq.size() < 3) {
                throw new IllegalArgumentException("Invalid CertificationRequestInfo");
            }
            if (!BigInteger.ZERO.equals(criSeq.get(0).asInteger())) {
                throw new IllegalArgumentException("Unsupported CSR version");
            }

            String commonName = extractCommonName(criSeq.get(1));
            byte[] spkiDer = criSeq.get(2).rawDer();
            PublicKey publicKey = decodeSubjectPublicKey(criSeq.get(2), spkiDer);

            Signature verifier = Signature.getInstance(jcaSigAlg);
            verifier.initVerify(publicKey);
            verifier.update(criElement.rawDer());
            if (!verifier.verify(sigBytes)) {
                throw new IllegalArgumentException("CSR proof-of-possession signature verification failed");
            }

            List<String> sanUris = new ArrayList<>();
            if (criSeq.size() >= 4) {
                extractSanUrisFromAttributes(criSeq.get(3), sanUris);
            }

            return new ParsedCsr(commonName, publicKey, List.copyOf(sanUris));
        } catch (GeneralSecurityException ex) {
            throw new IllegalArgumentException("Failed to verify CSR", ex);
        }
    }

    /**
     * Extracts {@code <nodeId>} from a certificate's SubjectAlternativeName URI
     * matching {@code spiffe://gpumesh/<clusterId>/node/<nodeId>}.
     * Returns {@code null} if no matching SPIFFE URI is present.
     */
    public static String extractSpiffeNodeId(X509Certificate cert) {
        if (cert == null) {
            return null;
        }
        try {
            Collection<List<?>> sans = cert.getSubjectAlternativeNames();
            if (sans == null) {
                return null;
            }
            for (List<?> entry : sans) {
                if (entry.size() >= 2 && Integer.valueOf(6).equals(entry.get(0)) && entry.get(1) instanceof String uri) {
                    String nodeId = parseSpiffeNodeId(uri);
                    if (nodeId != null) {
                        return nodeId;
                    }
                }
            }
            return null;
        } catch (GeneralSecurityException ex) {
            return null;
        }
    }

    /** Parses {@code spiffe://gpumesh/<clusterId>/node/<nodeId>} and returns {@code <nodeId>}, or {@code null}. */
    public static String parseSpiffeNodeId(String uri) {
        if (uri == null || !uri.startsWith("spiffe://gpumesh/")) {
            return null;
        }
        String rest = uri.substring("spiffe://gpumesh/".length());
        int marker = rest.indexOf("/node/");
        if (marker <= 0) {
            return null;
        }
        String nodeId = rest.substring(marker + "/node/".length());
        if (nodeId.isEmpty() || nodeId.indexOf('/') >= 0) {
            return null;
        }
        return nodeId;
    }

    /** Returns the canonical lowercase hex representation of a certificate's serial number. */
    public static String formatSerialHex(BigInteger serial) {
        Objects.requireNonNull(serial, "serial must not be null");
        return serial.toString(16).toLowerCase(Locale.ROOT);
    }

    /** Encodes an {@link X509Certificate} as PEM. */
    public static String toPem(X509Certificate certificate) {
        try {
            return toPem("CERTIFICATE", certificate.getEncoded());
        } catch (GeneralSecurityException ex) {
            throw new IllegalStateException("Failed to encode certificate", ex);
        }
    }

    /** Parses a PEM-encoded {@link X509Certificate}. */
    public static X509Certificate parseCertificatePem(String certPem) {
        byte[] der = decodePem(certPem, "CERTIFICATE");
        try {
            CertificateFactory cf = CertificateFactory.getInstance("X.509");
            return (X509Certificate) cf.generateCertificate(new ByteArrayInputStream(der));
        } catch (CertificateException ex) {
            throw new IllegalArgumentException("Invalid X.509 certificate PEM", ex);
        }
    }

    /** Encodes a PKCS#8 {@link PrivateKey} as PEM. */
    public static String toPem(PrivateKey privateKey) {
        return toPem("PRIVATE KEY", privateKey.getEncoded());
    }

    /** Parses a PKCS#8 PEM-encoded EC {@link PrivateKey}. */
    public static PrivateKey parsePrivateKeyPem(String privateKeyPem) {
        byte[] der = decodePem(privateKeyPem, "PRIVATE KEY");
        try {
            return KeyFactory.getInstance("EC").generatePrivate(new PKCS8EncodedKeySpec(der));
        } catch (GeneralSecurityException ex) {
            throw new IllegalArgumentException("Invalid PKCS#8 EC private key PEM", ex);
        }
    }

    /**
     * Creates a TLS 1.3 server {@link SSLContext} presenting {@code serverCert} and enforcing
     * client certificate trust against the Cluster CA plus revocation checks via {@code isSerialRevoked}.
     */
    public SSLContext createServerSslContext(
            KeyPair serverKey,
            X509Certificate serverCert,
            Predicate<String> isSerialRevoked) {
        Objects.requireNonNull(serverKey, "serverKey must not be null");
        Objects.requireNonNull(serverCert, "serverCert must not be null");
        Objects.requireNonNull(isSerialRevoked, "isSerialRevoked must not be null");
        return buildTls13SslContext(serverKey, serverCert, isSerialRevoked);
    }

    /**
     * Creates a TLS 1.3 client {@link SSLContext} presenting {@code clientCert} and trusting
     * only the Cluster CA certificate.
     */
    public SSLContext createClientSslContext(KeyPair clientKey, X509Certificate clientCert) {
        Objects.requireNonNull(clientKey, "clientKey must not be null");
        Objects.requireNonNull(clientCert, "clientCert must not be null");
        return buildTls13SslContext(clientKey, clientCert, serial -> false);
    }

    private SSLContext buildTls13SslContext(
            KeyPair leafKey,
            X509Certificate leafCert,
            Predicate<String> isSerialRevoked) {
        try {
            char[] emptyPass = new char[0];
            KeyStore identityStore = KeyStore.getInstance("PKCS12");
            identityStore.load(null, emptyPass);
            identityStore.setKeyEntry(
                    "identity",
                    leafKey.getPrivate(),
                    emptyPass,
                    new Certificate[]{leafCert, caCertificate});

            KeyManagerFactory kmf = KeyManagerFactory.getInstance(KeyManagerFactory.getDefaultAlgorithm());
            kmf.init(identityStore, emptyPass);

            KeyStore trustStore = KeyStore.getInstance("PKCS12");
            trustStore.load(null, emptyPass);
            trustStore.setCertificateEntry("cluster-ca", caCertificate);

            TrustManagerFactory tmf = TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm());
            tmf.init(trustStore);

            X509TrustManager pkixTrustManager = findX509TrustManager(tmf.getTrustManagers());
            X509ExtendedTrustManager revokingTrustManager = new RevocationCheckingTrustManager(pkixTrustManager, isSerialRevoked);

            SSLContext sslContext = SSLContext.getInstance("TLSv1.3");
            sslContext.init(kmf.getKeyManagers(), new TrustManager[]{revokingTrustManager}, RANDOM);
            return sslContext;
        } catch (Exception ex) {
            throw new IllegalStateException("Failed to create TLS 1.3 SSLContext", ex);
        }
    }

    private static X509TrustManager findX509TrustManager(TrustManager[] managers) {
        for (TrustManager tm : managers) {
            if (tm instanceof X509TrustManager x509) {
                return x509;
            }
        }
        throw new IllegalStateException("No X509TrustManager available");
    }

    private static final class RevocationCheckingTrustManager extends X509ExtendedTrustManager {
        private final X509TrustManager delegate;
        private final Predicate<String> isSerialRevoked;

        RevocationCheckingTrustManager(X509TrustManager delegate, Predicate<String> isSerialRevoked) {
            this.delegate = delegate;
            this.isSerialRevoked = isSerialRevoked;
        }

        @Override
        public void checkClientTrusted(X509Certificate[] chain, String authType) throws CertificateException {
            delegate.checkClientTrusted(chain, authType);
            checkNotRevoked(chain);
        }

        @Override
        public void checkServerTrusted(X509Certificate[] chain, String authType) throws CertificateException {
            delegate.checkServerTrusted(chain, authType);
            checkNotRevoked(chain);
        }

        @Override
        public void checkClientTrusted(X509Certificate[] chain, String authType, Socket socket) throws CertificateException {
            if (delegate instanceof X509ExtendedTrustManager ext) {
                ext.checkClientTrusted(chain, authType, socket);
            } else {
                delegate.checkClientTrusted(chain, authType);
            }
            checkNotRevoked(chain);
        }

        @Override
        public void checkServerTrusted(X509Certificate[] chain, String authType, Socket socket) throws CertificateException {
            if (delegate instanceof X509ExtendedTrustManager ext) {
                ext.checkServerTrusted(chain, authType, socket);
            } else {
                delegate.checkServerTrusted(chain, authType);
            }
            checkNotRevoked(chain);
        }

        @Override
        public void checkClientTrusted(X509Certificate[] chain, String authType, SSLEngine engine) throws CertificateException {
            if (delegate instanceof X509ExtendedTrustManager ext) {
                ext.checkClientTrusted(chain, authType, engine);
            } else {
                delegate.checkClientTrusted(chain, authType);
            }
            checkNotRevoked(chain);
        }

        @Override
        public void checkServerTrusted(X509Certificate[] chain, String authType, SSLEngine engine) throws CertificateException {
            if (delegate instanceof X509ExtendedTrustManager ext) {
                ext.checkServerTrusted(chain, authType, engine);
            } else {
                delegate.checkServerTrusted(chain, authType);
            }
            checkNotRevoked(chain);
        }

        @Override
        public X509Certificate[] getAcceptedIssuers() {
            return delegate.getAcceptedIssuers();
        }

        private void checkNotRevoked(X509Certificate[] chain) throws CertificateException {
            if (chain == null || chain.length == 0) {
                throw new CertificateException("Empty certificate chain");
            }
            for (X509Certificate cert : chain) {
                String serialHex = formatSerialHex(cert.getSerialNumber());
                if (isSerialRevoked.test(serialHex)) {
                    throw new CertificateException("Certificate serial is revoked: " + serialHex);
                }
            }
        }
    }

    private static X509Certificate buildAndSignCertificate(
            BigInteger serial,
            byte[] issuerDer,
            Instant notBefore,
            Instant notAfter,
            byte[] subjectDer,
            PublicKey subjectPublicKey,
            List<byte[]> extensions,
            PrivateKey signingKey) {
        try {
            byte[] tbs = Der.sequence(
                    Der.contextConstructed(0, Der.integer(BigInteger.valueOf(2))),
                    Der.integer(serial),
                    Der.sequence(Der.oid(OID_ECDSA_WITH_SHA256)),
                    issuerDer,
                    Der.sequence(encodeTime(notBefore), encodeTime(notAfter)),
                    subjectDer,
                    subjectPublicKey.getEncoded(),
                    Der.contextConstructed(3, Der.sequence(extensions)));

            Signature sig = Signature.getInstance(SIGNATURE_ALGORITHM);
            sig.initSign(signingKey, RANDOM);
            sig.update(tbs);
            byte[] sigBytes = sig.sign();

            byte[] certDer = Der.sequence(
                    tbs,
                    Der.sequence(Der.oid(OID_ECDSA_WITH_SHA256)),
                    Der.bitString(0, sigBytes));

            CertificateFactory cf = CertificateFactory.getInstance("X.509");
            return (X509Certificate) cf.generateCertificate(new ByteArrayInputStream(certDer));
        } catch (GeneralSecurityException ex) {
            throw new IllegalStateException("Failed to build and sign X.509 certificate", ex);
        }
    }

    private static BigInteger generateSerialNumber() {
        BigInteger serial = new BigInteger(127, RANDOM);
        return serial.signum() <= 0 ? BigInteger.ONE : serial;
    }

    private static byte[] encodeCommonNameRdn(String commonName) {
        byte[] attr = Der.sequence(Der.oid(OID_COMMON_NAME), Der.utf8String(commonName));
        return Der.sequence(Der.set(attr));
    }

    private static byte[] encodeExtension(String oid, boolean critical, byte[] valueDer) {
        if (critical) {
            return Der.sequence(Der.oid(oid), Der.booleanValue(true), Der.octetString(valueDer));
        }
        return Der.sequence(Der.oid(oid), Der.octetString(valueDer));
    }

    private static byte[] encodeTime(Instant instant) {
        ZonedDateTime utc = instant.atZone(ZoneOffset.UTC);
        if (utc.getYear() >= 1950 && utc.getYear() <= 2049) {
            return Der.tlv(0x17, UTC_TIME_FMT.format(utc).getBytes(StandardCharsets.US_ASCII));
        }
        return Der.tlv(0x18, GEN_TIME_FMT.format(utc).getBytes(StandardCharsets.US_ASCII));
    }

    private static byte[] computeSubjectKeyIdentifier(PublicKey publicKey) {
        try {
            Der.Element spki = Der.parse(publicKey.getEncoded());
            byte[] bitStringPayload = spki.expectSequence().get(1).asBitStringBytes();
            return MessageDigest.getInstance("SHA-1").digest(bitStringPayload);
        } catch (GeneralSecurityException ex) {
            throw new IllegalStateException("Failed to compute SubjectKeyIdentifier", ex);
        }
    }

    private static PublicKey decodeSubjectPublicKey(Der.Element spkiElement, byte[] spkiDer) throws GeneralSecurityException {
        List<Der.Element> seq = spkiElement.expectSequence();
        String algOid = seq.get(0).expectSequence().get(0).asOid();
        String keyAlg = switch (algOid) {
            case OID_EC_PUBLIC_KEY -> "EC";
            case OID_RSA_ENCRYPTION -> "RSA";
            default -> throw new IllegalArgumentException("Unsupported public key OID: " + algOid);
        };
        return KeyFactory.getInstance(keyAlg).generatePublic(new X509EncodedKeySpec(spkiDer));
    }

    private static String oidToSignatureAlgorithm(String oid) {
        return switch (oid) {
            case OID_ECDSA_WITH_SHA256 -> SIGNATURE_ALGORITHM;
            case "1.2.840.113549.1.1.11" -> "SHA256withRSA";
            default -> throw new IllegalArgumentException("Unsupported signature algorithm OID: " + oid);
        };
    }

    private static String extractCommonName(Der.Element nameElement) {
        for (Der.Element rdn : nameElement.expectSequence()) {
            for (Der.Element atv : rdn.expectSet()) {
                List<Der.Element> pair = atv.expectSequence();
                if (pair.size() >= 2 && OID_COMMON_NAME.equals(pair.get(0).asOid())) {
                    return pair.get(1).asString();
                }
            }
        }
        return null;
    }

    private static void extractSanUrisFromAttributes(Der.Element attributesElement, List<String> sanUris) {
        if ((attributesElement.tag() & 0xFF) != 0xA0) {
            return;
        }
        for (Der.Element attr : attributesElement.children()) {
            List<Der.Element> attrSeq = attr.expectSequence();
            if (attrSeq.size() >= 2 && OID_EXTENSION_REQUEST.equals(attrSeq.get(0).asOid())) {
                for (Der.Element extSeqWrap : attrSeq.get(1).expectSet()) {
                    for (Der.Element ext : extSeqWrap.expectSequence()) {
                        List<Der.Element> extFields = ext.expectSequence();
                        if (!extFields.isEmpty() && OID_SUBJECT_ALT_NAME.equals(extFields.get(0).asOid())) {
                            byte[] sanOctets = extFields.get(extFields.size() - 1).asOctetString();
                            for (Der.Element gn : Der.parse(sanOctets).expectSequence()) {
                                if ((gn.tag() & 0xFF) == 0x86) {
                                    sanUris.add(new String(gn.valueBytes(), StandardCharsets.US_ASCII));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    static String sha256Hex(byte[] data) {
        try {
            return LOWER_HEX.formatHex(MessageDigest.getInstance("SHA-256").digest(data));
        } catch (GeneralSecurityException ex) {
            throw new IllegalStateException("SHA-256 unavailable", ex);
        }
    }

    private static String toPem(String type, byte[] der) {
        return "-----BEGIN " + type + "-----\n"
                + PEM_ENCODER.encodeToString(der)
                + "\n-----END " + type + "-----\n";
    }

    private static byte[] decodePem(String pem, String expectedType) {
        if (pem == null || pem.isBlank()) {
            throw new IllegalArgumentException(expectedType + " PEM must not be blank");
        }
        String beginMarker = "-----BEGIN " + expectedType + "-----";
        String endMarker = "-----END " + expectedType + "-----";
        int start = pem.indexOf(beginMarker);
        int end = pem.indexOf(endMarker);
        if (start < 0 || end <= start) {
            throw new IllegalArgumentException("Missing PEM markers for " + expectedType);
        }
        String body = pem.substring(start + beginMarker.length(), end).replaceAll("\\s+", "");
        return Base64.getDecoder().decode(body);
    }

    /** Minimal DER/ASN.1 encoder and parser for X.509 v3 and PKCS#10. */
    private static final class Der {
        private static final int TAG_BOOLEAN = 0x01;
        private static final int TAG_INTEGER = 0x02;
        private static final int TAG_BIT_STRING = 0x03;
        private static final int TAG_OCTET_STRING = 0x04;
        private static final int TAG_OID = 0x06;
        private static final int TAG_UTF8_STRING = 0x0C;
        private static final int TAG_PRINTABLE_STRING = 0x13;
        private static final int TAG_IA5_STRING = 0x16;
        private static final int TAG_SEQUENCE = 0x30;
        private static final int TAG_SET = 0x31;

        static byte[] booleanValue(boolean value) {
            return tlv(TAG_BOOLEAN, new byte[]{(byte) (value ? 0xFF : 0x00)});
        }

        static byte[] integer(BigInteger value) {
            return tlv(TAG_INTEGER, value.toByteArray());
        }

        static byte[] bitString(int unusedBits, byte[] bytes) {
            byte[] content = new byte[bytes.length + 1];
            content[0] = (byte) unusedBits;
            System.arraycopy(bytes, 0, content, 1, bytes.length);
            return tlv(TAG_BIT_STRING, content);
        }

        static byte[] octetString(byte[] bytes) {
            return tlv(TAG_OCTET_STRING, bytes);
        }

        static byte[] utf8String(String value) {
            return tlv(TAG_UTF8_STRING, value.getBytes(StandardCharsets.UTF_8));
        }

        static byte[] oid(String oid) {
            String[] parts = oid.split("\\.");
            if (parts.length < 2) {
                throw new IllegalArgumentException("Invalid OID: " + oid);
            }
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            int first = Integer.parseInt(parts[0]);
            int second = Integer.parseInt(parts[1]);
            writeBase128(out, first * 40 + second);
            for (int i = 2; i < parts.length; i++) {
                writeBase128(out, Integer.parseInt(parts[i]));
            }
            return tlv(TAG_OID, out.toByteArray());
        }

        static byte[] sequence(byte[]... items) {
            return concatTlv(TAG_SEQUENCE, Arrays.asList(items));
        }

        static byte[] sequence(List<byte[]> items) {
            return concatTlv(TAG_SEQUENCE, items);
        }

        static byte[] set(byte[]... items) {
            return concatTlv(TAG_SET, Arrays.asList(items));
        }

        static byte[] contextConstructed(int tagNumber, byte[]... items) {
            return concatTlv(0xA0 | tagNumber, Arrays.asList(items));
        }

        static byte[] contextPrimitive(int tagNumber, byte[] content) {
            return tlv(0x80 | tagNumber, content);
        }

        static byte[] concatTlv(int tag, List<byte[]> items) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            for (byte[] item : items) {
                out.writeBytes(item);
            }
            return tlv(tag, out.toByteArray());
        }

        static byte[] tlv(int tag, byte[] content) {
            ByteArrayOutputStream out = new ByteArrayOutputStream(content.length + 6);
            out.write(tag);
            int len = content.length;
            if (len < 128) {
                out.write(len);
            } else {
                int numBytes = (32 - Integer.numberOfLeadingZeros(len) + 7) / 8;
                out.write(0x80 | numBytes);
                for (int i = numBytes - 1; i >= 0; i--) {
                    out.write((len >>> (i * 8)) & 0xFF);
                }
            }
            out.writeBytes(content);
            return out.toByteArray();
        }

        private static void writeBase128(ByteArrayOutputStream out, int value) {
            if (value < 0x80) {
                out.write(value);
                return;
            }
            byte[] buf = new byte[5];
            int idx = buf.length;
            buf[--idx] = (byte) (value & 0x7F);
            value >>>= 7;
            while (value > 0) {
                buf[--idx] = (byte) ((value & 0x7F) | 0x80);
                value >>>= 7;
            }
            out.write(buf, idx, buf.length - idx);
        }

        static Element parse(byte[] der) {
            Element[] parsed = parseAt(der, 0);
            if (parsed[0].end != der.length) {
                throw new IllegalArgumentException("Trailing bytes after DER element");
            }
            return parsed[0];
        }

        private static Element[] parseAt(byte[] data, int offset) {
            if (offset >= data.length) {
                throw new IllegalArgumentException("Unexpected end of DER data");
            }
            int tag = data[offset] & 0xFF;
            int pos = offset + 1;
            if (pos >= data.length) {
                throw new IllegalArgumentException("Truncated DER length");
            }
            int firstLen = data[pos++] & 0xFF;
            int length;
            if ((firstLen & 0x80) == 0) {
                length = firstLen;
            } else {
                int numBytes = firstLen & 0x7F;
                if (numBytes == 0 || numBytes > 4 || pos + numBytes > data.length) {
                    throw new IllegalArgumentException("Invalid DER length encoding");
                }
                length = 0;
                for (int i = 0; i < numBytes; i++) {
                    length = (length << 8) | (data[pos++] & 0xFF);
                }
            }
            int end = pos + length;
            if (end > data.length || length < 0) {
                throw new IllegalArgumentException("DER length exceeds input");
            }
            return new Element[]{new Element(data, offset, pos, end, tag)};
        }

        static final class Element {
            private final byte[] data;
            private final int start;
            private final int contentStart;
            private final int end;
            private final int tag;

            Element(byte[] data, int start, int contentStart, int end, int tag) {
                this.data = data;
                this.start = start;
                this.contentStart = contentStart;
                this.end = end;
                this.tag = tag;
            }

            int tag() {
                return tag;
            }

            byte[] rawDer() {
                return Arrays.copyOfRange(data, start, end);
            }

            byte[] valueBytes() {
                return Arrays.copyOfRange(data, contentStart, end);
            }

            List<Element> children() {
                List<Element> list = new ArrayList<>();
                int pos = contentStart;
                while (pos < end) {
                    Element child = parseAt(data, pos)[0];
                    list.add(child);
                    pos = child.end;
                }
                return list;
            }

            List<Element> expectSequence() {
                if (tag != TAG_SEQUENCE) {
                    throw new IllegalArgumentException("Expected SEQUENCE, got tag 0x" + Integer.toHexString(tag));
                }
                return children();
            }

            List<Element> expectSet() {
                if (tag != TAG_SET) {
                    throw new IllegalArgumentException("Expected SET, got tag 0x" + Integer.toHexString(tag));
                }
                return children();
            }

            BigInteger asInteger() {
                if (tag != TAG_INTEGER || contentStart == end) {
                    throw new IllegalArgumentException("Expected INTEGER");
                }
                return new BigInteger(Arrays.copyOfRange(data, contentStart, end));
            }

            byte[] asBitStringBytes() {
                if (tag != TAG_BIT_STRING || contentStart >= end) {
                    throw new IllegalArgumentException("Expected BIT STRING");
                }
                return Arrays.copyOfRange(data, contentStart + 1, end);
            }

            byte[] asOctetString() {
                if (tag != TAG_OCTET_STRING) {
                    throw new IllegalArgumentException("Expected OCTET STRING");
                }
                return valueBytes();
            }

            String asOid() {
                if (tag != TAG_OID || contentStart >= end) {
                    throw new IllegalArgumentException("Expected OID");
                }
                StringBuilder sb = new StringBuilder();
                int first = data[contentStart] & 0xFF;
                sb.append(first / 40).append('.').append(first % 40);
                int val = 0;
                for (int i = contentStart + 1; i < end; i++) {
                    int b = data[i] & 0xFF;
                    val = (val << 7) | (b & 0x7F);
                    if ((b & 0x80) == 0) {
                        sb.append('.').append(val);
                        val = 0;
                    }
                }
                return sb.toString();
            }

            String asString() {
                if (tag == TAG_UTF8_STRING || tag == TAG_PRINTABLE_STRING || tag == TAG_IA5_STRING) {
                    return new String(data, contentStart, end - contentStart, StandardCharsets.UTF_8);
                }
                throw new IllegalArgumentException("Expected string tag, got 0x" + Integer.toHexString(tag));
            }
        }
    }
}
