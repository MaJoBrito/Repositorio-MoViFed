"""Genera certificados TLS y claves de nodos para las pruebas locales de transporte."""

import argparse
import datetime as dt
import ipaddress

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import NameOID

from movifed.paths import ROOT

AQUI = ROOT / "experiments/transport/secure"
CRED = AQUI / "credenciales"


def _guardar_clave(clave, ruta):
    ruta.write_bytes(
        clave.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )


def _cert(sujeto, emisor, clave_publica, clave_firma, es_ca, san=None):
    ahora = dt.datetime.now(dt.timezone.utc)
    b = (
        x509.CertificateBuilder()
        .subject_name(sujeto)
        .issuer_name(emisor)
        .public_key(clave_publica)
        .serial_number(x509.random_serial_number())
        .not_valid_before(ahora - dt.timedelta(minutes=5))
        .not_valid_after(ahora + dt.timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=es_ca, path_length=None), critical=True)
    )
    if san:
        b = b.add_extension(x509.SubjectAlternativeName(san), critical=False)
    return b.sign(clave_firma, hashes.SHA256())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nodos", type=int, default=3)
    p.add_argument("--forzar", action="store_true", help="regenerar aunque ya existan")
    a = p.parse_args()
    CRED.mkdir(exist_ok=True)

    if a.forzar or not (CRED / "servidor.pem").exists():
        ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        ca_nombre = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "MoViFed CA prueba local")])
        ca = _cert(ca_nombre, ca_nombre, ca_key.public_key(), ca_key, True)
        srv_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        srv = _cert(
            x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")]),
            ca_nombre,
            srv_key.public_key(),
            ca_key,
            False,
            [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))],
        )
        _guardar_clave(ca_key, CRED / "ca.key")
        _guardar_clave(srv_key, CRED / "servidor.key")
        (CRED / "ca.crt").write_bytes(ca.public_bytes(serialization.Encoding.PEM))
        (CRED / "servidor.pem").write_bytes(srv.public_bytes(serialization.Encoding.PEM))
        print("CA y certificado del servidor generados")

    for nombre in [f"hogar{i}" for i in range(a.nodos)] + ["intruso"]:
        if a.forzar or not (CRED / f"{nombre}.key").exists():
            k = ec.generate_private_key(ec.SECP384R1())
            # Flower requiere la clave del SuperNode en formato OpenSSH.
            (CRED / f"{nombre}.key").write_bytes(
                k.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.OpenSSH,
                    serialization.NoEncryption(),
                )
            )
            (CRED / f"{nombre}.pub").write_bytes(
                k.public_key().public_bytes(
                    serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
                )
            )
            print(f"claves de {nombre} generadas")
    print(f"Credenciales en {CRED}")


if __name__ == "__main__":
    main()
