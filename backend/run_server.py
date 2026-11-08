"""
Start the VIO + ArUco SLAM server.

    python run_server.py               # HTTPS on 0.0.0.0:8000 (phone needs HTTPS for camera/IMU)
    python run_server.py --port 8443
    python run_server.py --http        # plain HTTP (laptop-only / simulator demos)

Mobile browsers only expose getUserMedia (camera) and DeviceMotionEvent (IMU) on a
secure origin.  On first start (or when the LAN IP changes) a self-signed
certificate is generated with SubjectAltNames  DNS:localhost, IP:127.0.0.1 and
IP:<laptop LAN IP>, so https://<laptop-ip>:8000/mobile works on the phone after
accepting the one-time browser warning.
"""
import argparse
import datetime
import ipaddress
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CERT_DIR = HERE / "certs"


def make_cert(ip):
    CERT_DIR.mkdir(exist_ok=True)
    cert, key, stamp = CERT_DIR / "cert.pem", CERT_DIR / "key.pem", CERT_DIR / "ip.txt"
    if cert.exists() and key.exists() and stamp.exists() and stamp.read_text().strip() == ip:
        return cert, key
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"VIO-SLAM {ip}")])
        san = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
        if ip != "127.0.0.1":
            san.append(x509.IPAddress(ipaddress.ip_address(ip)))
        now = datetime.datetime.now(datetime.timezone.utc)
        c = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
             .serial_number(x509.random_serial_number())
             .not_valid_before(now - datetime.timedelta(days=1))
             .not_valid_after(now + datetime.timedelta(days=825))
             .add_extension(x509.SubjectAlternativeName(san), critical=False)
             .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
             .sign(k, hashes.SHA256()))
        key.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                        serialization.NoEncryption()))
        cert.write_bytes(c.public_bytes(serialization.Encoding.PEM))
    except ImportError:
        openssl = shutil.which("openssl")
        if not openssl:
            sys.exit("Need either `pip install cryptography` or the openssl CLI to create the HTTPS certificate")
        subprocess.run([openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                        "-keyout", str(key), "-out", str(cert), "-subj", f"/CN=VIO-SLAM {ip}",
                        "-addext", f"subjectAltName=DNS:localhost,IP:127.0.0.1,IP:{ip}"], check=True)
    stamp.write_text(ip)
    print(f"[cert] generated self-signed certificate for localhost, 127.0.0.1, {ip}")
    return cert, key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--http", action="store_true", help="serve plain HTTP (phone sensors will NOT work)")
    args = ap.parse_args()
    os.environ["VIO_PORT"] = str(args.port)

    import uvicorn
    from app.main import lan_ip

    ip = lan_ip()
    scheme = "http" if args.http else "https"
    print("\n" + "=" * 64)
    print("  VIO + ArUco SLAM  (IE415)")
    print(f"  Laptop dashboard : {scheme}://localhost:{args.port}/")
    print(f"  Phone            : {scheme}://{ip}:{args.port}/mobile   (or scan the QR on the dashboard)")
    print("  Same Wi-Fi for both devices. Accept the certificate warning once on each device.")
    print("=" * 64 + "\n")
    kw = {}
    if not args.http:
        cert, key = make_cert(ip)
        kw = {"ssl_certfile": str(cert), "ssl_keyfile": str(key)}
    uvicorn.run("app.main:app", host="0.0.0.0", port=args.port, log_level="warning", ws_max_size=16 * 1024 * 1024, **kw)


if __name__ == "__main__":
    main()
