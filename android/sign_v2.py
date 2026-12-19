#!/usr/bin/env python3
"""APK Signature Scheme v2 signer (no Android SDK needed).  python3 sign_v2.py keystore.p12 password in.apk out.apk"""
import hashlib, struct, sys
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.serialization import pkcs12

ks, pw, src, dst = sys.argv[1:5]
key, cert, _ = pkcs12.load_key_and_certificates(open(ks, 'rb').read(), pw.encode())
data = open(src, 'rb').read()
eocd = data.rfind(b'PK\x05\x06')
cd_off = struct.unpack('<I', data[eocd + 16:eocd + 20])[0]
sec1, sec3, sec4 = data[:cd_off], data[cd_off:eocd], data[eocd:]
CH = 1 << 20
def chunks(b):
    for i in range(0, len(b), CH): yield b[i:i + CH]
digs = []
for sec in (sec1, sec3, sec4):
    for c in chunks(sec):
        digs.append(hashlib.sha256(b'\xa5' + struct.pack('<I', len(c)) + c).digest())
top = hashlib.sha256(b'\x5a' + struct.pack('<I', len(digs)) + b''.join(digs)).digest()
lp = lambda b: struct.pack('<I', len(b)) + b
ALGO = 0x0103  # RSASSA-PKCS1-v1_5 with SHA2-256
digests = lp(struct.pack('<I', ALGO) + lp(top))
certs = lp(cert.public_bytes(serialization.Encoding.DER))
signed = lp(digests) + lp(certs) + lp(b'')
sig = key.sign(signed, padding.PKCS1v15(), hashes.SHA256())
sigs = lp(struct.pack('<I', ALGO) + lp(sig))
pub = key.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
signer = lp(signed) + lp(sigs) + lp(pub)
value = lp(lp(signer))
pair = struct.pack('<Q', 4 + len(value)) + struct.pack('<I', 0x7109871a) + value
block_size = len(pair) + 8 + 16
block = struct.pack('<Q', block_size) + pair + struct.pack('<Q', block_size) + b'APK Sig Block 42'
new_eocd = sec4[:16] + struct.pack('<I', cd_off + len(block)) + sec4[20:]
open(dst, 'wb').write(sec1 + block + sec3 + new_eocd)
print('signed', dst)
