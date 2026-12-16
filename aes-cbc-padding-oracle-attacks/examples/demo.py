"""Demonstration of the attacks against a toy service."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cipher_attacks import *  # noqa
from cipher_attacks.modes import pkcs7_unpad


def main() -> None:
    key = bytes(range(0xA0, 0xB0))
    iv = bytes(16)

    print("== CBC padding oracle: decrypt ==")
    for n in (1, 3, 6):
        o = PaddingOracle(key)
        msg = (b"Secret session token 0123456789abcdef " * 6)[:16 * n - 1]
        ct = o.encrypt(iv, msg)
        t = time.perf_counter()
        pt = pkcs7_unpad(padding_oracle_decrypt(o.valid, iv, ct))
        print(f"blocks={len(ct)//16} ok={pt == msg} queries={o.queries} "
              f"avg/byte={o.queries / len(ct):.1f} time={time.perf_counter() - t:.2f}s")

    print("\n== CBC padding oracle: forge chosen plaintext ==")
    o = PaddingOracle(key)
    f_iv, f_ct = padding_oracle_encrypt(o.valid, b"role=admin;uid=0")
    print("victim decrypts forged ciphertext to:", cbc_decrypt(key, f_iv, f_ct), f"({o.queries} queries)")

    print("\n== Timing side channel (noisy) ==")
    t = TimingPaddingOracle(key, seed=1)
    valid = timing_valid(t.latency, t.base, t.extra, samples=3)
    ct = t.encrypt(iv, b"timing")
    print("recovered:", pkcs7_unpad(padding_oracle_decrypt(valid, iv, ct)), f"after {t.queries} timed queries")

    print("\n== ECB byte-at-a-time ==")
    e = ECBAppender(key, b"flag{ecb_leaks_one_byte_at_a_time}", prefix=b"hdr:")
    print("recovered:", ecb_byte_at_a_time(e.encrypt), f"({e.queries} queries)")

    print("\n== CBC bit flipping ==")
    svc = CookieService(key, iv)
    forged = cbc_bitflip_admin(svc.issue, svc.is_admin)
    print("admin accepted:", svc.is_admin(forged))

    print("\n== CTR keystream reuse ==")
    s = CTRStore(key, b"reusedNo")
    ct = s.encrypt(b"edit API leaks the whole record")
    print("recovered:", ctr_edit_recover(s.edit, ct))

    print("\n== CBC-MAC forgery ==")
    m1, m2 = b"pay alice $10.00!", b"pay bob $1000.00!"
    m1, m2 = m1[:16], m2[:16]
    t1, t2 = cbc_mac(key, m1), cbc_mac(key, m2)
    fm, ft = cbc_mac_extension_forgery(m1, t1, m2, t2)
    print("forged message verifies:", cbc_mac(key, fm) == ft)

    print("\n== GCM tamper detection ==")
    c, tag = gcm_encrypt(key, b"0" * 12, b"authenticated")
    try:
        gcm_decrypt(key, b"0" * 12, bytes([c[0] ^ 1]) + c[1:], tag)
    except ValueError as ex:
        print("tampering rejected:", ex)


if __name__ == "__main__":
    main()
